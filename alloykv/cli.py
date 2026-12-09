"""Run from the repository with python -m alloykv; no installation required."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from . import __version__
from .cost import TransferCost
from .policies import POLICIES, Policy
from .simulator import Config, Simulator
from .trace import PATTERNS, PROFILES, generate_trace, read_trace, write_trace


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="AlloyKV cache simulator with optional CUDA transfer calibration")
    commands = root.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="generate a fixed-seed JSONL trace")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--blocks", type=int, default=32)
    generate.add_argument("--requests", type=int, default=200)
    generate.add_argument("--block-bytes", type=int, default=262144)
    generate.add_argument("--pattern", choices=PATTERNS, default="hotcold")
    generate.add_argument("--profile", choices=PROFILES, default="legacy")
    generate.add_argument("--recompute-scale", type=float, default=1.0)
    run = commands.add_parser("run", help="replay a trace with replacement policies")
    run.add_argument("trace", type=Path)
    run.add_argument("--policy", choices=(*POLICIES, "all"), default="all")
    run.add_argument("--gpu-bytes", type=int, default=2097152)
    run.add_argument("--cpu-bytes", type=int, default=4194304)
    for edge in ("gpu-to-cpu", "cpu-to-gpu"):
        run.add_argument(f"--{edge}-startup-ms", type=float, default=0.05)
        run.add_argument(f"--{edge}-bandwidth", type=float, default=8000000.0, help="synthetic bytes/ms")
    run.add_argument("--measured-profile", type=Path, help="single-lane measured transfer JSON; replay remains modeled")
    run.add_argument("--output", type=Path, default=Path("results/run"))
    run.add_argument("--half-life", type=float, default=64.0, help="reuse half-life in successful demands")
    run.add_argument("--migration-penalty", type=float, default=1.0)
    run.add_argument("--restore-strategy", choices=("copy", "cheapest"), default="copy")
    run.add_argument("--demotion", choices=("always", "net-benefit"), default="always")
    benchmark = commands.add_parser("benchmark", help="run a fixed M1 development or held-out suite")
    benchmark.add_argument("--split", choices=("dev", "heldout"), default="dev")
    benchmark.add_argument("--suite", choices=("core", "ablation", "all"), default="core")
    benchmark.add_argument("--smoke", action="store_true", help="small development-only integration check")
    benchmark.add_argument("--output", type=Path, default=Path("results/m1"))
    calibration = commands.add_parser("calibrate", help="optional real CUDA transfer measurements (requires torch)")
    calibration.add_argument("--sizes", type=int, nargs="+", default=[4096, 65536, 262144, 1048576])
    calibration.add_argument("--repeats", type=int, default=20)
    calibration.add_argument("--warmup", type=int, default=5)
    calibration.add_argument("--chunk-bytes", type=int, default=65536)
    calibration.add_argument("--profile-output", type=Path, help="export pinned/packed host-median lookup profile")
    calibration.add_argument("--output", type=Path, required=True)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "calibrate":
            from .calibration import run_calibration
            return run_calibration(args)
        if args.command == "benchmark":
            from .benchmark import run_benchmark
            return run_benchmark(args.output, split=args.split, suite=args.suite, smoke=args.smoke)
        if args.command == "generate":
            events = generate_trace(seed=args.seed, blocks=args.blocks, requests=args.requests,
                                    block_bytes=args.block_bytes, pattern=args.pattern,
                                    profile=args.profile, recompute_scale=args.recompute_scale)
            write_trace(events, args.output)
            print(f"Wrote {len(events)} events to {args.output} (seed={args.seed})")
            return 0
        events = read_trace(args.trace)
        profile = None
        if args.measured_profile:
            from .measured import MeasuredProfile
            profile = MeasuredProfile.from_dict(json.loads(args.measured_profile.read_text(encoding="utf-8")))
            # Validate the complete replay's size domain, even when all blocks fit.
            for size in {event.bytes for event in events if event.op == "insert" and event.bytes is not None}:
                profile.gpu_to_cpu.milliseconds(size)
                profile.cpu_to_gpu.milliseconds(size)
        config = Config(args.gpu_bytes, args.cpu_bytes,
                        profile.gpu_to_cpu if profile else TransferCost(args.gpu_to_cpu_startup_ms, args.gpu_to_cpu_bandwidth),
                        profile.cpu_to_gpu if profile else TransferCost(args.cpu_to_gpu_startup_ms, args.cpu_to_gpu_bandwidth),
                        args.restore_strategy, args.demotion,
                        measured_profile=profile.metadata if profile else None)
        policies = POLICIES if args.policy == "all" else (args.policy,)
        results = []
        trace_hash = hashlib.sha256(args.trace.read_bytes()).hexdigest()
        args.output.mkdir(parents=True, exist_ok=True)
        for policy in policies:
            simulation = Simulator(config, Policy(policy, args.half_life, args.migration_penalty))
            result = simulation.run(events)
            result.update(trace_sha256=trace_hash, alloykv_version=__version__)
            results.append(result)
            (args.output / f"{policy}.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            (args.output / f"{policy}.events.jsonl").write_text(
                "".join(json.dumps(e, sort_keys=True) + "\n" for e in simulation.log), encoding="utf-8")
        columns = ("policy", "status", "modeled_blocking_ms", "modeled_retrieval_p50_ms", "modeled_retrieval_p95_ms")
        with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.DictWriter(target, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        for result in results:
            print(f"{result['policy']}: {result['status']}; modeled blocking = {result['modeled_blocking_ms']:.6f} ms")
            if result["error"]:
                print(result["error"], file=sys.stderr)
        return 0 if all(r["status"] == "ok" for r in results) else 2
    except (ValueError, OSError) as exc:
        print(f"alloykv: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
