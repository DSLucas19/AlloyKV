"""Run from the repository with python -m alloykv; no installation required."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from . import __version__
from .cost import TransferCost
from .policies import Policy
from .simulator import Config, Simulator
from .trace import generate_trace, read_trace, write_trace


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="AlloyKV CPU-only synthetic cache simulator")
    commands = root.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="generate a fixed-seed JSONL trace")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--blocks", type=int, default=32)
    generate.add_argument("--requests", type=int, default=200)
    generate.add_argument("--block-bytes", type=int, default=262144)
    generate.add_argument("--pattern", choices=("scan", "uniform", "hotcold"), default="hotcold")
    run = commands.add_parser("run", help="replay the same trace with FIFO, LRU, or both")
    run.add_argument("trace", type=Path)
    run.add_argument("--policy", choices=("fifo", "lru", "all"), default="all")
    run.add_argument("--gpu-bytes", type=int, default=2097152)
    run.add_argument("--cpu-bytes", type=int, default=4194304)
    for edge in ("gpu-to-cpu", "cpu-to-gpu"):
        run.add_argument(f"--{edge}-startup-ms", type=float, default=0.05)
        run.add_argument(f"--{edge}-bandwidth", type=float, default=8000000.0, help="synthetic bytes/ms")
    run.add_argument("--output", type=Path, default=Path("results/run"))
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "generate":
            events = generate_trace(seed=args.seed, blocks=args.blocks, requests=args.requests,
                                    block_bytes=args.block_bytes, pattern=args.pattern)
            write_trace(events, args.output)
            print(f"Wrote {len(events)} events to {args.output} (seed={args.seed})")
            return 0
        events = read_trace(args.trace)
        config = Config(args.gpu_bytes, args.cpu_bytes,
                        TransferCost(args.gpu_to_cpu_startup_ms, args.gpu_to_cpu_bandwidth),
                        TransferCost(args.cpu_to_gpu_startup_ms, args.cpu_to_gpu_bandwidth))
        policies = ("fifo", "lru") if args.policy == "all" else (args.policy,)
        results = []
        trace_hash = hashlib.sha256(args.trace.read_bytes()).hexdigest()
        args.output.mkdir(parents=True, exist_ok=True)
        for policy in policies:
            simulation = Simulator(config, Policy(policy))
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
