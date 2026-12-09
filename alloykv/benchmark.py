"""Fixed, paired M1 experiments. Protocol is written before any replay starts."""

import csv
import hashlib
import itertools
import json
import platform
from importlib.resources import files
from pathlib import Path

from . import __version__
from .cost import TransferCost
from .policies import POLICIES, Policy
from .simulator import Config, Simulator
from .trace import generate_trace, write_trace

FIELDS = (
    "scenario_id", "suite", "split", "seed", "pattern", "profile", "hardware", "gpu_ratio",
    "actual_gpu_ratio", "gpu_bytes", "cpu_bytes", "working_set_bytes", "recompute_scale",
    "half_life", "migration_penalty", "demotion", "restore_strategy", "trace_sha256", "policy",
    "status", "error", "events_processed", "events_total", "modeled_blocking_ms",
    "modeled_retrieval_p50_ms", "modeled_retrieval_p95_ms", "recompute_ms", "gpu_hit_rate",
    "gpu_byte_hit_rate", "cpu_hit_rate", "absent_miss_rate", "migrations", "evictions", "recomputes",
    "cpu_recomputes", "capacity_failures", "invalid_events", "outstanding_pins", "gpu_to_cpu_bytes",
    "cpu_to_gpu_bytes", "transfer_service_ms", "peak_gpu_bytes", "peak_cpu_bytes",
)


def protocol() -> dict:
    return json.loads(files("alloykv").joinpath("m1_config.json").read_text(encoding="utf-8"))


def source_digest() -> str:
    digest = hashlib.sha256()
    root = files("alloykv")
    for item in sorted(root.iterdir(), key=lambda p: p.name):
        if item.name.endswith((".py", ".json")):
            digest.update(item.name.encode())
            digest.update(b"\0")
            digest.update(item.read_bytes())
    return digest.hexdigest()


def scenarios(spec: dict, split: str, suite: str, smoke: bool = False) -> list[dict]:
    if split not in spec["seeds"] or suite not in ("core", "ablation", "all"):
        raise ValueError("invalid benchmark split or suite")
    if smoke and (split != "dev" or suite != "core"):
        raise ValueError("--smoke requires --split dev --suite core")
    seeds = spec["seeds"][split]
    cases = []
    if suite in ("core", "all"):
        dimensions = (spec["patterns"], spec["profiles"], spec["gpu_ratios"], spec["hardware"],
                      spec["recompute_scales"], seeds)
        if smoke:
            dimensions = (("uniform", "hotcold"), ("mixed",), (0.5,), ("fast",), (1.0,), seeds[:1])
        for pattern, profile, ratio, hardware, scale, seed in itertools.product(*dimensions):
            cases.append(dict(suite="core", split=split, seed=seed, pattern=pattern, profile=profile,
                              gpu_ratio=ratio, hardware=hardware, recompute_scale=scale,
                              half_life=spec["half_life"], migration_penalty=spec["migration_penalty"],
                              demotion=spec["demotion"], restore_strategy=spec["restore_strategy"]))
    if suite in ("ablation", "all"):
        ablation = spec["ablation"]
        dimensions = (ablation["patterns"], spec["hardware"], seeds, ablation["half_lives"],
                      ablation["migration_penalties"], ablation["demotions"])
        for pattern, hardware, seed, half_life, penalty, demotion in itertools.product(*dimensions):
            cases.append(dict(suite="ablation", split=split, seed=seed, pattern=pattern,
                              profile=ablation["profile"], gpu_ratio=ablation["gpu_ratio"], hardware=hardware,
                              recompute_scale=ablation["recompute_scale"], half_life=half_life,
                              migration_penalty=penalty, demotion=demotion,
                              restore_strategy=spec["restore_strategy"]))
    return cases


def run_benchmark(output: Path, *, split: str = "dev", suite: str = "core", smoke: bool = False) -> int:
    from .report import write_report

    spec = protocol()
    cases = scenarios(spec, split, suite, smoke)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("benchmark output directory must be empty; choose a new --output path")
    output.mkdir(parents=True, exist_ok=True)
    encoded_spec = json.dumps(spec, sort_keys=True).encode()
    manifest = dict(schema_version=1, alloykv_version=__version__, python=platform.python_version(),
                    source_sha256=source_digest(), protocol_sha256=hashlib.sha256(encoded_spec).hexdigest(),
                    cost_source="synthetic", split=split, suite=suite, smoke=smoke,
                    complete=False, expected_cases=len(cases), expected_runs=len(cases) * len(POLICIES),
                    policies=list(POLICIES), protocol=spec)
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rows = []
    traces = {}
    with (output / "runs.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        for index, case in enumerate(cases):
            trace_key = (case["seed"], case["pattern"], case["profile"], case["recompute_scale"])
            if trace_key not in traces:
                events = generate_trace(seed=case["seed"], pattern=case["pattern"], profile=case["profile"],
                                        recompute_scale=case["recompute_scale"], blocks=spec["blocks"],
                                        requests=spec["requests"], block_bytes=spec["block_bytes"])
                trace_name = "-".join(map(str, trace_key)) + ".jsonl"
                path = output / "traces" / trace_name
                write_trace(events, path)
                traces[trace_key] = (events, hashlib.sha256(path.read_bytes()).hexdigest())
            events, trace_hash = traces[trace_key]
            working_set = sum(event.bytes for event in events if event.op == "insert")
            largest_block = max(event.bytes for event in events if event.op == "insert")
            gpu = max(largest_block, int(working_set * case["gpu_ratio"]))
            cpu = int(working_set * spec["cpu_ratio"])
            hardware = spec["hardware"][case["hardware"]]
            config = Config(gpu, cpu, TransferCost(*hardware["gpu_to_cpu"]),
                            TransferCost(*hardware["cpu_to_gpu"]), case["restore_strategy"], case["demotion"])
            scenario_id = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()[:16]
            for kind in POLICIES:
                simulation = Simulator(config, Policy(kind, case["half_life"], case["migration_penalty"]))
                result = simulation.run(events)
                row = dict(case, scenario_id=scenario_id, actual_gpu_ratio=gpu / working_set,
                           gpu_bytes=gpu, cpu_bytes=cpu, working_set_bytes=working_set,
                           trace_sha256=trace_hash, policy=kind)
                for key in ("status", "error", "events_processed", "events_total", "modeled_blocking_ms",
                            "modeled_retrieval_p50_ms", "modeled_retrieval_p95_ms", "recompute_ms",
                            "absent_miss_rate", "outstanding_pins"):
                    row[key] = result[key]
                for key in ("migrations", "evictions", "recomputes", "cpu_recomputes", "capacity_failures", "invalid_events"):
                    row[key] = result["counts"][key]
                row.update(gpu_hit_rate=result["block_hit_rate"]["gpu"],
                           gpu_byte_hit_rate=result["byte_hit_rate"]["gpu"],
                           cpu_hit_rate=result["block_hit_rate"]["cpu"],
                           gpu_to_cpu_bytes=result["transfer_bytes"].get("gpu->cpu", 0),
                           cpu_to_gpu_bytes=result["transfer_bytes"].get("cpu->gpu", 0),
                           transfer_service_ms=sum(result["transfer_service_ms"].values()),
                           peak_gpu_bytes=result["peak_committed_plus_reserved_bytes"]["gpu"],
                           peak_cpu_bytes=result["peak_committed_plus_reserved_bytes"]["cpu"])
                writer.writerow(row)
                rows.append(row)
            target.flush()
            if (index + 1) % 50 == 0 or index + 1 == len(cases):
                print(f"M1 {split}: {index + 1}/{len(cases)} cases complete", flush=True)
    manifest.update(complete=True, actual_runs=len(rows), traces=len(traces))
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(output, rows, manifest)
    failed = any(row["status"] != "ok" or row["outstanding_pins"] != 0 or
                 (row["suite"] == "core" and row["gpu_ratio"] == 1 and row["modeled_blocking_ms"] != 0)
                 for row in rows)
    print(f"Wrote {len(rows)} paired runs, report.md and SVG charts to {output}", flush=True)
    return 2 if failed else 0
