"""Optional CUDA transfer calibration. Torch is imported only on execution."""
import json
import platform
import sys
from datetime import datetime, timezone
from time import perf_counter
from statistics import median, mean, stdev
from math import ceil, isfinite
from . import __version__


def profile_from_report(report: dict) -> dict:
    """Export the explicit pinned/packed host-median lane, never mixed lanes."""
    from .measured import MeasuredProfile
    if report["status"] != "ok":
        raise ValueError("blocked calibration cannot produce a measured profile")
    profile = {"schema_version": 1, "status": "ok", "cost_source": "measured",
               "provenance": report["provenance"], "metric": "host_median_ms",
               "interpolation": "linear",
               "lane": {"host_memory": "pinned", "layout": "packed", "chunk_bytes": None},
               "directions": {direction: sorted(
                   [{"size_bytes": row["size_bytes"], "milliseconds": row["host_ms"]["median"]}
                    for row in report["summaries"] if row["host_memory"] == "pinned"
                    and row["layout"] == "packed" and row["direction"] == direction],
                   key=lambda p: p["size_bytes"]) for direction in ("h2d", "d2h")}}
    MeasuredProfile.from_dict(profile)
    return profile


def summarize(values: list[float]) -> dict:
    ordered = sorted(values)
    return {"min": ordered[0], "max": ordered[-1], "median": median(ordered),
            "mean": mean(ordered), "stdev": stdev(ordered) if len(ordered) > 1 else 0.0,
            "p95": ordered[ceil(len(ordered) * 0.95) - 1]}



def measure_copies(pairs, cuda, *, warmup: int, repeats: int) -> list[dict]:
    """Time preallocated views. Host clock includes submission and completion wait.

    CUDA event span is stream elapsed time, not Python submission latency; pageable
    staging can stall submission, so it is diagnostic only. Host median drives costs.
    """
    start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    # Initialize event resources before measuring, without recording any sample.
    start.record()
    end.record()
    cuda.synchronize()
    samples = []
    for index in range(warmup + repeats):
        cuda.synchronize()
        before = perf_counter()
        start.record()
        for destination, source in pairs:
            destination.copy_(source, non_blocking=True)
        end.record()
        cuda.synchronize()
        host_ms = (perf_counter() - before) * 1000
        event_ms = start.elapsed_time(end)
        if index >= warmup:
            samples.append({"host_ms": host_ms, "cuda_event_ms": event_ms})
    return samples



def run_calibration(args) -> int:
    if (not args.sizes or len(args.sizes) > 64 or len(set(args.sizes)) != len(args.sizes)
            or any(type(s) is not int or not 1 <= s <= 2**30 for s in args.sizes)):
        raise ValueError("sizes must be 1..64 distinct integer byte counts in [1, 1073741824]")
    if not 1 <= args.repeats <= 10000 or not 0 <= args.warmup <= 1000:
        raise ValueError("repeats must be 1..10000 and warmup 0..1000")
    if not 1 <= args.chunk_bytes <= 2**30:
        raise ValueError("chunk-bytes must be 1..1073741824")
    if sum((s + args.chunk_bytes - 1) // args.chunk_bytes for s in args.sizes) * (args.repeats + args.warmup) * 4 > 10_000_000:
        raise ValueError("calibration exceeds 10000000 chunk copy operations")
    report: dict = {"schema_version": 1, "status": "blocked", "cost_source": "measured",
              "parameters": {"sizes": sorted(args.sizes), "warmup": args.warmup,
                             "repeats": args.repeats, "chunk_bytes": args.chunk_bytes,
                             "dtype": "uint8", "non_blocking": True},
              "samples": [], "summaries": [], "error": None,
              "provenance": {"python": sys.version, "platform": platform.platform(),
                             "created_utc": datetime.now(timezone.utc).isoformat()}}
    try:
        import torch
        report["provenance"].update(torch_version=torch.__version__, cuda_version=torch.version.cuda)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; no measurements collected")
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        report["provenance"].update(
            alloykv_version=__version__, device_index=device,
            device_name=torch.cuda.get_device_name(device), total_memory_bytes=props.total_memory,
            compute_capability=[props.major, props.minor], multiprocessors=props.multi_processor_count)
        report["measurement"] = {
            "host_ms": "perf_counter around event recording, copy submission and CUDA synchronize",
            "cuda_event_ms": "stream event span; diagnostic, includes submission gaps; pageable staging may differ",
            "allocation": "preallocated tensors and views outside timed loops; initialized before warmup",
            "isolation": "serialized, no intentional overlap; default current CUDA device and stream"}
        for size in sorted(args.sizes):
            for host_memory in ("pinned", "pageable"):
                host = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=host_memory == "pinned")
                gpu = torch.empty(size, dtype=torch.uint8, device="cuda")
                host.fill_(37)
                gpu.fill_(37)
                torch.cuda.synchronize()
                for layout in ("packed", "chunked"):
                    step = size if layout == "packed" else args.chunk_bytes
                    # All slicing/view construction happens before timed copy loops.
                    views = [(host[offset:min(offset + step, size)], gpu[offset:min(offset + step, size)])
                             for offset in range(0, size, step)]
                    for direction in ("h2d", "d2h"):
                        pairs = [(g, h) if direction == "h2d" else (h, g) for h, g in views]
                        samples = measure_copies(pairs, torch.cuda, warmup=args.warmup, repeats=args.repeats)
                        if any(not isfinite(row["host_ms"]) or row["host_ms"] <= 0
                               or not isfinite(row["cuda_event_ms"]) or row["cuda_event_ms"] < 0 for row in samples):
                            raise RuntimeError("invalid timing sample")
                        lane = {"size_bytes": size, "host_memory": host_memory, "layout": layout,
                                "chunk_bytes": None if layout == "packed" else args.chunk_bytes,
                                "direction": direction, "copy_count": len(pairs)}
                        report["samples"].extend({**lane, "repeat": i, **row} for i, row in enumerate(samples))
                        report["summaries"].append({**lane, "sample_count": len(samples),
                            **{clock: summarize([row[clock] for row in samples])
                               for clock in ("host_ms", "cuda_event_ms")}})
                    del pairs, views
                del host, gpu
        report["status"] = "ok"
    except (ImportError, RuntimeError) as exc:
        report["error"] = str(exc)
        # A partial run is not a usable calibration; never publish partial cost tables.
        report["samples"], report["summaries"] = [], []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.profile_output:
        profile = profile_from_report(report) if report["status"] == "ok" else report
        args.profile_output.parent.mkdir(parents=True, exist_ok=True)
        args.profile_output.write_text(json.dumps(profile, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if report["error"]:
        print(f"calibration blocked: {report['error']}", file=sys.stderr)
    return 0 if report["status"] == "ok" else 2
