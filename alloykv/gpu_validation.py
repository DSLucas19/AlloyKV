"""Run M2 CUDA checks and always write a report, including on blocked hosts.

The runner never installs packages, rents hardware, substitutes CPU timings, or
turns measured-input simulation into a measured policy speedup.
"""
import argparse
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from .calibration import summarize
from .measured import MeasuredProfile


MODEL = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
SIZES = (4096, 16384, 65536, 262144, 1048576, 4194304, 8388608, 16777216)
LENGTHS = (8, 32, 128, 512)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def command(argv, cwd):
    try:
        p = subprocess.run(argv, cwd=cwd, text=True, capture_output=True, check=False)
        return {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except OSError as exc:
        return {"returncode": None, "stdout": "", "stderr": str(exc)}


def environment(root):
    result = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.version, "platform": platform.platform(),
              "git_commit": command(["git", "rev-parse", "HEAD"], root),
              "git_status": command(["git", "status", "--porcelain"], root),
              "nvidia_smi": command(["nvidia-smi"], root),
              "packages": command([sys.executable, "-m", "pip", "freeze"], root),
              "cuda_available": False}
    try:
        import torch
        result.update(torch_version=torch.__version__, cuda_version=torch.version.cuda,
                      cuda_available=torch.cuda.is_available())
        if result["cuda_available"]:
            result["device_name"] = torch.cuda.get_device_name(0)
            result["device_properties"] = str(torch.cuda.get_device_properties(0))
    except (ImportError, RuntimeError) as exc:
        result["cuda_error"] = f"{type(exc).__name__}: {exc}"
    return result


def check_evidence(transfer, profile, prefix, *, sizes=SIZES, lengths=LENGTHS,
                   transfer_repeats=50, prefix_repeats=10):
    """Strict completion gate; caller JSON provenance remains an assertion."""
    failures = []
    if transfer.get("status") != "ok":
        failures.append("transfer calibration did not complete")
    samples = transfer.get("samples", [])
    expected = {(n, m, l, d, r) for n in sizes for m in ("pinned", "pageable")
                for l in ("packed", "chunked") for d in ("h2d", "d2h")
                for r in range(transfer_repeats)}
    observed = {(s.get("size_bytes"), s.get("host_memory"), s.get("layout"),
                 s.get("direction"), s.get("repeat")) for s in samples}
    if observed != expected or len(samples) != len(expected):
        failures.append("missing, duplicate or unexpected transfer samples")
    for s in samples:
        for key in ("host_ms", "cuda_event_ms"):
            value = s.get(key)
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                failures.append("nonpositive or nonfinite transfer sample")
                break
    try:
        MeasuredProfile.from_dict(profile)
        from .calibration import profile_from_report
        if profile != profile_from_report(transfer):
            failures.append("profile differs from the raw calibration report")
    except (ValueError, KeyError, TypeError):
        failures.append("invalid measured transfer profile")
    if (prefix.get("status") != "ok" or prefix.get("device") != "cuda"
            or prefix.get("measurement_scope") != "cuda-whole-prefix-roundtrip"
            or prefix.get("model_source") != "pretrained"
            or prefix.get("model") != MODEL or prefix.get("resolved_revision") != REVISION):
        failures.append("pretrained CUDA prefix identity/scope/status gate failed")
    trials = prefix.get("trials", [])
    expected_trials = {(n, r) for n in lengths for r in range(prefix_repeats)}
    if ({(t.get("prefix_length"), t.get("repeat")) for t in trials} != expected_trials
            or len(trials) != len(expected_trials)):
        failures.append("missing, duplicate or unexpected prefix trials")
    for trial in trials:
        if not all(trial.get(k) is True for k in ("kv_equal", "logits_close", "greedy_equal", "host_pinned")):
            failures.append("KV/logits/greedy/pinned-host correctness gate failed")
        payload = trial.get("bytes", {}).get("kv_payload", 0)
        if payload <= 0 or any(trial["bytes"].get(k) != payload for k in ("h2d", "d2h")):
            failures.append("CUDA prefix transfer byte accounting failed")
        for key in ("recompute_prefill_s", "restore_unpack_setup_s", "resident_hit_s"):
            value = trial.get(key)
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                failures.append("invalid prefix wall timing")
    return sorted(set(failures))


def render_report(out, state):
    env = read_json(out / "environment.json")
    text = ["# AlloyKV M2 CUDA validation", "",
            f"Status: **{state['status'].upper()}**", "",
            f"Created UTC: {env['created_utc']}",
            f"Code commit: `{env['git_commit']['stdout'].strip()}`",
            f"GPU: {env.get('device_name', 'unavailable')}", "",
            "Only records produced by CUDA are GPU measurements. A failed run may retain partial evidence. "
            "Replay totals are modeled. No TTFT, TPOT, allocator-policy speedup or neural-memory claim is made.", ""]
    if state["issues"]:
        text += ["## Blocking or failed checks", ""] + [f"- {issue}" for issue in state["issues"]] + [""]
    transfer_path = out / "transfer.json"
    if transfer_path.exists():
        transfer = read_json(transfer_path)
        rows = transfer.get("summaries", [])
        text += [f"Real transfer samples: {len(transfer.get('samples', []))}", ""]
        if rows:
            text += ["## Pinned packed copy latency", "",
                     "Allocation and KV packing/unpacking are excluded. Host wall includes submission and synchronization.", "",
                     "| Bytes | Direction | Host p50 ms | Host p95 ms | Event p50 ms | Effective GB/s |",
                     "| ---: | :--- | ---: | ---: | ---: | ---: |"]
            for row in rows:
                if row["host_memory"] == "pinned" and row["layout"] == "packed":
                    ms = row["host_ms"]["median"]
                    text.append(f"| {row['size_bytes']} | {row['direction']} | {ms:.6f} | "
                                f"{row['host_ms']['p95']:.6f} | {row['cuda_event_ms']['median']:.6f} | "
                                f"{row['size_bytes'] / (ms * 1e6):.3f} |")
            text += ["", "Pageable and chunked lanes, both clocks and every raw sample remain in transfer.json.", ""]
    prefix_path = out / "prefix.json"
    if prefix_path.exists():
        prefix = read_json(prefix_path)
        trials = prefix.get("trials", [])
        text += [f"Pretrained CUDA prefix trials: {len(trials)}", ""]
        if trials:
            text += ["## Complete-prefix restoration", "",
                     "Raw synchronized timings include cold/setup effects and have no warmup exclusion. "
                     "Recompute and restore columns both prepare a prefix, excluding suffix continuation. "
                     "The ratio is a microbenchmark comparison and excludes capture/offload cost.", "",
                     "| Tokens | Trials | KV bytes | Recompute p50/p95 ms | Restore p50/p95 ms | Recompute/restore medians | Correct |",
                     "| ---: | ---: | ---: | ---: | ---: | ---: | :--- |"]
            grouped = defaultdict(list)
            for trial in trials:
                grouped[trial["prefix_length"]].append(trial)
            for length, group in sorted(grouped.items()):
                pre = summarize([t["recompute_prefill_s"] * 1000 for t in group])
                restore = summarize([t["restore_unpack_setup_s"] * 1000 for t in group])
                correct = all(t[k] for t in group for k in ("kv_equal", "logits_close", "greedy_equal"))
                text.append(f"| {length} | {len(group)} | {group[0]['bytes']['kv_payload']} | "
                            f"{pre['median']:.4f}/{pre['p95']:.4f} | {restore['median']:.4f}/{restore['p95']:.4f} | "
                            f"{pre['median'] / restore['median']:.3f} | {correct} |")
            max_error = max((t['max_abs_error'] for t in trials if t.get('max_abs_error') is not None), default=None)
            text += ["", f"Maximum finite absolute logit error: {max_error}; check every correctness flag for failures.",
                     f"Model: {prefix['model']} at `{prefix['resolved_revision']}`; float32, eager attention, synthetic input IDs.", ""]
    if (out / "replay" / "summary.csv").exists():
        text += ["## Measured-input modeled replay", "",
                 "See replay/summary.csv. Identical synthetic trace and capacities for all five policies; "
                 "only transfer costs come from CUDA measurements. Recompute costs remain synthetic.", ""]
    text += ["## Execution", "", "| Step | Exit code | Wall seconds |", "| :--- | ---: | ---: |"]
    for step in state["steps"]:
        text.append(f"| {step['name']} | {step['returncode']} | {step['wall_seconds']:.3f} |")
    (out / "report.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def run(out, root):
    out.mkdir(parents=True, exist_ok=False)
    state = {"schema_version": 1, "status": "blocked", "issues": [], "steps": []}
    write_json(out / "environment.json", environment(root))

    def step(name, args):
        before = perf_counter()
        result = command([sys.executable, *args], root)
        (out / f"{name}.log").write_text(result["stdout"] + "\n" + result["stderr"], encoding="utf-8")
        state["steps"].append({"name": name, "argv": args, "returncode": result["returncode"],
                               "wall_seconds": perf_counter() - before})
        return result["returncode"] == 0

    try:
        cuda = read_json(out / "environment.json")["cuda_available"]
        # Even a CPU host exercises the actual CLI refusal paths and keeps evidence.
        calibration_ok = step("calibration", ["-m", "alloykv", "calibrate", "--sizes", *map(str, SIZES),
            "--warmup", "10", "--repeats", "50", "--chunk-bytes", "65536",
            "--output", str(out / "transfer.json"), "--profile-output", str(out / "profile.json")])
        if not cuda:
            step("prefix-blocked", ["-m", "alloykv.prefix", "--device", "cuda", "--random-model",
                                    "--output", str(out / "prefix.json")])
            state["issues"].append("CUDA unavailable on this host; no GPU measurements collected")
        elif not calibration_ok:
            state["status"] = "failed"
            state["issues"].append("CUDA calibration failed; see calibration.log")
        elif not step("tests", ["-m", "unittest", "discover", "-s", "tests", "-v"]):
            state["status"] = "failed"
            state["issues"].append("Test suite failed; see tests.log")
        elif not step("prefix", ["-m", "alloykv.prefix", "--device", "cuda", "--model", MODEL,
                "--revision", REVISION, "--prefix-lengths", *map(str, LENGTHS), "--repeats", "10",
                "--new-tokens", "4", "--output", str(out / "prefix.json")]):
            state["status"] = "failed"
            state["issues"].append("Pretrained CUDA prefix experiment failed or was blocked; see prefix.log")
        else:
            state["issues"] = check_evidence(read_json(out / "transfer.json"), read_json(out / "profile.json"),
                                              read_json(out / "prefix.json"))
            state["status"] = "failed" if state["issues"] else "ok"
            if state["status"] == "ok":
                generated = step("generate", ["-m", "alloykv", "generate", "--seed", "19", "--blocks", "32",
                    "--requests", "200", "--output", str(out / "trace.jsonl")])
                replayed = generated and step("replay", ["-m", "alloykv", "run", str(out / "trace.jsonl"),
                    "--policy", "all", "--gpu-bytes", "2097152", "--cpu-bytes", "4194304",
                    "--restore-strategy", "cheapest", "--demotion", "net-benefit",
                    "--measured-profile", str(out / "profile.json"), "--output", str(out / "replay")])
                if not replayed:
                    state["status"] = "failed"
                    state["issues"].append("Measured-input modeled replay failed; see logs")
    except Exception as exc:
        state["status"] = "failed"
        state["issues"].append(f"{type(exc).__name__}: {exc}")
    finally:
        write_json(out / "validation.json", state)
        render_report(out, state)
        checksums = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(out.rglob("*")) if p.is_file()}
        write_json(out / "checksums.json", checksums)
        archive = shutil.make_archive(str(out), "zip", out)
        print((out / "report.md").read_text(encoding="utf-8"))
        print(f"Evidence archive: {archive}")
    return 0 if state["status"] == "ok" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new output directory; never overwritten")
    args = parser.parse_args(argv)
    return run(args.output.resolve(), Path(__file__).resolve().parent.parent)


if __name__ == "__main__":
    raise SystemExit(main())
