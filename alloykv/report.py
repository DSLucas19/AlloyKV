"""Deterministic CSV/Markdown/SVG reporting; includes regressions and zero controls."""

import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import stdev

from .policies import POLICIES


def reduction(candidate: float, baseline: float) -> float | None:
    return 100.0 * (1.0 - candidate / baseline) if baseline > 0 else None


def pairs(rows: list[dict], kind: str, baseline: str = "lru") -> list[tuple[dict, dict]]:
    reference = {r["scenario_id"]: r for r in rows if r["policy"] == baseline}
    return [(r, reference[r["scenario_id"]]) for r in rows if r["policy"] == kind]


def comparison(rows: list[dict], kind: str, baseline: str = "lru") -> dict:
    matched = pairs(rows, kind, baseline)
    # Failed pairs cannot count as successful improvements by finishing less work.
    valid = [(a, b) for a, b in matched if a["status"] == b["status"] == "ok"]
    candidate = sum(a["modeled_blocking_ms"] for a, _ in valid)
    reference = sum(b["modeled_blocking_ms"] for _, b in valid)
    by_seed = defaultdict(lambda: [0.0, 0.0])
    for a, b in valid:
        by_seed[a["seed"]][0] += a["modeled_blocking_ms"]
        by_seed[a["seed"]][1] += b["modeled_blocking_ms"]
    per_seed = [reduction(a, b) for a, b in by_seed.values() if b > 0]
    wins = sum(a["modeled_blocking_ms"] < b["modeled_blocking_ms"] - 1e-9 for a, b in valid)
    losses = sum(a["modeled_blocking_ms"] > b["modeled_blocking_ms"] + 1e-9 for a, b in valid)
    return dict(pairs=len(valid), failed_pairs=len(matched) - len(valid), candidate_ms=candidate,
                baseline_ms=reference, reduction_pct=reduction(candidate, reference), wins=wins,
                losses=losses, ties=len(valid) - wins - losses,
                seed_stdev_pp=stdev(per_seed) if len(per_seed) > 1 else 0.0)


def fmt(value: float | None) -> str:
    return "n/a (zero baseline)" if value is None else f"{value:.3f}"


def chart(path: Path, rows: list[dict], dimension: str, labels: list[str]) -> None:
    kinds = ("fifo", "reuse", "cost", "alloykv")
    colors = ("#929aa5", "#4183c4", "#c38b29", "#16765c")
    values = [[comparison([r for r in rows if r[dimension] == label], kind)["reduction_pct"]
               for kind in kinds] for label in labels]
    numbers = [v for group in values for v in group if v is not None]
    lower, upper = min([-10.0] + numbers), max([10.0] + numbers)
    pad = (upper - lower) * 0.12
    lower, upper = lower - pad, upper + pad
    width, height = 960, 500
    left, right, top, bottom = 85, 920, 85, 395

    def y(value):
        return bottom - (value - lower) / (upper - lower) * (bottom - top)

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
           '<title>Modeled blocking-time reduction versus LRU</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" fill="#18202b">',
           '<text x="85" y="30" font-size="20">Synthetic M1: blocking-time reduction versus LRU</text>',
           '<text x="85" y="53" font-size="13">Positive = less blocking; negative = regression. Memory-pressure core cases.</text>']
    for i in range(6):
        value = lower + (upper - lower) * i / 5
        yy = y(value)
        svg.append(f'<line x1="{left}" x2="{right}" y1="{yy:.2f}" y2="{yy:.2f}" stroke="#e3e7eb"/>')
        svg.append(f'<text x="75" y="{yy + 4:.2f}" text-anchor="end" font-size="12">{value:.1f}%</text>')
    zero = y(0)
    svg.append(f'<line x1="{left}" x2="{right}" y1="{zero:.2f}" y2="{zero:.2f}" stroke="#24364b"/>')
    group_width = (right - left) / max(1, len(labels))
    bar_width = min(30, group_width / 6)
    for i, label in enumerate(labels):
        center = left + (i + 0.5) * group_width
        for j, value in enumerate(values[i]):
            if value is None:
                continue
            xx = center + (j - 2) * bar_width
            svg.append(f'<rect x="{xx:.2f}" y="{min(zero, y(value)):.2f}" width="{bar_width - 3:.2f}" '
                       f'height="{max(0.6, abs(zero - y(value))):.2f}" fill="{colors[j]}">'
                       f'<title>{escape(label)} / {kinds[j]}: {value:.3f}%</title></rect>')
        svg.append(f'<text x="{center:.2f}" y="425" text-anchor="middle" font-size="13">{escape(label)}</text>')
    for i, (kind, color) in enumerate(zip(kinds, colors)):
        xx = 180 + i * 170
        svg.append(f'<rect x="{xx}" y="460" width="14" height="14" fill="{color}"/>')
        svg.append(f'<text x="{xx + 21}" y="472" font-size="14">{kind}</text>')
    path.write_text("\n".join(svg + ['</g></svg>']) + "\n", encoding="utf-8")


def write_report(output: Path, rows: list[dict], manifest: dict) -> None:
    spec = manifest["protocol"]
    core = [r for r in rows if r["suite"] == "core"]
    pressure = [r for r in core if r["gpu_ratio"] < 1]
    primary_spec = spec["primary"]
    primary = [r for r in core if r["pattern"] in primary_spec["patterns"]
               and r["profile"] == primary_spec["profile"] and r["gpu_ratio"] in primary_spec["gpu_ratios"]]
    primary_result = comparison(primary, "alloykv")
    failures = [r for r in rows if r["status"] != "ok" or r["outstanding_pins"]]
    fit = [r for r in core if r["gpu_ratio"] == 1]
    bad_fit = [r for r in fit if r["status"] != "ok" or r["modeled_blocking_ms"] != 0]
    reduction_pct = primary_result["reduction_pct"]
    evaluated = manifest["split"] == "heldout" and not manifest["smoke"] and bool(primary)
    achieved = (evaluated and manifest["complete"] and len(rows) == manifest["expected_runs"] and
                reduction_pct is not None and reduction_pct >= 100 * primary_spec["minimum_reduction"]
                and not failures and not bad_fit)
    verdict = ("MET" if achieved else "NOT MET") if evaluated else "NOT EVALUATED (development/partial suite)"
    lines = ["# M1 synthetic benchmark report", "",
             "These are modeled cache-service costs for independent synthetic units, not GPU measurements or LLM latency.", "",
             f"- Split: `{manifest['split']}`; suite: `{manifest['suite']}`; smoke: `{manifest['smoke']}`.",
             f"- Runs: {len(rows)} / {manifest['expected_runs']}; failed/unreleased-pin runs: {len(failures)}.",
             f"- Protocol SHA-256: `{manifest['protocol_sha256']}`.",
             f"- Package source SHA-256: `{manifest['source_sha256']}`.",
             "- Full protocol, seeds and synthetic hardware parameters were written to manifest.json before replay.", "",
             "## Predeclared primary criterion", "",
             "Core hotcold + burst, mixed metadata, requested GPU ratios 0.25 + 0.5; all hardware, recomputation scales and split seeds.",
             "Reduction = 1 - sum(AlloyKV blocking) / sum(LRU blocking), using complete paired runs. Target: >= 10%, no failures.",
             f"**Verdict: {verdict}.** Primary reduction: {fmt(reduction_pct)}%; seed-to-seed sample SD: {primary_result['seed_stdev_pp']:.3f} percentage points.", "",
             "## Primary comparisons", "",
             "| Policy | Total modeled ms | Reduction vs LRU (%) | Better / tied / worse pairs | Failed pairs |",
             "| --- | ---: | ---: | --- | ---: |"]
    for kind in POLICIES:
        c = comparison(primary, kind)
        lines.append(f"| {kind} | {c['candidate_ms']:.6f} | {fmt(c['reduction_pct'])} | {c['wins']} / {c['ties']} / {c['losses']} | {c['failed_pairs']} |")
    lines += ["", "AlloyKV must also be compared with cost-only and reuse-only; passing the LRU target alone establishes no novelty.", "",
              "## Workload results (all core memory-pressure cases)", "",
              "| Workload | Policy | Reduction vs LRU (%) | Across-seed SD (pp) | Better / tied / worse pairs |",
              "| --- | --- | ---: | ---: | --- |"]
    aggregate = []
    for pattern in spec["patterns"]:
        selected = [r for r in pressure if r["pattern"] == pattern]
        for kind in POLICIES:
            c = comparison(selected, kind)
            aggregate.append(dict(pattern=pattern, policy=kind, **c))
            lines.append(f"| {pattern} | {kind} | {fmt(c['reduction_pct'])} | {c['seed_stdev_pp']:.3f} | {c['wins']} / {c['ties']} / {c['losses']} |")
    with (output / "aggregate.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)
    lines += ["", f"Full-fit negative control: {len(fit)} runs; nonzero-blocking/failed runs: {len(bad_fit)}.", "",
              "Zero-baseline ratios are n/a, never silently replaced by zero or infinity. SD describes variation across seeds, not a confidence interval.", "",
              "## Ablations", "",
              "| Half-life (demands) | Migration penalty | Demotion | AlloyKV reduction vs matched LRU (%) | Better / tied / worse |",
              "| ---: | ---: | --- | ---: | --- |"]
    variants = sorted({(r["half_life"], r["migration_penalty"], r["demotion"]) for r in rows if r["suite"] == "ablation"})
    for half_life, penalty, demotion in variants:
        selected = [r for r in rows if r["suite"] == "ablation" and
                    (r["half_life"], r["migration_penalty"], r["demotion"]) == (half_life, penalty, demotion)]
        c = comparison(selected, "alloykv")
        lines.append(f"| {half_life:g} | {penalty:g} | {demotion} | {fmt(c['reduction_pct'])} | {c['wins']} / {c['ties']} / {c['losses']} |")
    lines += ["", "Ablations are sensitivity analyses, not a search for a new held-out winner. Fixed primary settings remain half-life=64, penalty=1.", "",
              "## Limitations", "",
              "All policies share restore strategy and offload admission, so even the FIFO/LRU benchmark baselines have the same cost-aware miss handling. Replacement scores are the varied mechanism. The cost-only baseline is not GreedyDual-Size; the AlloyKV heuristic is not an AsymCache reproduction.", "",
              "Reuse mass is an uncalibrated decayed historical count, not a proven future probability. Admission ignores the retention value of CPU victims; replacement is greedy, not a joint optimal placement. The workload generator emits independent units and serial requests. No prefix dependencies, real tensors, concurrent execution, prefetch, scheduler overlap or policy CPU overhead is measured.", "",
              "Every planned case, including regressions, is in runs.csv. Raw traces are in traces/; CLI run can reproduce detailed action logs. No parameters were selected using these held-out outcomes.", ""]
    if failures:
        lines += ["## Failures", ""] + [f"- {r['scenario_id']} / {r['policy']}: {r['error']}" for r in failures]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    chart(output / "workloads.svg", pressure, "pattern", spec["patterns"])
    chart(output / "hardware.svg", pressure, "hardware", list(spec["hardware"]))
