"""Strict request-aligned comparison of offline versus real-server cache logs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load(path):
    rows = {}
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            k = tuple(r[x] for x in ("cell", "session_id", "turn_id"))
            n, c, fingerprint = (r[x] for x in ("prompt_tokens", "cached_tokens", "prompt_sha256"))
            if (any(not isinstance(x, str) or not x for x in k) or k in rows
                    or type(n) is not int or n < 1 or type(c) is not int or not 0 <= c <= n
                    or not isinstance(fingerprint, str) or len(fingerprint) != 64
                    or any(ch not in "0123456789abcdef" for ch in fingerprint)):
                raise ValueError("bad count, prompt fingerprint, or duplicated request")
            rows[k] = (n, c, fingerprint)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{i}: {exc}") from exc
    if not rows:
        raise ValueError(f"{path}: empty log")
    return rows


def compare(sim, real):
    if set(sim) != set(real):
        raise ValueError(f"unmatched requests: {len(set(sim)-set(real))} sim-only, {len(set(real)-set(sim))} real-only")
    totals = defaultdict(lambda: [0, 0, 0, 0])
    for key in sorted(sim):
        n, c, fingerprint = sim[key]
        nn, cc, ff = real[key]
        if n != nn or fingerprint != ff:
            raise ValueError(f"prompt tokens or fingerprint do not match for {key}")
        cell = totals[key[0]]
        cell[0] += n
        cell[1] += c
        cell[2] += cc
        cell[3] += 1
    cells = {key: dict(requests=k, prompt_tokens=n, sim_rate=s/n, server_rate=r/n,
                       absolute_gap_pp=100*abs(s-r)/n)
             for key, (n, s, r, k) in sorted(totals.items())}
    values = [x["absolute_gap_pp"] for x in cells.values()]
    mean, worst = sum(values)/len(values), max(values)
    return dict(mean_absolute_gap_pp=mean, max_cell_gap_pp=worst, cells=cells,
                passes_proposed_limits=mean <= 2.0 and worst <= 5.0, excellent_mean_le_1pp=mean <= 1.0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("simulation_jsonl", type=Path)
    p.add_argument("server_jsonl", type=Path)
    args = p.parse_args(argv)
    try:
        report = compare(load(args.simulation_jsonl), load(args.server_jsonl))
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except (ValueError, OSError) as exc:
        p.exit(2, f"alloykv.calibrate: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
