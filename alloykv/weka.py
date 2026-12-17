"""Recorded-arrival, completion-aware Weka prefix-cache pilot. No GPU required."""

import argparse
import hashlib
import heapq
import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class Turn:
    trace: str
    t: float
    service_s: float
    tokens: int
    block_tokens: int
    keys: tuple[int, ...]


def load_rows(payload, *, top_level_only=False):
    if not isinstance(payload, dict) or payload.get("partial") is not False or not payload.get("rows"):
        raise ValueError("expected nonpartial Hugging Face /rows response with nonempty rows")
    blocks = {}
    seen = set()
    widths = set()
    out = []
    meta = dict(rows=[], skipped_subagent_markers=0, partial_prompt_tokens=0)
    for wrapped in payload["rows"]:
        trace = wrapped["row"]
        ident, width = trace["id"], trace["block_size"]
        if not isinstance(ident, str) or not ident or ident in seen or type(width) is not int or width <= 0:
            raise ValueError("trace ID must be unique; block_size must be a positive integer")
        if trace.get("hash_id_scope") != "local":
            raise ValueError(f"{ident}: unsupported hash scope (only local validated)")
        seen.add(ident)
        widths.add(width)
        if len(widths) > 1:
            raise ValueError("mixed block sizes cannot share an equal-page capacity")
        meta["rows"].append(wrapped["row_idx"])
        last_t = -1.0
        for raw in trace["requests"]:
            type_ = raw.get("type")
            if type_ == "subagent":
                if not top_level_only:
                    raise ValueError(f"{ident}: subagent graph unsupported; pass --top-level-only for an explicit ablation")
                meta["skipped_subagent_markers"] += 1
                continue
            t, dt = raw.get("t"), raw.get("api_time")
            tokens, hashes, model = raw.get("in"), raw.get("hash_ids"), raw.get("model")
            if (type_ not in ("n", "s") or type(t) not in (float, int) or type(dt) not in (float, int)
                    or not math.isfinite(t) or not math.isfinite(dt) or t < 0 or t < last_t or dt < 0
                    or type(tokens) is not int or tokens <= 0 or not isinstance(hashes, list)
                    or len(hashes) != math.ceil(tokens / width) or not all(type(h) is int for h in hashes)
                    or not isinstance(model, str) or not model):
                raise ValueError(f"{ident}: invalid normal/streaming request or incompatible hash block count")
            last_t = t
            meta["partial_prompt_tokens"] += tokens % width
            prefix_id = 0
            keys = []
            # Partial pages are not exact full-block hits. Parent identifies the whole prefix.
            for h in hashes[:tokens // width]:
                link = ident, model, prefix_id, h
                prefix_id = blocks.setdefault(link, len(blocks) + 1)
                keys.append(prefix_id)
            out.append(Turn(ident, t, dt, tokens, width, tuple(keys)))
    if not out:
        raise ValueError("no replayable top-level turns")
    meta["distinct_full_prefix_blocks"] = len(blocks)
    return sorted(out, key=lambda turn: turn.t), meta


class Cache:
    def __init__(self, capacity, policy, seed):
        self.capacity, self.policy = capacity, policy
        self.entries = {}
        self.access = Counter()
        self.heap = []
        self.random_keys = []
        self.random_index = {}
        self.tick = 0
        self.evictions = 0
        self.rng = random.Random(seed)

    def rank(self, key):
        entered, accessed = self.entries[key]
        if self.policy == "fifo":
            return (entered,)
        if self.policy == "lru":
            return (accessed, entered)
        return (self.access[key], accessed, entered)  # resident LFU with LRU ties

    def enqueue(self, key):
        heapq.heappush(self.heap, (self.rank(key), key))
        # Retain bounded bookkeeping despite repeated hits and lazy removal.
        if len(self.heap) > 2 * self.capacity:
            self.heap = [(self.rank(k), k) for k in self.entries]
            heapq.heapify(self.heap)

    def use(self, key):
        self.tick += 1
        old = self.entries[key]
        self.entries[key] = old[0], self.tick
        self.access[key] += 1
        if self.policy in ("lru", "lfu"):
            self.enqueue(key)

    def evict(self):
        if self.policy == "random":
            i = self.rng.randrange(len(self.random_keys))
            key = self.random_keys[i]
            last = self.random_keys.pop()
            if i < len(self.random_keys):
                self.random_keys[i] = last
                self.random_index[last] = i
            del self.random_index[key]
        else:
            while self.heap:
                rank, key = heapq.heappop(self.heap)
                if key in self.entries and self.rank(key) == rank:
                    break
            else:
                raise AssertionError("resident cache must have a victim")
        del self.entries[key]
        del self.access[key]
        self.evictions += 1

    def store(self, key):
        if key in self.entries:
            return  # a completion is not a cache hit
        if len(self.entries) == self.capacity:
            self.evict()
        self.tick += 1
        self.entries[key] = self.tick, self.tick
        self.access[key] = 0
        if self.policy == "random":
            self.random_index[key] = len(self.random_keys)
            self.random_keys.append(key)
        else:
            self.enqueue(key)

def replay(turns: Iterable[Turn], *, capacity, policy, seed):
    if type(capacity) is not int or capacity < 1 or policy not in ("fifo", "lru", "lfu", "random"):
        raise ValueError("invalid capacity or policy")
    cache = Cache(capacity, policy, seed)
    pending = []
    n = input_tokens = total = prefix = independent = unbounded = queue_peak = 0
    full_prefix_turns = cold = 0
    last_t = -1.0
    globally_seen = set()

    def drain(now):
        while pending and pending[0][0] <= now:
            _, _, keys = heapq.heappop(pending)
            for key in keys:
                cache.store(key)
                globally_seen.add(key)

    for turn in turns:
        if turn.t < last_t:
            raise ValueError("turn times must be nondecreasing")
        last_t = turn.t
        drain(turn.t)
        n += 1
        input_tokens += turn.tokens
        total += len(turn.keys)
        k = h = k_all = 0
        searching = searching_all = True
        for key in turn.keys:
            hit = key in cache.entries
            h += hit
            if hit and searching:
                k += 1
                cache.use(key)
            else:
                searching = False
            if key in globally_seen and searching_all:
                k_all += 1
            else:
                searching_all = False
        cold += k_all == 0
        prefix += k
        independent += h
        unbounded += k_all
        full_prefix_turns += bool(turn.keys and k == len(turn.keys))
        heapq.heappush(pending, (turn.t + turn.service_s, n, turn.keys))
        queue_peak = max(queue_peak, len(pending))
    drain(math.inf)
    assert prefix <= independent <= total and prefix <= unbounded <= total
    return dict(policy=policy, capacity_full_blocks=capacity, seed=seed, turns=n, prompt_tokens=input_tokens,
                requested_full_blocks=total, prefix_hit_blocks=prefix, independent_hit_blocks=independent,
                unbounded_prefix_hit_blocks=unbounded, stranded_hit_blocks=independent-prefix,
                cold_prefix_turns=cold, fully_hit_turns=full_prefix_turns, evictions=cache.evictions,
                pending_peak=queue_peak, prefix_hit_rate=prefix/total if total else 0,
                independent_hit_rate=independent/total if total else 0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows_path", type=Path)
    p.add_argument("--capacities", nargs="+", type=int, default=[256, 1024, 4096])
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--top-level-only", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args(argv)
    try:
        raw = a.rows_path.read_bytes()
        turns, source = load_rows(json.loads(raw), top_level_only=a.top_level_only)
        results = [replay(turns, capacity=b, policy=k, seed=a.seed)
                   for b in a.capacities for k in ("fifo", "lru", "lfu", "random")]
        result = dict(schema_version=1, recorded_timing="trace-relative origins aligned; fixed arrivals, prompt admission at request completion",
                      scope="complete prompt-block prefix only; CPU simulator; no measured serving latency", source=source,
                      input_sha256=hashlib.sha256(raw).hexdigest(), results=results)
        serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if a.output:
            a.output.write_text(serialized, encoding="utf-8")
        else:
            print(serialized, end="")
        return 0
    except (KeyError, TypeError, ValueError, OSError) as exc:
        p.exit(2, f"alloykv.weka: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
