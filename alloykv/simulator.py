"""Serialized two-tier demand replay with shared miss handling for all policies."""

from collections import Counter
from dataclasses import asdict, dataclass, field, is_dataclass
from math import ceil
from typing import Protocol

from .allocator import Allocator
from .cost import TransferCost
from .policies import EvictionCost, Policy
from .trace import Event
from .types import Block, BlockKey, CapacityError, Tier


class CostModel(Protocol):
    def milliseconds(self, size_bytes: int) -> float: ...


def cost_dict(cost: CostModel) -> dict:
    """Serialize dataclasses/hooks; plain opaque models carry their class name."""
    serialize = getattr(cost, "as_dict", None)
    if callable(serialize):
        return serialize()
    if is_dataclass(cost) and not isinstance(cost, type):
        return asdict(cost)
    return {"model": type(cost).__name__}


def percentile(values: list[float], quantile: float) -> float:
    """Nearest-rank percentile; zero when no demand has completed."""
    return sorted(values)[max(0, ceil(len(values) * quantile) - 1)] if values else 0.0


@dataclass(frozen=True)
class Config:
    gpu_bytes: int
    cpu_bytes: int
    gpu_to_cpu: CostModel = field(default_factory=TransferCost)
    cpu_to_gpu: CostModel = field(default_factory=TransferCost)
    restore_strategy: str = "copy"
    demotion: str = "always"
    measured_profile: dict | None = None

    def __post_init__(self) -> None:
        if self.restore_strategy not in ("copy", "cheapest"):
            raise ValueError("restore_strategy must be copy or cheapest")
        if self.demotion not in ("always", "net-benefit"):
            raise ValueError("demotion must be always or net-benefit")


class Simulator:
    def __init__(self, config: Config, policy: Policy):
        self.config = config
        self.policy = policy.fresh()
        self.allocator = Allocator(config.gpu_bytes, config.cpu_bytes)
        self.counts: Counter[str] = Counter()
        self.blocking_ms = 0.0
        self.recompute_ms = 0.0
        self.edge_bytes: Counter[str] = Counter()
        self.edge_ms: Counter[str] = Counter()
        self.retrieval_ms: list[float] = []
        self.log: list[dict] = []
        self._used = False
        self._actions: list[dict] = []

    def _restore_cost(self, block: Block) -> float:
        copy_ms = self.config.cpu_to_gpu.milliseconds(block.size_bytes)
        return min(copy_ms, block.recompute_ms) if self.config.restore_strategy == "cheapest" else copy_ms

    def _should_demote(self, key: BlockKey, exclude: frozenset[BlockKey]) -> bool:
        block = self.allocator.block(key)
        if not self._can_fit("cpu", block.size_bytes, exclude):
            return False
        if self.config.demotion == "always":
            return True
        benefit = self.policy.reuse.estimate(key) * max(0.0, block.recompute_ms - self._restore_cost(block))
        migration = self.policy.migration_penalty * self.config.gpu_to_cpu.milliseconds(block.size_bytes)
        return benefit > migration

    def _eviction_costs(self, tier: Tier, exclude: frozenset[BlockKey]) -> dict[BlockKey, EvictionCost]:
        costs = {}
        for entry in self.allocator.snapshot().entries:
            if entry.tier != tier or entry.pins or entry.block.key in exclude:
                continue
            block = entry.block
            if tier == "cpu":
                costs[block.key] = EvictionCost(max(0.0, block.recompute_ms - self._restore_cost(block)))
            elif self._should_demote(block.key, exclude):
                costs[block.key] = EvictionCost(self._restore_cost(block),
                                               self.config.gpu_to_cpu.milliseconds(block.size_bytes))
            else:
                costs[block.key] = EvictionCost(block.recompute_ms)
        return costs

    def _move(self, key: BlockKey, tier: Tier) -> None:
        source = self.allocator.location(key)
        cost = self.config.gpu_to_cpu if source == "gpu" else self.config.cpu_to_gpu
        size = self.allocator.block(key).size_bytes
        elapsed = cost.milliseconds(size)
        self.allocator.migrate(key, tier)
        edge = f"{source}->{tier}"
        self.edge_bytes[edge] += size
        self.edge_ms[edge] += elapsed
        self.blocking_ms += elapsed
        self.counts["migrations"] += 1
        self._actions.append({"op": "migrate", "namespace": key.namespace, "block": key.block_id,
                              "edge": edge, "bytes": size, "modeled_ms": elapsed})

    def _discard(self, key: BlockKey) -> None:
        source = self.allocator.location(key)
        self.allocator.evict(key)
        self.counts["evictions"] += 1
        self._actions.append({"op": "evict", "namespace": key.namespace, "block": key.block_id, "from": source})

    def _can_fit(self, tier: Tier, size: int, exclude: frozenset[BlockKey]) -> bool:
        eligible_bytes = sum(e.block.size_bytes for e in self.allocator.snapshot().entries
                             if e.tier == tier and not e.pins and e.block.key not in exclude)
        return self.allocator.free_bytes(tier) + eligible_bytes >= size

    def _make_room(self, tier: Tier, size: int, exclude: frozenset[BlockKey] = frozenset()) -> None:
        if not self._can_fit(tier, size, exclude):
            raise CapacityError(f"{tier}: cannot fit {size} bytes with current pins and reservations")
        while self.allocator.free_bytes(tier) < size:
            view = self.allocator.snapshot()
            costs = self._eviction_costs(tier, exclude)
            victim = self.policy.select_victim(view, tier, exclude, costs)
            entry = next(e for e in view.entries if e.block.key == victim)
            self._actions.append({"op": "choose_victim", "tier": tier, "namespace": victim.namespace,
                                  "block": victim.block_id, "score": self.policy.score(entry, costs[victim]),
                                  "reuse_estimate": self.policy.reuse.estimate(victim),
                                  **asdict(costs[victim])})
            victim_size = self.allocator.block(victim).size_bytes
            if tier == "gpu" and self._should_demote(victim, exclude):
                self._make_room("cpu", victim_size, exclude)
                self._move(victim, "cpu")
            else:
                self._discard(victim)

    def _apply(self, event: Event) -> None:
        key = event.key
        if event.op == "insert":
            block = Block(key, event.bytes, event.recompute_ms)
            if any(e.block.key == key for e in self.allocator.snapshot().entries):
                raise ValueError(f"duplicate block identity: {key}")
            self._make_room("gpu", block.size_bytes)
            self.allocator.allocate(block)
            self.policy.reuse.register(key)
            self.counts["inserts"] += 1
        elif event.op == "release":
            self.allocator.release(key, event.session)
            self.counts["releases"] += 1
        else:
            block = self.allocator.block(key)
            location = self.allocator.location(key)
            if location != "gpu":
                # Protect the requested CPU source while demoting another GPU block.
                self._make_room("gpu", block.size_bytes, frozenset((key,)))
                use_copy = location == "cpu" and (self.config.restore_strategy == "copy" or
                           self.config.cpu_to_gpu.milliseconds(block.size_bytes) <= block.recompute_ms)
                if use_copy:
                    self._move(key, "gpu")
                else:
                    if location == "cpu":
                        self._discard(key)
                        self.counts["cpu_recomputes"] += 1
                    self.allocator.restore(key)
                    self.blocking_ms += block.recompute_ms
                    self.recompute_ms += block.recompute_ms
                    self.counts["recomputes"] += 1
                    self._actions.append({"op": "recompute", "namespace": key.namespace,
                                          "block": key.block_id, "modeled_ms": block.recompute_ms})
            self.allocator.acquire(key, event.session)
            self.policy.reuse.observe(key)
            hit = location or "absent"
            self.counts[f"{hit}_hits" if location else "absent_misses"] += 1
            self.counts[f"{hit}_bytes"] += block.size_bytes
            self.counts["acquires"] += 1
            self.counts["demand_bytes"] += block.size_bytes

    def run(self, events: list[Event]) -> dict:
        if self._used:
            raise ValueError("a Simulator instance can only replay once")
        if not events or any(b.t_ms < a.t_ms for a, b in zip(events, events[1:])):
            raise ValueError("events must be nonempty and timestamps nondecreasing")
        self._used = True
        status, error = "ok", None
        for index, event in enumerate(events):
            before = self.blocking_ms
            self._actions = []
            row = {"index": index, **event.as_dict()}
            try:
                self._apply(event)
            except (ValueError, KeyError) as exc:
                status, error = "failed", f"event {index}: {exc}"
                self.counts["capacity_failures" if isinstance(exc, CapacityError) else "invalid_events"] += 1
                row["error"] = error
            self.allocator.check_invariants()
            row.update(modeled_blocking_ms=self.blocking_ms - before, actions=self._actions,
                       committed_bytes=dict(self.allocator.committed), reserved_bytes=dict(self.allocator.reserved))
            self.log.append(row)
            if status == "failed":
                break
            if event.op == "acquire":
                self.retrieval_ms.append(self.blocking_ms - before)
        total = self.counts["acquires"]
        demand_bytes = self.counts["demand_bytes"]
        return {
            "schema_version": 2, "status": status, "error": error, "policy": self.policy.kind,
            "policy_config": {"half_life_demands": self.policy.half_life,
                              "migration_penalty": self.policy.migration_penalty, "prior": self.policy.prior},
            "cost_source": "modeled_from_measured" if (self.config.measured_profile or
                any(getattr(cost, "cost_source", None) == "measured"
                    for cost in (self.config.gpu_to_cpu, self.config.cpu_to_gpu))) else "synthetic",
            **({"measured_profile": self.config.measured_profile} if self.config.measured_profile else {}),
            "units": "independently restorable synthetic blocks",
            "config": {"gpu_bytes": self.config.gpu_bytes, "cpu_bytes": self.config.cpu_bytes,
                       "gpu_to_cpu": cost_dict(self.config.gpu_to_cpu), "cpu_to_gpu": cost_dict(self.config.cpu_to_gpu),
                       "restore_strategy": self.config.restore_strategy, "demotion": self.config.demotion},
            "events_processed": len(self.log), "events_total": len(events),
            "modeled_blocking_ms": self.blocking_ms,
            "modeled_retrieval_p50_ms": percentile(self.retrieval_ms, 0.50),
            "modeled_retrieval_p95_ms": percentile(self.retrieval_ms, 0.95),
            "recompute_ms": self.recompute_ms,
            "counts": {k: self.counts[k] for k in ("inserts", "acquires", "releases", "gpu_hits", "cpu_hits",
                        "absent_misses", "demand_bytes", "migrations", "evictions", "recomputes", "cpu_recomputes", "capacity_failures", "invalid_events")},
            "block_hit_rate": {tier: self.counts[f"{tier}_hits"] / total if total else 0.0
                               for tier in ("gpu", "cpu")},
            "byte_hit_rate": {tier: self.counts[f"{tier}_bytes"] / demand_bytes if demand_bytes else 0.0
                              for tier in ("gpu", "cpu")},
            "absent_miss_rate": self.counts["absent_misses"] / total if total else 0.0,
            "transfer_bytes": dict(sorted(self.edge_bytes.items())),
            "transfer_service_ms": dict(sorted(self.edge_ms.items())),
            "peak_committed_plus_reserved_bytes": self.allocator.peak_bytes.copy(),
            "peak_reserved_bytes": self.allocator.peak_reserved.copy(),
            "final_committed_bytes": self.allocator.committed.copy(),
            "outstanding_pins": sum(e.pins for e in self.allocator.snapshot().entries),
        }
