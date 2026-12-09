"""Replacement scores on immutable snapshots. Smaller scores are evicted first."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from .reuse import ReuseEstimator
from .types import BlockKey, Entry, Snapshot, Tier, nonnegative


POLICIES = ("fifo", "lru", "reuse", "cost", "alloykv")


@dataclass(frozen=True)
class EvictionCost:
    recovery_ms: float
    migration_ms: float = 0.0


@dataclass
class Policy:
    kind: str
    half_life: float = 64.0
    migration_penalty: float = 1.0
    prior: float = 1.0
    reuse: ReuseEstimator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.kind not in POLICIES:
            raise ValueError(f"unknown policy: {self.kind}")
        nonnegative(self.migration_penalty, "migration_penalty")
        self.reuse = ReuseEstimator(self.half_life, self.prior)

    def fresh(self) -> "Policy":
        """A replay owns its history even if callers reuse a Policy instance."""
        return replace(self)

    def score(self, entry: Entry, cost: EvictionCost | None = None) -> float:
        if self.kind == "fifo":
            return float(entry.entered_order)
        if self.kind == "lru":
            return float(entry.last_access_order)
        reuse = self.reuse.estimate(entry.block.key)
        if self.kind == "reuse":
            return reuse / entry.block.size_bytes
        if cost is None:
            raise ValueError("cost and alloykv policies require eviction costs")
        multiplier = reuse if self.kind == "alloykv" else 1.0
        # Expensive immediate eviction is penalized, rather than rewarded.
        return (multiplier * cost.recovery_ms + self.migration_penalty * cost.migration_ms) / entry.block.size_bytes

    def select_victim(self, view: Snapshot, tier: Tier, exclude: frozenset[BlockKey] = frozenset(),
                      costs: Mapping[BlockKey, EvictionCost] | None = None) -> BlockKey:
        eligible = [e for e in view.entries if e.tier == tier and not e.pins and e.block.key not in exclude]
        if not eligible:
            raise ValueError(f"no eligible victim in {tier}")
        return min(eligible, key=lambda e: (
            self.score(e, costs[e.block.key] if costs is not None else None), e.last_access_order, e.block.key,
        )).block.key
