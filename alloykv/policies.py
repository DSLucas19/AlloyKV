"""Pure replacement decisions over an immutable allocator view."""

from dataclasses import dataclass
from typing import Literal

from .types import BlockKey, Snapshot, Tier


@dataclass(frozen=True)
class Policy:
    kind: Literal["fifo", "lru"]

    def __post_init__(self) -> None:
        if self.kind not in ("fifo", "lru"):
            raise ValueError(f"unknown policy: {self.kind}")

    def select_victim(self, view: Snapshot, tier: Tier, exclude: frozenset[BlockKey] = frozenset()) -> BlockKey:
        eligible = [e for e in view.entries if e.tier == tier and not e.pins and e.block.key not in exclude]
        if not eligible:
            raise ValueError(f"no eligible victim in {tier}")
        return min(eligible, key=lambda e: (
            e.entered_order if self.kind == "fifo" else e.last_access_order, e.block.key,
        )).block.key
