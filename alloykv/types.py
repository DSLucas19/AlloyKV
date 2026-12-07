"""Immutable metadata for independently restorable synthetic KV units."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

Tier = Literal["gpu", "cpu"]
TIERS: tuple[Tier, ...] = ("gpu", "cpu")


class CapacityError(ValueError):
    """A request cannot fit without moving or evicting pinned data."""


def byte_count(value: int, label: str, *, allow_zero: bool = False) -> None:
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise ValueError(f"{label} must be an integer {'>= 0' if allow_zero else '> 0'}")


def nonnegative(value: float, label: str) -> None:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and >= 0")


def name(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")


@dataclass(frozen=True, order=True)
class BlockKey:
    namespace: str
    block_id: str

    def __post_init__(self) -> None:
        name(self.namespace, "namespace")
        name(self.block_id, "block")


@dataclass(frozen=True)
class Block:
    key: BlockKey
    size_bytes: int
    recompute_ms: float

    def __post_init__(self) -> None:
        byte_count(self.size_bytes, "bytes")
        nonnegative(self.recompute_ms, "recompute_ms")


@dataclass(frozen=True)
class Entry:
    block: Block
    tier: Tier | None
    pins: int
    entered_order: int
    last_access_order: int


@dataclass(frozen=True)
class Snapshot:
    entries: tuple[Entry, ...]
    capacity: tuple[int, int]
    committed: tuple[int, int]
    reserved: tuple[int, int]
