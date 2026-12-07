"""Synthetic directional transfer costs, in milliseconds (never measurements)."""

from dataclasses import dataclass

from .types import nonnegative, byte_count


@dataclass(frozen=True)
class TransferCost:
    startup_ms: float = 0.05
    bandwidth_bytes_per_ms: float = 8_000_000.0

    def __post_init__(self) -> None:
        nonnegative(self.startup_ms, "startup_ms")
        nonnegative(self.bandwidth_bytes_per_ms, "bandwidth_bytes_per_ms")
        if self.bandwidth_bytes_per_ms == 0:
            raise ValueError("bandwidth_bytes_per_ms must be > 0")

    def milliseconds(self, size_bytes: int) -> float:
        byte_count(size_bytes, "size_bytes")
        return self.startup_ms + size_bytes / self.bandwidth_bytes_per_ms
