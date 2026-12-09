"""Online decayed demand counts; no trace lookahead or simulated-stall clock."""

from math import isfinite

from .types import BlockKey, nonnegative


class ReuseEstimator:
    def __init__(self, half_life: float = 64.0, prior: float = 1.0):
        nonnegative(half_life, "half_life")
        nonnegative(prior, "prior")
        if half_life == 0:
            raise ValueError("half_life must be > 0")
        self.half_life = half_life
        self.prior = prior
        self.clock = 0
        self._history: dict[BlockKey, tuple[float, int]] = {}

    def register(self, key: BlockKey) -> None:
        if key in self._history:
            raise ValueError(f"already registered: {key}")
        self._history[key] = (self.prior, self.clock)

    def estimate(self, key: BlockKey) -> float:
        mass, timestamp = self._history.get(key, (self.prior, self.clock))
        return mass * 2.0 ** (-(self.clock - timestamp) / self.half_life)

    def observe(self, key: BlockKey) -> None:
        self.clock += 1
        updated = self.estimate(key) + 1.0
        if not isfinite(updated):
            raise ValueError("reuse estimate overflow")
        self._history[key] = (updated, self.clock)
