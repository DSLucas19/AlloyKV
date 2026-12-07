"""Policy-free byte accounting, session pins and transactional serial migration."""

from collections import Counter
from collections.abc import Callable

from .types import Block, BlockKey, CapacityError, Entry, Snapshot, Tier, TIERS, byte_count, name


class Allocator:
    def __init__(self, gpu_bytes: int, cpu_bytes: int):
        for size in (gpu_bytes, cpu_bytes):
            byte_count(size, "capacity", allow_zero=True)
        self.capacity = dict(zip(TIERS, (gpu_bytes, cpu_bytes)))
        self.committed = dict.fromkeys(TIERS, 0)
        self.reserved = dict.fromkeys(TIERS, 0)
        self.peak_bytes = dict.fromkeys(TIERS, 0)
        self.peak_reserved = dict.fromkeys(TIERS, 0)
        self._blocks: dict[BlockKey, Block] = {}
        self._location: dict[BlockKey, Tier | None] = {}
        self._pins: Counter[tuple[str, BlockKey]] = Counter()
        self._entered: dict[BlockKey, int] = {}
        self._access: dict[BlockKey, int] = {}
        self._order = 0

    def _tick(self) -> int:
        self._order += 1
        return self._order

    def _check_tier(self, tier: Tier) -> None:
        if tier not in TIERS:
            raise ValueError(f"unknown tier: {tier}")

    def free_bytes(self, tier: Tier) -> int:
        self._check_tier(tier)
        return self.capacity[tier] - self.committed[tier] - self.reserved[tier]

    def block(self, key: BlockKey) -> Block:
        if key not in self._blocks:
            raise ValueError(f"unknown block: {key}")
        return self._blocks[key]

    def location(self, key: BlockKey) -> Tier | None:
        self.block(key)
        return self._location[key]

    def pin_count(self, key: BlockKey) -> int:
        return sum(n for (_, k), n in self._pins.items() if k == key)

    def _space(self, tier: Tier, size: int) -> None:
        if size > self.free_bytes(tier):
            raise CapacityError(f"{tier}: need {size} bytes, free {self.free_bytes(tier)}")

    def _sample(self) -> None:
        for tier in TIERS:
            self.peak_bytes[tier] = max(self.peak_bytes[tier], self.committed[tier] + self.reserved[tier])
            self.peak_reserved[tier] = max(self.peak_reserved[tier], self.reserved[tier])

    def allocate(self, block: Block, tier: Tier = "gpu") -> None:
        self._check_tier(tier)
        if block.key in self._blocks:
            raise ValueError(f"duplicate block identity: {block.key}")
        self._space(tier, block.size_bytes)
        self._blocks[block.key] = block
        self._location[block.key] = tier
        self.committed[tier] += block.size_bytes
        self._entered[block.key] = self._access[block.key] = self._tick()
        self._sample()

    def restore(self, key: BlockKey, tier: Tier = "gpu") -> None:
        """Materialize an absent independent unit after modeled recomputation."""
        self._check_tier(tier)
        block = self.block(key)
        if self.location(key) is not None:
            raise ValueError("restore requires an absent block")
        self._space(tier, block.size_bytes)
        self._location[key] = tier
        self.committed[tier] += block.size_bytes
        self._entered[key] = self._tick()
        self._sample()

    def acquire(self, key: BlockKey, session: str, target_tier: Tier = "gpu") -> None:
        name(session, "session")
        self._check_tier(target_tier)
        if self.location(key) != target_tier:
            raise ValueError("restore or migrate to the target tier before acquiring")
        self._pins[session, key] += 1
        self._access[key] = self._tick()

    def release(self, key: BlockKey, session: str) -> None:
        self.block(key)
        if self._pins[session, key] == 0:
            raise ValueError(f"session {session!r} does not hold {key}")
        self._pins[session, key] -= 1
        if not self._pins[session, key]:
            del self._pins[session, key]

    def migrate(self, key: BlockKey, target_tier: Tier, copy: Callable[[], None] | None = None) -> None:
        self._check_tier(target_tier)
        block = self.block(key)
        source = self.location(key)
        if source is None:
            raise ValueError("cannot migrate an absent block")
        if source == target_tier:
            return
        if self.pin_count(key):
            raise CapacityError("cannot migrate a pinned block")
        self._space(target_tier, block.size_bytes)
        self.reserved[target_tier] += block.size_bytes
        self._sample()
        try:
            if copy is not None:
                copy()
        except Exception:
            self.reserved[target_tier] -= block.size_bytes
            raise
        self.reserved[target_tier] -= block.size_bytes
        self.committed[target_tier] += block.size_bytes
        self._location[key] = target_tier
        self.committed[source] -= block.size_bytes
        self._entered[key] = self._tick()
        self._sample()

    def evict(self, key: BlockKey) -> None:
        source = self.location(key)
        if self.pin_count(key):
            raise CapacityError("cannot evict a pinned block")
        if source is None:
            return
        self.committed[source] -= self.block(key).size_bytes
        self._location[key] = None

    def snapshot(self) -> Snapshot:
        return Snapshot(
            tuple(Entry(self._blocks[k], self._location[k], self.pin_count(k), self._entered[k], self._access[k])
                  for k in sorted(self._blocks)),
            tuple(self.capacity[t] for t in TIERS),
            tuple(self.committed[t] for t in TIERS),
            tuple(self.reserved[t] for t in TIERS),
        )

    def check_invariants(self) -> None:
        for tier in TIERS:
            actual = sum(b.size_bytes for k, b in self._blocks.items() if self._location[k] == tier)
            if actual != self.committed[tier] or not 0 <= actual + self.reserved[tier] <= self.capacity[tier]:
                raise AssertionError(f"capacity/accounting invariant failed: {tier}")
            if self.reserved[tier] < 0:
                raise AssertionError("negative reservation")
        if any(n <= 0 or self._location[k] is None for (_, k), n in self._pins.items()):
            raise AssertionError("invalid pin")
