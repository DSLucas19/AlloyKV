import random
import unittest
from dataclasses import FrozenInstanceError

from alloykv.allocator import Allocator
from alloykv.types import Block, BlockKey, CapacityError


def block(label="a", size=4, namespace="model-v1"):
    return Block(BlockKey(namespace, label), size, 3.0)


class AllocatorTests(unittest.TestCase):
    def test_pin_ownership_and_shared_lifetime(self):
        a = Allocator(4, 4)
        b = block()
        a.allocate(b)
        a.acquire(b.key, "s1")
        a.acquire(b.key, "s2")
        with self.assertRaises(ValueError):
            a.release(b.key, "stranger")
        a.release(b.key, "s1")
        with self.assertRaises(CapacityError):
            a.evict(b.key)
        with self.assertRaises(CapacityError):
            a.migrate(b.key, "cpu")
        a.release(b.key, "s2")
        a.migrate(b.key, "cpu")
        self.assertEqual(a.committed, {"gpu": 0, "cpu": 4})
        a.check_invariants()

    def test_migration_reserves_space_and_rolls_back_on_copy_failure(self):
        a = Allocator(4, 4)
        b = block()
        a.allocate(b)

        def fail_copy():
            self.assertEqual(a.location(b.key), "gpu")
            self.assertEqual(a.committed, {"gpu": 4, "cpu": 0})
            self.assertEqual(a.reserved, {"gpu": 0, "cpu": 4})
            a.check_invariants()
            raise OSError("injected copy failure")

        with self.assertRaises(OSError):
            a.migrate(b.key, "cpu", fail_copy)
        self.assertEqual(a.location(b.key), "gpu")
        self.assertEqual(a.reserved, {"gpu": 0, "cpu": 0})
        a.check_invariants()

    def test_oversize_and_full_destination_do_not_lose_source(self):
        a = Allocator(4, 0)
        with self.assertRaises(CapacityError):
            a.allocate(block(size=5))
        self.assertEqual(a.snapshot().entries, ())
        b = block()
        a.allocate(b)
        with self.assertRaises(CapacityError):
            a.migrate(b.key, "cpu")
        self.assertEqual(a.location(b.key), "gpu")
        a.check_invariants()

    def test_namespaces_are_isolated_and_identity_cannot_be_redefined(self):
        a = Allocator(8, 0)
        b, c = block(), block(namespace="different-model")
        a.allocate(b)
        a.allocate(c)
        with self.assertRaises(ValueError):
            a.allocate(block(size=1))
        a.evict(b.key)
        self.assertEqual(a.location(c.key), "gpu")
        self.assertIsNone(a.location(b.key))
        with self.assertRaises(ValueError):
            a.acquire(b.key, "s1")
        a.restore(b.key)
        a.check_invariants()

    def test_snapshot_cannot_mutate_allocator_metadata(self):
        a = Allocator(4, 4)
        a.allocate(block())
        with self.assertRaises(FrozenInstanceError):
            a.snapshot().entries[0].tier = "cpu"

    def test_integer_capacity_and_finite_metadata_validation(self):
        for size in (-1, 1.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                Allocator(size, 0)
        for size in (0, -1, 1.5, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                block(size=size)
        for cost in (-1, float("nan"), float("inf")):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                Block(BlockKey("m", "a"), 1, cost)

    def test_random_state_transitions_conserve_bytes(self):
        # Independent occupancy calculation across successes and rejected operations.
        rng = random.Random(19)
        a = Allocator(12, 8)
        blocks = [block(str(i), size=(i % 4) + 1) for i in range(5)]
        for b in blocks:
            a.allocate(b)
        held = set()
        for _ in range(500):
            b = rng.choice(blocks)
            action = rng.choice(("acquire", "release", "evict", "restore", "migrate"))
            try:
                if action == "acquire" and b.key not in held:
                    a.acquire(b.key, "s")
                    held.add(b.key)
                elif action == "release" and b.key in held:
                    a.release(b.key, "s")
                    held.remove(b.key)
                elif action == "evict":
                    a.evict(b.key)
                elif action == "restore":
                    a.restore(b.key, rng.choice(("gpu", "cpu")))
                elif action == "migrate":
                    a.migrate(b.key, rng.choice(("gpu", "cpu")))
            except ValueError:
                pass
            a.check_invariants()
            for tier in ("gpu", "cpu"):
                expected = sum(b.size_bytes for b in blocks if a.location(b.key) == tier)
                self.assertEqual(a.committed[tier], expected)
            self.assertEqual(sum(e.pins for e in a.snapshot().entries), len(held))
