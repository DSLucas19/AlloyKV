import csv
import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from alloykv.benchmark import protocol, run_benchmark, scenarios, source_digest
from alloykv.cost import TransferCost
from alloykv.policies import POLICIES, EvictionCost, Policy
from alloykv.report import comparison, reduction
from alloykv.reuse import ReuseEstimator
from alloykv.simulator import Config, Simulator
from alloykv.trace import PATTERNS, Event, generate_trace, read_trace
from alloykv.types import Block, BlockKey, Entry, Snapshot


class ReuseAndPolicyTests(unittest.TestCase):
    def test_old_evidence_decays_and_new_hot_set_can_replace_it(self):
        a, b = BlockKey("m", "a"), BlockKey("m", "b")
        estimator = ReuseEstimator(half_life=2)
        estimator.register(a)
        estimator.register(b)
        for _ in range(8):
            estimator.observe(a)
        self.assertGreater(estimator.estimate(a), estimator.estimate(b))
        old = estimator.estimate(a)
        estimator.observe(b)
        estimator.observe(b)
        self.assertAlmostEqual(estimator.estimate(a), old / 2)
        for _ in range(6):
            estimator.observe(b)
        self.assertGreater(estimator.estimate(b), estimator.estimate(a))

    def test_hardware_changes_selection_with_the_same_history(self):
        a, b = Block(BlockKey("m", "a"), 4, 20), Block(BlockKey("m", "b"), 16, 20)
        view = Snapshot((Entry(a, "gpu", 0, 1, 1), Entry(b, "gpu", 0, 2, 2)), (20, 20), (20, 0), (0, 0))
        p = Policy("alloykv", migration_penalty=0)
        p.reuse.register(a.key)
        p.reuse.register(b.key)
        fast = {e.block.key: EvictionCost(TransferCost(0, 4).milliseconds(e.block.size_bytes)) for e in view.entries}
        slow = {e.block.key: EvictionCost(TransferCost(8, 4).milliseconds(e.block.size_bytes)) for e in view.entries}
        self.assertEqual(p.select_victim(view, "gpu", costs=fast), a.key)
        self.assertEqual(p.select_victim(view, "gpu", costs=slow), b.key)
        reuse = Policy("reuse")
        self.assertEqual(reuse.select_victim(view, "gpu", costs=fast), reuse.select_victim(view, "gpu", costs=slow))

    def test_pins_and_exclusions_apply_to_every_policy(self):
        a, b, c = [Block(BlockKey("m", label), 4, 1) for label in "abc"]
        view = Snapshot((Entry(a, "gpu", 1, 1, 1), Entry(b, "gpu", 0, 2, 2), Entry(c, "gpu", 0, 3, 3)),
                        (12, 0), (12, 0), (0, 0))
        costs = {e.block.key: EvictionCost(1) for e in view.entries}
        for kind in POLICIES:
            self.assertEqual(Policy(kind).select_victim(view, "gpu", frozenset((b.key,)), costs), c.key)

    def test_migration_penalty_protects_expensive_eviction(self):
        a, b = [Block(BlockKey("m", label), 4, 1) for label in "ab"]
        view = Snapshot((Entry(a, "gpu", 0, 1, 1), Entry(b, "gpu", 0, 2, 2)), (8, 8), (8, 0), (0, 0))
        costs = {a.key: EvictionCost(1, 10), b.key: EvictionCost(1, 0)}
        self.assertEqual(Policy("alloykv", migration_penalty=0).select_victim(view, "gpu", costs=costs), a.key)
        self.assertEqual(Policy("alloykv", migration_penalty=1).select_victim(view, "gpu", costs=costs), b.key)

    def test_invalid_estimator_parameters_are_rejected(self):
        for half_life in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(half_life=half_life), self.assertRaises(ValueError):
                Policy("alloykv", half_life=half_life)
        with self.assertRaises(ValueError):
            Policy("alloykv", migration_penalty=-1)


class M1ReplayTests(unittest.TestCase):
    def test_expensive_cold_block_is_retained_in_a_cost_sensitive_case(self):
        events = [Event(0, "insert", "s", "a", bytes=4, recompute_ms=100),
                  Event(1, "insert", "s", "b", bytes=4, recompute_ms=1),
                  Event(2, "insert", "s", "c", bytes=4, recompute_ms=1),
                  Event(3, "acquire", "s", "a"), Event(4, "release", "s", "a")]
        config = Config(8, 0)
        lru = Simulator(config, Policy("lru")).run(events)
        alloy = Simulator(config, Policy("alloykv")).run(events)
        self.assertEqual(lru["modeled_blocking_ms"], 100)
        self.assertEqual(alloy["modeled_blocking_ms"], 0)

    def test_copy_vs_recompute_is_shared_by_all_policies(self):
        events = [Event(0, "insert", "s", "a", bytes=4, recompute_ms=1),
                  Event(1, "insert", "s", "b", bytes=4, recompute_ms=1),
                  Event(2, "acquire", "s", "a"), Event(3, "release", "s", "a")]
        for kind in POLICIES:
            result = Simulator(Config(4, 8, TransferCost(0, 0.4), TransferCost(0, 0.4), "cheapest"), Policy(kind)).run(events)
            self.assertEqual(result["counts"]["cpu_recomputes"], 1)
            self.assertEqual(result["counts"]["recomputes"], 1)
            self.assertNotIn("cpu->gpu", result["transfer_bytes"])
            self.assertAlmostEqual(result["modeled_blocking_ms"], sum(result["transfer_service_ms"].values()) + result["recompute_ms"])

    def test_negative_offload_benefit_avoids_wasted_transfers(self):
        events = [Event(0, "insert", "s", "a", bytes=4, recompute_ms=1),
                  Event(1, "insert", "s", "b", bytes=4, recompute_ms=1),
                  Event(2, "acquire", "s", "a"), Event(3, "release", "s", "a")]
        for kind in POLICIES:
            result = Simulator(Config(4, 8, TransferCost(0, 0.4), TransferCost(0, 0.4), "cheapest", "net-benefit"), Policy(kind)).run(events)
            self.assertEqual(result["transfer_bytes"], {})
            self.assertEqual(result["modeled_blocking_ms"], 1)

    def test_no_future_access_information_and_no_policy_state_leak(self):
        prefix = generate_trace(seed=1, blocks=6, block_bytes=4, requests=10)
        changed_future = prefix + [Event(prefix[-1].t_ms + 1, "acquire", "future", "b0")]
        for kind in POLICIES:
            p = Policy(kind, half_life=4)
            first = Simulator(Config(8, 8), p)
            result = first.run(prefix)
            second = Simulator(Config(8, 8), p)
            self.assertEqual(result, second.run(prefix))
            third = Simulator(Config(8, 8), p)
            third.run(changed_future)
            self.assertEqual(first.log, third.log[:len(prefix)])

    def test_cost_uniform_ablation_matches_reuse_when_other_terms_are_equal(self):
        events = generate_trace(seed=3, blocks=8, block_bytes=4, requests=50, profile="uniform")
        a, b = Simulator(Config(12, 0), Policy("reuse")), Simulator(Config(12, 0), Policy("alloykv"))
        ra, rb = a.run(events), b.run(events)
        self.assertEqual(ra["modeled_blocking_ms"], rb["modeled_blocking_ms"])
        choices = lambda sim: [action["block"] for row in sim.log for action in row["actions"] if action["op"] == "choose_victim"]
        self.assertEqual(choices(a), choices(b))

    def test_extended_workloads_conserve_capacity_and_have_identical_demand_counts(self):
        for pattern in PATTERNS:
            for seed in range(5):
                events = generate_trace(seed=seed, blocks=8, block_bytes=4, requests=30, pattern=pattern, profile="mixed")
                fit = sum(e.bytes for e in events if e.op == "insert")
                for kind in POLICIES:
                    for gpu, cpu in ((8, 8), (fit, 0)):
                        sim = Simulator(Config(gpu, cpu, restore_strategy="cheapest", demotion="net-benefit"), Policy(kind))
                        result = sim.run(events)
                        self.assertEqual(result["status"], "ok", (pattern, seed, kind, result["error"]))
                        self.assertEqual(result["counts"]["acquires"], 30)
                        self.assertEqual(result["outstanding_pins"], 0)
                        self.assertLessEqual(result["peak_committed_plus_reserved_bytes"]["gpu"], gpu)
                        self.assertLessEqual(result["peak_committed_plus_reserved_bytes"]["cpu"], cpu)
                        if gpu == fit:
                            self.assertEqual(result["modeled_blocking_ms"], 0)


class BenchmarkTests(unittest.TestCase):
    def test_frozen_splits_cases_and_pairing(self):
        spec = protocol()
        self.assertFalse(set(spec["seeds"]["dev"]) & set(spec["seeds"]["heldout"]))
        self.assertEqual(len(scenarios(spec, "heldout", "core")), 900)
        self.assertEqual(len(scenarios(spec, "heldout", "ablation")), 240)
        with self.assertRaises(ValueError):
            scenarios(spec, "heldout", "core", smoke=True)

    def test_generator_separates_metadata_rng_from_request_rng(self):
        args = dict(seed=19, blocks=16, requests=64, pattern="phase")
        uniform, mixed = generate_trace(**args, profile="uniform"), generate_trace(**args, profile="mixed")
        self.assertEqual([e.key for e in uniform if e.op == "acquire"], [e.key for e in mixed if e.op == "acquire"])
        self.assertGreater(len({e.bytes for e in mixed if e.op == "insert"}), 1)
        self.assertGreater(len({e.recompute_ms for e in mixed if e.op == "insert"}), 1)

    def test_zero_baselines_and_failed_runs_cannot_be_reported_as_wins(self):
        self.assertIsNone(reduction(0, 0))
        rows = [dict(scenario_id="a", seed=1, policy="lru", status="ok", modeled_blocking_ms=5),
                dict(scenario_id="a", seed=1, policy="alloykv", status="failed", modeled_blocking_ms=0)]
        c = comparison(rows, "alloykv")
        self.assertEqual(c["failed_pairs"], 1)
        self.assertEqual(c["wins"], 0)
        self.assertIsNone(c["reduction_pct"])

    def test_smoke_bundle_is_reproducible_and_contains_all_matched_raw_results(self):
        with tempfile.TemporaryDirectory() as temp:
            one, two = Path(temp) / "one", Path(temp) / "two"
            self.assertEqual(run_benchmark(one, smoke=True), 0)
            self.assertEqual(run_benchmark(two, smoke=True), 0)
            first = {str(p.relative_to(one)): p.read_bytes() for p in one.rglob("*") if p.is_file()}
            second = {str(p.relative_to(two)): p.read_bytes() for p in two.rglob("*") if p.is_file()}
            self.assertEqual(first, second)
            manifest = json.loads((one / "manifest.json").read_text())
            self.assertTrue(manifest["complete"])
            self.assertEqual(manifest["source_sha256"], source_digest())
            with (one / "runs.csv").open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(len(rows), 10)
            for scenario_id in {r["scenario_id"] for r in rows}:
                paired = [r for r in rows if r["scenario_id"] == scenario_id]
                self.assertEqual({r["policy"] for r in paired}, set(POLICIES))
                self.assertEqual(len({r["trace_sha256"] for r in paired}), 1)
            hashes = {hashlib.sha256(p.read_bytes()).hexdigest() for p in (one / "traces").iterdir()}
            self.assertEqual(hashes, {r["trace_sha256"] for r in rows})
            self.assertIn("NOT EVALUATED", (one / "report.md").read_text())
            with self.assertRaises(ValueError):
                run_benchmark(one, smoke=True)
