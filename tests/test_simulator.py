import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from alloykv.cost import TransferCost
from alloykv.policies import Policy
from alloykv.simulator import Config, Simulator
from alloykv.trace import Event, generate_trace, read_trace, write_trace

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "benchmarks/traces/tiny.jsonl"


class SimulatorTests(unittest.TestCase):
    def test_hand_calculated_trace_and_source_protection(self):
        config = Config(8, 4, TransferCost(0.1, 4), TransferCost(0.2, 2))
        expected = {"fifo": (8.4, 3, 1, 2.2, 5.1), "lru": (3.3, 2, 0, 0, 2.2)}
        for policy, (total, moves, recomputes, p50, p95) in expected.items():
            sim = Simulator(config, Policy(policy))
            result = sim.run(read_trace(TINY))
            self.assertEqual(result["status"], "ok")
            self.assertAlmostEqual(result["modeled_blocking_ms"], total)
            self.assertEqual(result["counts"]["migrations"], moves)
            self.assertEqual(result["counts"]["recomputes"], recomputes)
            self.assertAlmostEqual(result["modeled_retrieval_p50_ms"], p50)
            self.assertAlmostEqual(result["modeled_retrieval_p95_ms"], p95)
            self.assertEqual(result["outstanding_pins"], 0)
            self.assertAlmostEqual(sum(e["modeled_blocking_ms"] for e in sim.log), total)
            transfers = sum(result["transfer_service_ms"].values())
            self.assertAlmostEqual(result["modeled_blocking_ms"], transfers + result["recompute_ms"])

    def test_all_fit_negative_control_has_no_stalls(self):
        events = generate_trace(blocks=5, block_bytes=4, seed=7, requests=30)
        for policy in ("fifo", "lru"):
            r = Simulator(Config(20, 0), Policy(policy)).run(events)
            self.assertEqual(r["modeled_blocking_ms"], 0)
            self.assertEqual(r["block_hit_rate"]["gpu"], 1)
            self.assertEqual(r["counts"]["recomputes"], 0)

    def test_zero_cpu_capacity_recomputes_without_transfers(self):
        r = Simulator(Config(4, 0), Policy("lru")).run(read_trace(TINY))
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["transfer_bytes"], {})
        self.assertEqual(r["counts"]["recomputes"], 3)
        self.assertEqual(r["modeled_blocking_ms"], 10)

    def test_pin_pressure_fails_explicitly_and_preserves_live_block(self):
        events = [Event(0, "insert", "s", "a", bytes=4, recompute_ms=1),
                  Event(1, "acquire", "s", "a"),
                  Event(2, "insert", "s", "b", bytes=4, recompute_ms=1)]
        sim = Simulator(Config(4, 4), Policy("lru"))
        r = sim.run(events)
        self.assertEqual(r["status"], "failed")
        self.assertEqual(r["counts"]["capacity_failures"], 1)
        self.assertEqual(r["outstanding_pins"], 1)
        self.assertEqual(r["final_committed_bytes"], {"gpu": 4, "cpu": 0})
        self.assertIn("error", sim.log[-1])

    def test_invalid_session_release_is_an_error(self):
        events = [Event(0, "insert", "s", "a", bytes=1, recompute_ms=1),
                  Event(1, "acquire", "s", "a"), Event(2, "release", "other", "a")]
        r = Simulator(Config(1, 0), Policy("fifo")).run(events)
        self.assertEqual(r["counts"]["invalid_events"], 1)
        self.assertEqual(r["outstanding_pins"], 1)

    def test_byte_hit_rates_weight_variable_block_sizes(self):
        events = [Event(0, "insert", "s", "a", bytes=1, recompute_ms=1),
                  Event(1, "insert", "s", "b", bytes=9, recompute_ms=1),
                  Event(2, "acquire", "s", "b"), Event(3, "release", "s", "b"),
                  Event(4, "acquire", "s", "a"), Event(5, "release", "s", "a")]
        r = Simulator(Config(9, 10), Policy("lru")).run(events)
        # One GPU hit of 9 bytes and one CPU hit of 1 byte.
        self.assertEqual(r["block_hit_rate"]["cpu"], 0.5)
        self.assertEqual(r["byte_hit_rate"]["cpu"], 0.1)
        self.assertEqual(r["byte_hit_rate"]["gpu"], 0.9)
        self.assertEqual(r["counts"]["demand_bytes"], 10)

    def test_determinism_and_budget_sweep(self):
        for seed in range(5):
            events = generate_trace(seed=seed, blocks=10, block_bytes=4, requests=50)
            self.assertEqual(events, generate_trace(seed=seed, blocks=10, block_bytes=4, requests=50))
            for policy in ("fifo", "lru"):
                for gpu, cpu in ((4, 0), (8, 8), (20, 40), (40, 0)):
                    config = Config(gpu, cpu)
                    sim = Simulator(config, Policy(policy))
                    r = sim.run(events)
                    self.assertEqual(r, Simulator(config, Policy(policy)).run(events))
                    self.assertEqual(r["status"], "ok")
                    self.assertEqual(r["counts"]["acquires"], 50)
                    for row in sim.log:
                        for tier, limit in (("gpu", gpu), ("cpu", cpu)):
                            self.assertLessEqual(row["committed_bytes"][tier] + row["reserved_bytes"][tier], limit)

    def test_trace_validation_and_round_trip(self):
        bad_lines = ["{}", "[]", '{"t_ms":NaN,"op":"release","session":"s","block":"a"}',
                     '{"t_ms":0,"op":"insert","session":"s","block":"a","bytes":true,"recompute_ms":1}',
                     '{"t_ms":0,"op":"release","session":"s","block":"a","parent":"b"}']
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.jsonl"
            for line in bad_lines:
                path.write_text(line, encoding="utf-8")
                with self.subTest(line=line), self.assertRaises(ValueError):
                    read_trace(path)
            events = generate_trace(seed=19, blocks=2, requests=3)
            write_trace(events, path)
            self.assertEqual(read_trace(path), events)
            write_trace(list(reversed(events)), path)
            with self.assertRaises(ValueError):
                read_trace(path)

    def test_transfer_model_rejects_invalid_values(self):
        for startup, bandwidth in ((-1, 1), (0, 0), (0, float("inf")), (float("nan"), 1)):
            with self.subTest(startup=startup, bandwidth=bandwidth), self.assertRaises(ValueError):
                TransferCost(startup, bandwidth)

    def test_cli_generates_reproducible_outputs_and_failure_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "run"
            cmd = [sys.executable, "-m", "alloykv", "run", str(TINY), "--gpu-bytes", "8", "--cpu-bytes", "4", "--output", str(out)]
            first = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            original = {p.name: p.read_bytes() for p in out.iterdir()}
            self.assertEqual(len(original), 11)
            self.assertEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode, 0)
            self.assertEqual(original, {p.name: p.read_bytes() for p in out.iterdir()})
            r = json.loads((out / "lru.json").read_text())
            self.assertEqual(len(r["trace_sha256"]), 64)
            cmd[cmd.index("--gpu-bytes") + 1] = "0"
            self.assertEqual(subprocess.run(cmd, cwd=ROOT, capture_output=True).returncode, 2)
            self.assertEqual(json.loads((out / "lru.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
