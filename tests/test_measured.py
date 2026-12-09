import json
import tempfile
import unittest
from pathlib import Path


def fixture():
    # Explicit test fixture, NOT a hardware measurement.
    return {"schema_version": 1, "status": "ok", "cost_source": "measured",
            "provenance": {"device": "unit-test fixture, not hardware"},
            "lane": {"host_memory": "pinned", "layout": "packed", "chunk_bytes": None},
            "metric": "host_median_ms", "interpolation": "linear",
            "directions": {d: [{"size_bytes": 4, "milliseconds": v},
                                {"size_bytes": 12, "milliseconds": v * 3}]
                           for d, v in (("h2d", 2.0), ("d2h", 1.0))}}


class MeasuredTests(unittest.TestCase):
    def test_huge_json_milliseconds_are_normalized_to_value_error(self):
        from alloykv.measured import MeasuredProfile
        for direction in ("h2d", "d2h"):
            data = fixture()
            data["directions"][direction][0]["milliseconds"] = 10 ** 1000
            decoded = json.loads(json.dumps(data))
            with self.subTest(direction=direction), self.assertRaises(ValueError):
                MeasuredProfile.from_dict(decoded)

    def test_rejects_untrusted_or_invalid_profiles(self):
        from alloykv.measured import MeasuredProfile
        mutations = [lambda p: p.update(status="blocked"),
                     lambda p: p.update(cost_source="synthetic"),
                     lambda p: p.update(provenance={}),
                     lambda p: p.update(lane={}),
                     lambda p: p.update(interpolation="extrapolate"),
                     lambda p: p["directions"].pop("d2h")]
        for value in (0, -1, float("nan"), float("inf"), True):
            mutations.append(lambda p, v=value: p["directions"]["h2d"][0].update(milliseconds=v))
        for value in (0, True, 4.5):
            mutations.append(lambda p, v=value: p["directions"]["h2d"][0].update(size_bytes=v))
        mutations.append(lambda p: p["directions"]["h2d"].append(p["directions"]["h2d"][0]))
        for mutate in mutations:
            data = fixture()
            mutate(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                MeasuredProfile.from_dict(data)

    def test_cli_rejects_huge_json_milliseconds_without_output(self):
        from alloykv.cli import main
        root = Path(__file__).resolve().parents[1]
        data = fixture()
        data["directions"]["h2d"][0]["milliseconds"] = 10 ** 1000
        with tempfile.TemporaryDirectory() as temp:
            profile = Path(temp) / "profile.json"
            profile.write_text(json.dumps(data))
            output = Path(temp) / "run"
            self.assertEqual(main(["run", str(root / "benchmarks/traces/tiny.jsonl"),
                                   "--measured-profile", str(profile),
                                   "--output", str(output)]), 2)
            self.assertFalse(output.exists())

    def test_cli_replays_with_measured_inputs_and_serializable_provenance(self):
        from alloykv.cli import main
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            profile = Path(temp) / "profile.json"
            profile.write_text(json.dumps(fixture()))
            output = Path(temp) / "run"
            rc = main(["run", str(root / "benchmarks/traces/tiny.jsonl"),
                       "--gpu-bytes", "8", "--cpu-bytes", "4", "--policy", "lru",
                       "--measured-profile", str(profile), "--output", str(output)])
            self.assertEqual(rc, 0)
            result = json.loads((output / "lru.json").read_text())
            self.assertEqual(result["cost_source"], "modeled_from_measured")
            self.assertEqual(result["measured_profile"], fixture())
            # LRU makes one 4-byte D2H demotion and one 4-byte H2D restore.
            self.assertEqual(result["modeled_blocking_ms"], 3.0)

    def test_config_accepts_plain_milliseconds_objects_without_dataclass_serialization(self):
        from alloykv.simulator import Config, Simulator
        from alloykv.policies import Policy
        from alloykv.trace import read_trace
        class ConstantCost:
            def milliseconds(self, size_bytes):
                return 0.5
        root = Path(__file__).resolve().parents[1]
        result = Simulator(Config(8, 4, ConstantCost(), ConstantCost()), Policy("lru")).run(
            read_trace(root / "benchmarks/traces/tiny.jsonl"))
        json.dumps(result)
        self.assertEqual(result["modeled_blocking_ms"], 1.0)
        self.assertEqual(result["config"]["cpu_to_gpu"]["model"], "ConstantCost")

    def test_measured_cli_rejects_out_of_range_sizes_even_without_transfers(self):
        from alloykv.cli import main
        with tempfile.TemporaryDirectory() as temp:
            p, trace, output = Path(temp)/"profile.json", Path(temp)/"trace.jsonl", Path(temp)/"run"
            p.write_text(json.dumps(fixture()))
            trace.write_text(json.dumps({"t_ms": 0, "op": "insert", "session": "s", "block": "a",
                                         "bytes": 16, "recompute_ms": 1}) + "\n")
            self.assertEqual(main(["run", str(trace), "--measured-profile", str(p),
                                   "--output", str(output)]), 2)
            self.assertFalse(output.exists())

    def test_direct_config_recognizes_measured_costs_and_keeps_provenance(self):
        from alloykv.measured import MeasuredProfile
        from alloykv.simulator import Config, Simulator
        from alloykv.policies import Policy
        from alloykv.trace import read_trace
        profile = MeasuredProfile.from_dict(fixture())
        root = Path(__file__).resolve().parents[1]
        result = Simulator(Config(8, 4, profile.gpu_to_cpu, profile.cpu_to_gpu), Policy("lru")).run(
            read_trace(root / "benchmarks/traces/tiny.jsonl"))
        self.assertEqual(result["cost_source"], "modeled_from_measured")
        self.assertEqual(result["config"]["cpu_to_gpu"]["provenance"], fixture()["provenance"])

    def test_directional_lookup_interpolates_only_inside_table(self):
        from alloykv.measured import MeasuredProfile
        profile = MeasuredProfile.from_dict(fixture())
        self.assertEqual(profile.cpu_to_gpu.milliseconds(4), 2.0)
        self.assertEqual(profile.cpu_to_gpu.milliseconds(8), 4.0)
        self.assertEqual(profile.gpu_to_cpu.milliseconds(8), 2.0)
        for size in (0, 3, 13, True, 4.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                profile.cpu_to_gpu.milliseconds(size)
