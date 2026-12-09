import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class CalibrationTests(unittest.TestCase):
    def test_rejects_unbounded_or_invalid_work_before_loading_torch(self):
        from alloykv.cli import main
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "invalid.json"
            for flags in (["--sizes", "0"], ["--sizes", "1073741825"],
                          ["--repeats", "0"], ["--repeats", "10001"],
                          ["--warmup", "-1"], ["--warmup", "1001"],
                          ["--chunk-bytes", "0"], ["--sizes", "4", "4"]):
                with self.subTest(flags=flags):
                    self.assertEqual(main(["calibrate", "--output", str(output), *flags]), 2)
                    self.assertFalse(output.exists())

    def test_measure_preallocated_copies_excludes_warmup_and_reports_both_clocks(self):
        from alloykv.calibration import measure_copies
        # CPU-only instrumentation double, never emitted as CUDA measurements.
        class Tensor:
            def __init__(self):
                self.copies = 0
            def copy_(self, source, non_blocking):
                self.copies += 1
                self.source = source
                self.non_blocking = non_blocking
        class Event:
            def record(self):
                pass
            def elapsed_time(self, other):
                return 0.125
        class Cuda:
            synchronizations = 0
            def Event(self, enable_timing):
                return Event()
            def synchronize(self):
                self.synchronizations += 1
        a, b, source, cuda = Tensor(), Tensor(), object(), Cuda()
        samples = measure_copies([(a, source), (b, source)], cuda, warmup=2, repeats=3)
        self.assertEqual(len(samples), 3)
        self.assertEqual((a.copies, b.copies), (5, 5))
        self.assertIs(a.source, source)
        self.assertTrue(a.non_blocking)
        self.assertEqual(cuda.synchronizations, 11)  # event init + two per iteration
        for row in samples:
            self.assertGreater(row["host_ms"], 0)
            self.assertEqual(row["cuda_event_ms"], 0.125)

    def test_cuda_lane_matrix_uses_preallocated_views_and_summarizes_raw_samples(self):
        from alloykv.cli import main
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        # Instrumentation-only backend double; artifacts stay in this temporary test.
        tensor = MagicMock()
        torch = SimpleNamespace(__version__="test-double", version=SimpleNamespace(cuda="test"),
                                uint8="uint8", empty=MagicMock(return_value=tensor))
        torch.cuda = MagicMock()
        torch.cuda.is_available.return_value = True
        torch.cuda.current_device.return_value = 0
        torch.cuda.get_device_name.return_value = "test double, not hardware"
        torch.cuda.get_device_properties.return_value = SimpleNamespace(
            total_memory=4096, major=0, minor=0, multi_processor_count=1)
        timing = [{"host_ms": 0.2, "cuda_event_ms": 0.1},
                  {"host_ms": 0.4, "cuda_event_ms": 0.2}]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "fixture.json"
            profile_output = Path(temp) / "profile.json"
            with patch.dict("sys.modules", {"torch": torch}), patch(
                    "alloykv.calibration.measure_copies", return_value=timing) as measure:
                rc = main(["calibrate", "--sizes", "16", "--chunk-bytes", "6",
                           "--warmup", "1", "--repeats", "2", "--output", str(output),
                           "--profile-output", str(profile_output)])
            self.assertEqual(rc, 0)
            from alloykv.measured import MeasuredProfile
            exported = MeasuredProfile.from_dict(json.loads(profile_output.read_text()))
            self.assertAlmostEqual(exported.cpu_to_gpu.milliseconds(16), 0.3)
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "ok")
            self.assertEqual(len(report["summaries"]), 8)
            self.assertEqual(len(report["samples"]), 16)
            self.assertEqual(measure.call_count, 8)
            self.assertEqual(sorted(len(c.args[0]) for c in measure.call_args_list), [1]*4 + [3]*4)
            for call in measure.call_args_list:
                self.assertEqual(call.kwargs, {"warmup": 1, "repeats": 2})
            for row in report["summaries"]:
                self.assertAlmostEqual(row["host_ms"]["median"], 0.3)
                self.assertEqual(row["host_ms"]["min"], 0.2)
                self.assertEqual(row["host_ms"]["max"], 0.4)
                self.assertEqual(row["sample_count"], 2)
            self.assertEqual(report["provenance"]["device_name"], "test double, not hardware")

    def test_profile_export_selects_only_pinned_packed_and_refuses_blocked(self):
        from alloykv.calibration import profile_from_report
        from alloykv.measured import MeasuredProfile
        report = {"status": "ok", "provenance": {"device": "test fixture, not hardware"},
                  "summaries": [{"host_memory": memory, "layout": layout,
                                 "size_bytes": size, "direction": direction,
                                 "host_ms": {"median": elapsed}}
                                for memory in ("pinned", "pageable")
                                for layout in ("packed", "chunked")
                                for direction, elapsed in (("h2d", 2.0), ("d2h", 1.0))
                                for size in (4, 12)]}
        data = profile_from_report(report)
        profile = MeasuredProfile.from_dict(data)
        self.assertEqual(profile.cpu_to_gpu.milliseconds(8), 2.0)
        self.assertEqual(profile.gpu_to_cpu.milliseconds(8), 1.0)
        self.assertEqual(data["lane"], {"host_memory": "pinned", "layout": "packed", "chunk_bytes": None})
        report["status"] = "blocked"
        with self.assertRaises(ValueError):
            profile_from_report(report)

    def test_cli_profile_output_is_blocked_when_cuda_unavailable(self):
        from alloykv.cli import main
        with tempfile.TemporaryDirectory() as temp:
            output, profile = Path(temp) / "report.json", Path(temp) / "profile.json"
            with patch.dict("sys.modules", {"torch": None}):
                self.assertEqual(main(["calibrate", "--output", str(output),
                                       "--profile-output", str(profile)]), 2)
            data = json.loads(profile.read_text())
            self.assertEqual(data["status"], "blocked")
            self.assertEqual(data["samples"], [])
            from alloykv.measured import MeasuredProfile
            with self.assertRaises(ValueError):
                MeasuredProfile.from_dict(data)

    def test_real_cuda_transfers(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable: real transfer timings not exercised")
        from alloykv.cli import main
        with tempfile.TemporaryDirectory() as temp:
            output, profile = Path(temp) / "report.json", Path(temp) / "profile.json"
            self.assertEqual(main(["calibrate", "--sizes", "1024", "4096", "--repeats", "2",
                                   "--warmup", "1", "--chunk-bytes", "512", "--output", str(output),
                                   "--profile-output", str(profile)]), 0)
            report = json.loads(output.read_text())
            self.assertEqual(len(report["samples"]), 32)
            self.assertEqual(len(report["summaries"]), 16)
            from alloykv.measured import MeasuredProfile
            self.assertGreater(MeasuredProfile.from_dict(json.loads(profile.read_text())).cpu_to_gpu.milliseconds(2048), 0)

    def test_unavailable_cuda_writes_blocked_artifact_without_fake_samples(self):
        from alloykv.cli import main
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "calibration.json"
            with patch.dict("sys.modules", {"torch": None}):
                rc = main(["calibrate", "--sizes", "1024", "--repeats", "2",
                           "--output", str(output)])
            self.assertNotEqual(rc, 0)
            report = json.loads(output.read_text())
            self.assertEqual(report["status"], "blocked")
            self.assertEqual(report["samples"], [])
            self.assertTrue(report["error"])
            self.assertIn("python", report["provenance"])
            self.assertEqual(report["parameters"]["sizes"], [1024])
            self.assertEqual(report["parameters"]["repeats"], 2)
