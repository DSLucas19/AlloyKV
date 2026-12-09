"""Complete-prefix reuse tests; optional ML dependencies never download."""
import importlib.util
import unittest

from alloykv import prefix


class IdentityTests(unittest.TestCase):
    def test_cli_blocked_run_writes_artifact_and_fails(self):
        import tempfile
        import json
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "blocked.json"
            with patch.object(prefix, "run_experiment", side_effect=RuntimeError("CUDA unavailable")):
                code = prefix.main(["--device", "cuda", "--output", str(target)])
            self.assertNotEqual(code, 0)
            evidence = json.loads(target.read_text())
            self.assertEqual(evidence["status"], "blocked")
            self.assertIn("CUDA unavailable", evidence["error"])
            self.assertEqual(evidence["trials"], [])

    def test_identity_rejects_any_context_difference(self):
        fields = dict(model="tiny", revision="abc", dtype="float32",
                      position_config={"rope_theta": 10000}, prefix_tokens=[1, 2, 3])
        identity = prefix.CacheIdentity.create(**fields)
        self.assertEqual(identity, prefix.CacheIdentity.create(**fields))
        for key, value in dict(model="other", revision="def", dtype="float16",
                               position_config={"rope_theta": 20000},
                               prefix_tokens=[9, 2, 3]).items():
            changed = dict(fields, **{key: value})
            with self.assertRaisesRegex(ValueError, "identity"):
                prefix.require_identity(identity, prefix.CacheIdentity.create(**changed))

    def test_revision_default_only_applies_to_default_model(self):
        self.assertEqual(prefix.resolve_revision(prefix.DEFAULT_MODEL, None), prefix.DEFAULT_REVISION)
        self.assertIsNone(prefix.resolve_revision("custom/model", None))
        self.assertEqual(prefix.resolve_revision("custom/model", "pinned"), "pinned")


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch unavailable")
class SnapshotTests(unittest.TestCase):
    def test_noncontiguous_capture_allocates_only_pack_and_host_buffers(self):
        import torch
        from torch.profiler import ProfilerActivity, profile
        identity = prefix.CacheIdentity.create(model="tiny", revision="a", dtype="float32",
                                              position_config={}, prefix_tokens=[1, 2])
        layers = tuple(tuple(torch.arange(96, dtype=torch.float32).reshape(1, 3, 4, 8)
                             .transpose(1, 2) for _ in range(2)) for _ in range(2))
        self.assertTrue(all(not t.is_contiguous() for layer in layers for t in layer))
        payload = sum(t.numel() * t.element_size() for layer in layers for t in layer)
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            snapshot = prefix.HostSnapshot.capture(layers, identity)
        # Sum positive self allocations: frees must not hide transient reshape copies.
        allocated = sum(max(0, event.self_cpu_memory_usage) for event in prof.events())
        self.assertEqual(allocated, 2 * payload, "only packed and host payloads may allocate")
        self.assertEqual(snapshot.nbytes, payload)
        restored = snapshot.restore(identity, "cpu")
        for expected, actual in zip(layers, restored):
            for a, b in zip(expected, actual):
                self.assertTrue(torch.equal(a, b))

    def test_complete_snapshot_roundtrip_is_exact_and_identity_checked(self):
        import torch
        identity = prefix.CacheIdentity.create(model="tiny", revision="a", dtype="float32",
                                              position_config={}, prefix_tokens=[1, 2])
        layers = tuple((torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4) + i,
                        torch.ones(1, 2, 3, 4) * i) for i in range(2))
        snapshot = prefix.HostSnapshot.capture(layers, identity)
        restored = snapshot.restore(identity, "cpu")
        self.assertEqual(snapshot.nbytes, 384)
        for expected, actual in zip(layers, restored):
            for a, b in zip(expected, actual):
                self.assertTrue(torch.equal(a, b))
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
        changed = prefix.CacheIdentity.create(model="tiny", revision="b", dtype="float32",
                                             position_config={}, prefix_tokens=[1, 2])
        with self.assertRaises(ValueError):
            snapshot.restore(changed, "cpu")


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "optional ML dependencies unavailable")
class ModelTests(unittest.TestCase):
    def test_corrupted_snapshot_reports_failure_not_success(self):
        import tempfile
        import json
        from pathlib import Path
        from unittest.mock import patch
        original = prefix.HostSnapshot.restore
        def corrupt(snapshot, identity, device):
            layers = original(snapshot, identity, device)
            layers[0][0].add_(10)
            return layers
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "failed.json"
            with patch.object(prefix.HostSnapshot, "restore", corrupt):
                code = prefix.main(["--random-model", "--prefix-lengths", "5", "--repeats", "1",
                                    "--new-tokens", "3", "--output", str(target)])
            self.assertNotEqual(code, 0)
            evidence = json.loads(target.read_text())
            self.assertEqual(evidence["status"], "failed")
            self.assertIn("kv_mismatch", evidence["trials"][0]["failure_reasons"])

    def test_nonfinite_restore_is_structured_failure(self):
        import tempfile
        import json
        from pathlib import Path
        from unittest.mock import patch
        original = prefix.HostSnapshot.restore
        def corrupt(snapshot, identity, device):
            layers = original(snapshot, identity, device)
            layers[0][0].fill_(float("nan"))
            return layers
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "failed.json"
            with patch.object(prefix.HostSnapshot, "restore", corrupt):
                code = prefix.main(["--random-model", "--prefix-lengths", "5", "--repeats", "1",
                                    "--new-tokens", "2", "--output", str(target)])
            self.assertNotEqual(code, 0)
            evidence = json.loads(target.read_text())
            self.assertEqual(evidence["status"], "failed")
            self.assertIsNone(evidence["trials"][0]["max_abs_error"])

    def test_cpu_cli_writes_actual_model_evidence(self):
        import tempfile
        import json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "prefix.json"
            code = prefix.main(["--random-model", "--device", "cpu", "--prefix-lengths", "5",
                                "--repeats", "1", "--new-tokens", "2", "--output", str(target)])
            self.assertEqual(code, 0)
            evidence = json.loads(target.read_text())
            self.assertEqual(evidence["status"], "ok")
            self.assertEqual(evidence["trials"][0]["max_abs_error"], 0.0)

    def test_cuda_real_tiny_qwen_complete_prefix_reuse(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable; real CUDA prefix integration not executed")
        result = prefix.run_experiment(device="cuda", random_model=True,
                                       prefix_lengths=[4, 9], repeats=2, new_tokens=3, seed=7)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["model_source"], "random-init")
        self.assertEqual(result["model_config"]["model_type"], "qwen2")
        self.assertEqual(result["device"], "cuda")
        self.assertEqual(result["measurement_scope"], "cuda-whole-prefix-roundtrip")
        self.assertEqual(len(result["trials"]), 4)
        for trial in result["trials"]:
            self.assertTrue(trial["kv_equal"])
            self.assertTrue(trial["logits_close"])
            self.assertTrue(trial["greedy_equal"])
            self.assertEqual(trial["failure_reasons"], [])
            self.assertTrue(trial["host_pinned"])
            self.assertEqual(trial["logit_positions_compared"], 4)
            self.assertEqual(len(trial["restored_tokens"]), 3)
            payload = trial["bytes"]["kv_payload"]
            self.assertGreater(payload, 0)
            for field in ("snapshot_host", "pack_device_temporary", "restore_device_staging",
                          "restored_kv", "pack_copy", "unpack_copy", "d2h", "h2d"):
                self.assertEqual(trial["bytes"][field], payload)
            self.assertEqual(trial["bytes"]["cpu_capture_copy"], 0)
            self.assertEqual(trial["bytes"]["cpu_restore_copy"], 0)

    def test_real_tiny_qwen_complete_prefix_reuse(self):
        result = prefix.run_experiment(device="cpu", random_model=True, prefix_lengths=[4, 9],
                                       repeats=2, new_tokens=3, seed=7)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["model_source"], "random-init")
        self.assertEqual(result["measurement_scope"], "cpu-mechanics-only")
        self.assertEqual(result["model_config"]["model_type"], "qwen2")
        self.assertIn("CPU reference", result["memory_notes"])
        self.assertEqual(len(result["trials"]), 4)
        for trial in result["trials"]:
            self.assertTrue(trial["kv_equal"])
            self.assertTrue(trial["logits_close"])
            self.assertTrue(trial["greedy_equal"])
            self.assertGreater(trial["bytes"]["snapshot_host"], 0)
            self.assertGreaterEqual(trial["restore_unpack_setup_s"], 0)
            self.assertEqual(trial["logit_positions_compared"], 4)
            self.assertEqual(len(trial["restored_tokens"]), 3)


if __name__ == "__main__":
    unittest.main()
