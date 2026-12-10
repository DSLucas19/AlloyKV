"""Completion-gate fixtures only; these numbers are not hardware evidence."""
import copy
import unittest

from alloykv.calibration import profile_from_report
from alloykv.gpu_validation import MODEL, REVISION, check_evidence


def fixture():
    rows = [{"size_bytes": 4096, "host_memory": m, "layout": l, "direction": d,
             "repeat": 0, "host_ms": 0.02, "cuda_event_ms": 0.01}
            for m in ("pinned", "pageable") for l in ("packed", "chunked")
            for d in ("h2d", "d2h")]
    transfer = {"status": "ok", "samples": rows,
                "provenance": {"device_name": "TEST FIXTURE — NOT HARDWARE"},
                "summaries": [{**r, "host_ms": {"median": r["host_ms"]}} for r in rows]}
    prefix = {"status": "ok", "device": "cuda", "model_source": "pretrained",
              "model": MODEL, "resolved_revision": REVISION,
              "measurement_scope": "cuda-whole-prefix-roundtrip",
              "trials": [{"prefix_length": 8, "repeat": 0, "kv_equal": True,
                          "logits_close": True, "greedy_equal": True, "host_pinned": True,
                          "bytes": {"kv_payload": 4096, "h2d": 4096, "d2h": 4096},
                          "recompute_prefill_s": 0.001, "restore_unpack_setup_s": 0.0001,
                          "resident_hit_s": 0.001}]}
    return transfer, profile_from_report(transfer), prefix


class CompletionGateTests(unittest.TestCase):
    def check(self, *args):
        return check_evidence(*args, sizes=(4096,), lengths=(8,), transfer_repeats=1, prefix_repeats=1)

    def test_complete_fixture_accepted(self):
        self.assertEqual(self.check(*fixture()), [])

    def test_missing_or_duplicate_transfer_never_passes(self):
        for duplicate in (False, True):
            transfer, profile, prefix = fixture()
            if duplicate:
                transfer["samples"][-1] = copy.deepcopy(transfer["samples"][0])
            else:
                transfer["samples"].pop()
            self.assertTrue(self.check(transfer, profile, prefix))

    def test_cpu_random_wrong_revision_or_empty_trials_rejected(self):
        for key, value in (("device", "cpu"), ("model_source", "random-init"),
                           ("resolved_revision", "wrong"), ("trials", []), ("status", "blocked")):
            with self.subTest(key=key):
                transfer, profile, prefix = fixture()
                prefix[key] = value
                self.assertTrue(self.check(transfer, profile, prefix))

    def test_corruption_and_missing_transfers_rejected(self):
        for key in ("kv_equal", "logits_close", "greedy_equal", "host_pinned"):
            transfer, profile, prefix = fixture()
            prefix["trials"][0][key] = False
            self.assertTrue(self.check(transfer, profile, prefix))
        transfer, profile, prefix = fixture()
        prefix["trials"][0]["bytes"]["h2d"] = 0
        self.assertTrue(self.check(transfer, profile, prefix))

    def test_nonfinite_timings_or_changed_profile_rejected(self):
        for value in (0, -1, float("nan"), float("inf")):
            transfer, profile, prefix = fixture()
            transfer["samples"][0]["host_ms"] = value
            self.assertTrue(self.check(transfer, profile, prefix))
        transfer, profile, prefix = fixture()
        profile["directions"]["h2d"][0]["milliseconds"] *= 2
        self.assertTrue(self.check(transfer, profile, prefix))


if __name__ == "__main__":
    unittest.main()
