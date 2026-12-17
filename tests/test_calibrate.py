import unittest

from alloykv.calibrate import compare

DUMMY = "0" * 64


class CalibrateTests(unittest.TestCase):
    def test_token_weighting_and_pp(self):
        sims = {("a", "s", "0"): (100, 40, DUMMY), ("a", "s", "1"): (400, 350, DUMMY),
                ("b", "s", "2"): (100, 25, DUMMY)}
        refs = {("a", "s", "0"): (100, 55, DUMMY), ("a", "s", "1"): (400, 340, DUMMY),
                ("b", "s", "2"): (100, 22, DUMMY)}
        r = compare(sims, refs)
        self.assertEqual(r["cells"]["a"]["absolute_gap_pp"], 1)
        self.assertEqual(r["mean_absolute_gap_pp"], 2)
        self.assertEqual(r["max_cell_gap_pp"], 3)
        self.assertTrue(r["passes_proposed_limits"])

    def test_missing_identical_turn_not_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, "unmatched"):
            compare({}, {("a", "s", "0"): (100, 40, DUMMY)})

    def test_same_length_but_different_prompt_not_comparable(self):
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            compare({("a", "s", "0"): (100, 40, DUMMY)}, {("a", "s", "0"): (100, 40, "1" * 64)})
