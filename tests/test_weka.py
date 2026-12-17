import unittest

from alloykv.weka import Turn, load_rows, replay


def request(t, ids, tokens=None):
    return dict(type="s", model="test", t=t, api_time=1, hash_ids=ids,
                **{"in": tokens if tokens is not None else 4 * len(ids)})


def source(ident, *requests):
    return dict(row_idx=0, row=dict(id=ident, block_size=4, hash_id_scope="local", requests=requests))


class WekaTests(unittest.TestCase):
    def test_local_namespace_and_complete_blocks(self):
        a = source("first", request(0, [0, 1], 7), request(1, [0, 1]))
        b = source("second", request(0, [0, 1]))
        turns, meta = load_rows(dict(partial=False, rows=[a, b]))
        self.assertEqual([len(x.keys) for x in turns], [1, 2, 2])
        self.assertNotEqual(turns[0].keys[0], turns[1].keys[0])
        self.assertEqual(turns[0].keys[0], turns[2].keys[0])
        self.assertEqual(meta["partial_prompt_tokens"], 3)

    def test_same_local_hash_different_prefix(self):
        a = source("first", request(0, [0, 1]), request(1, [2, 1]))
        turns, _ = load_rows(dict(partial=False, rows=[a]))
        self.assertNotEqual(turns[0].keys[1], turns[1].keys[1])

    def test_subagents_fail_closed(self):
        s = source("first", request(0, [0]), {"type": "subagent"})
        with self.assertRaisesRegex(ValueError, "subagent graph"):
            load_rows(dict(partial=False, rows=[s]))
        rows, m = load_rows(dict(partial=False, rows=[s]), top_level_only=True)
        self.assertEqual((len(rows), m["skipped_subagent_markers"]), (1, 1))

    def test_overlap_has_no_future_hits(self):
        turns = [Turn("a", t, 2, 8, 4, (1, 2)) for t in (0, 1, 2)]
        d = replay(turns, capacity=5, policy="lru", seed=19)
        self.assertEqual((d["requested_full_blocks"], d["prefix_hit_blocks"]), (6, 2))

    def test_stranded_tail_cannot_be_counted_as_prefix(self):
        turns = [Turn("a", t, 1, 8, 4, (1, 2)) for t in (0, 2)]
        d = replay(turns, capacity=1, policy="fifo", seed=19)
        self.assertEqual((d["prefix_hit_blocks"], d["stranded_hit_blocks"], d["unbounded_prefix_hit_blocks"]), (0, 1, 2))

    def test_policy_order_reproducible(self):
        turns, _ = load_rows(dict(partial=False, rows=[source("x", request(0, [0, 1]), request(2, [0, 1]))]))
        for policy in ("fifo", "lru", "lfu", "random"):
            a = replay(turns, capacity=1, policy=policy, seed=2)
            self.assertEqual(a, replay(turns, capacity=1, policy=policy, seed=2))
