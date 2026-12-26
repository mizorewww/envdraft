import unittest
from dataclasses import replace
from unittest.mock import Mock, mock_open, patch

import numpy as np

from bench.ceiling import estimate
from bench.direct import MISSING, Inputs, eligible, examples, expand, matches
from bench.lattice import EOS, Step


def fixture():
    candidates = np.arange(1, 113, dtype=np.uint32).reshape(7, 16)
    return Step(
        0,
        1,
        8,
        8,
        0,
        np.array([], np.uint32),
        np.array([400]),
        np.array([65535]),
        np.ones((1, 2)),
        np.ones(1),
        candidates,
        np.full((7, 16, 16), 1 / 16, np.float32),
        candidates[:, -1].copy(),
        np.zeros((7, 16), np.float32),
        history=np.array([400, 16, 400, 16], np.uint32),
    )


class SuccessorTests(unittest.TestCase):
    def test_full_support(self):
        s = fixture()
        x = Inputs.from_steps([s])
        tree = expand(
            x, lambda b, d, p: np.where(np.arange(16)[None, :] == 15, 10.0, -10.0)
        )
        tokens, parents, depth = tree
        np.testing.assert_array_equal(tokens[0, 1:], s.future)
        np.testing.assert_array_equal(parents[0, 1:], np.arange(7))
        np.testing.assert_array_equal(depth[0], np.arange(8))
        self.assertEqual(matches([s], tree).item(), 8)
        s.future[0] = 1
        self.assertEqual(matches([s], tree).item(), 1)

    def test_stop_mask_and_ties(self):
        s = fixture()
        s.candidates[:, 0:3] = [*sorted(EOS), MISSING]
        x = Inputs.from_steps([s])
        tokens, parents, depth = expand(x, lambda b, d, p: np.zeros((1, 16)))
        np.testing.assert_array_equal(tokens[0, 1:], np.arange(4, 11))
        self.assertTrue((parents[0, 1:] == 0).all())
        self.assertTrue((depth[0, 1:] == 1).all())
        s.candidates[:] = MISSING
        with self.assertRaisesRegex(ValueError, "no valid successor"):
            expand(Inputs.from_steps([s]), lambda b, d, p: np.zeros((1, 16)))

    def test_history_and_labels_are_separate(self):
        s = fixture()
        broken = replace(s, future=np.array([16, 99999, 48], np.uint32))
        for hist, n in [(False, 24), (True, 32)]:
            x = Inputs.from_steps([s, broken], hist)
            f = x.features(np.arange(2), np.zeros(2, int), np.zeros(2, int))
            self.assertEqual(f.shape, (2, 16, n))
            np.testing.assert_array_equal(f[0], f[1])
            if hist:
                self.assertEqual(f[0, -1, -1], 1)
                self.assertEqual(f[0, 0, -1], 0)
            feats, y = examples([broken], Inputs.from_steps([broken], hist))
            self.assertEqual(len(feats), 32)
            self.assertEqual(y.sum(), 1)

    def test_fixed_greedy_filter(self):
        s = fixture()
        self.assertTrue(eligible(s))
        for invalid in [
            replace(s, forced=1),
            replace(s, chain=np.array([1])),
            replace(s, budget=7),
            replace(s, prob=s.prob[:-1]),
        ]:
            self.assertFalse(eligible(invalid))


class CeilingTests(unittest.TestCase):
    timing = "mode,case,n,digest,cycles,prompt,cached,ms\nheavy,a,8,abc,1,12,0,23\n"

    def test_exclude_prefill_and_keep_gains(self):
        meta = dict(case="a", n=8, digest="abc", cycles=1, prompt=12, cached=0)
        step = fixture()
        step.future = step.candidates[:, 0]
        step.tokens = np.array([400, 1])
        step.parents = np.array([65535, 0])
        step.retained = 2
        with patch("bench.ceiling.records", return_value=[(meta, [step])]):
            (row,) = estimate(
                None, Mock(open=mock_open(read_data=self.timing)), "heavy"
            )
            self.assertEqual(row["retained"], 2)
            self.assertEqual(row["decoded"], 7)
            self.assertEqual(row["learned_gain"], 6)
            self.assertEqual(row["adjusted"], 13)
            meta["digest"] = "def"
            with self.assertRaisesRegex(ValueError, "differs in digest"):
                list(
                    estimate(None, Mock(open=mock_open(read_data=self.timing)), "heavy")
                )
