import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import mock_open, patch

import numpy as np

from bench.prose import TOOL_CALL, Replay, count, examples, targets
from bench.prune import candidates, hit_mask
from tests.test_direct import fixture


class ProseTests(unittest.TestCase):
    def test_expanded_tree_keeps_ancestry_and_original_depth_limit(self):
        s = fixture()
        s.prob[:, :, :] = 0
        s.prob[:, :, -1] = 1
        states = [s, fixture()]
        shallow = candidates(states, True, 7)
        full = candidates(states, True, 31)
        for x, y in zip(shallow, full, strict=True):
            np.testing.assert_array_equal(x, y[:, :8])
        self.assertEqual(int(full[1].max()), 6)
        self.assertEqual(hit_mask(full, targets(states))[0].sum(), 8)
        altered = [replace(q, future=q.future[::-1]) for q in states]
        for x, y in zip(full, candidates(altered, True, 31), strict=True):
            np.testing.assert_array_equal(x, y)
        full[0][0, 1] = 1
        with self.assertRaises(ValueError):
            hit_mask(full, targets(states))

    def test_marginals_propagate_all_parents_without_labels(self):
        s = fixture()
        s.prob[1] = np.eye(16, dtype=np.float32)
        s.prob[2, :, :] = 0
        s.prob[2, :, 0] = 1
        replay = Replay([s], marginals=True)
        self.assertTrue(np.isfinite(replay.lift).all())
        np.testing.assert_array_equal(replay.lift[:, 0], 0)
        np.testing.assert_array_equal(replay.lift[:, 1, :, 0], 2)
        np.testing.assert_allclose(replay.specificity[:, 1], np.tanh(np.log(16)))
        np.testing.assert_array_equal(replay.specificity[:, 2], 0)
        changed = Replay([replace(s, future=s.future[::-1])], marginals=True)
        for r, q in zip(
            replay.grow(0.7, 0, marginal=(0.5, 0.3)),
            changed.grow(0.7, 0, marginal=(0.5, 0.3)),
            strict=True,
        ):
            np.testing.assert_array_equal(r, q)

    def test_parent_independent_tree_stays_the_same(self):
        s = fixture()
        replay = Replay([s], marginals=True)
        for r, q in zip(
            replay.grow(0.7, 0), replay.grow(0.7, 0, marginal=(0.5, 0.3)), strict=True
        ):
            np.testing.assert_array_equal(r, q)
        with self.assertRaises(ValueError):
            list(Replay([s]).grow(0.7, 0, marginal=(1, 0)))

    def test_close_root_expands_sibling_before_descendants(self):
        s = fixture()
        s.prob[:] = 0
        s.prob[0, :, :2] = [0.55, 0.45]
        s.prob[1:, :, 0] = 1
        replay = Replay([s])
        base = list(replay.grow(0.7, 0))
        trial = list(replay.grow(0.7, 0, fork=(1, 1, 0.6)))
        self.assertEqual(base[0][2].item(), trial[0][2].item())
        self.assertEqual(base[1][1].item(), 1)
        self.assertEqual(trial[1][1].item(), 0)
        self.assertEqual(trial[1][2].item(), 2)
        with self.assertRaises(ValueError):
            list(replay.grow(0.7, 0, fork=(1, 2, 0.6)))

    def test_rejects_test_before_loading_tokens(self):
        with (
            patch.object(Path, "read_text", return_value='{"split":"test"}'),
            patch.object(Path, "open", mock_open()) as f,
        ):
            self.assertEqual(list(examples([Path("empty")])), [])
            f.assert_not_called()

    def test_sample_split_uses_only_first_token(self):
        state = replace(fixture(), offset=1)
        with (
            patch.object(Path, "read_text", return_value='{"split":"dev","serial":11}'),
            patch.object(
                Path, "open", mock_open(read_data=TOOL_CALL.to_bytes(4, "little"))
            ),
            patch("bench.prose.steps", return_value=[state]),
        ):
            self.assertEqual(list(examples([Path("fake")])), [])
            self.assertEqual(
                list(examples([Path("fake")], tools=True)), [("dev", state)]
            )

    def test_tree_has_no_label_input(self):
        s = fixture()
        s.prob[:] = 0
        s.prob[:, :, -1] = 1
        bad = replace(s, future=s.future.copy())
        bad.future[2] = 0
        states = [s, bad, replace(s, future=s.future[:1])]
        tree = list(Replay(states).grow(0.85, -0.55))
        for _, _, tokens in tree:
            self.assertEqual(len(set(tokens)), 1)
        np.testing.assert_array_equal(count(tree, targets(states)), [8, 3, 2])

    def test_missed_parent_does_not_credit_child(self):
        tree = [
            (np.array([0]), np.array([0]), np.array([1])),
            (np.array([1]), np.array([1]), np.array([3])),
        ]
        np.testing.assert_array_equal(count(tree, np.array([[2, 3]])), [1])
