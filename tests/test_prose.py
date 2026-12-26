import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import mock_open, patch

import numpy as np

from bench.prose import Replay, count, examples, targets
from tests.test_direct import fixture


class ProseTests(unittest.TestCase):
    def test_rejects_test_before_loading_tokens(self):
        with (
            patch.object(Path, "read_text", return_value='{"split":"test"}'),
            patch.object(Path, "open", mock_open()) as f,
        ):
            self.assertEqual(list(examples([Path("empty")])), [])
            f.assert_not_called()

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
