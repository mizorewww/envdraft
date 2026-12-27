import unittest

import numpy as np


class RefineTests(unittest.TestCase):
    def test_prefix_follows_conditional_predecessor(self):
        from tuning.refine import proposals

        ids = np.array([[[1, 2], [3, 4], [5, 6]]])
        q = np.array(
            [
                [
                    [[0.1, 0.9], [0.1, 0.9]],
                    [[0.8, 0.2], [0.3, 0.7]],
                    [[0.1, 0.9], [0.6, 0.4]],
                ]
            ]
        )
        guesses, reach = proposals(ids, q)
        np.testing.assert_array_equal(guesses, [[2, 4, 5]])
        np.testing.assert_allclose(reach, [[0.9, 0.63, 0.378]])

    def test_only_selected_masks_change(self):
        import mlx.core as mx

        from tuning.refine import condition

        with mx.stream(mx.cpu):
            x = mx.array([[[8], [9], [9], [9]]])
            kv = mx.zeros((1, 2))
            pos = mx.arange(4)[None, :]
            vectors = mx.arange(5)[:, None]
            inputs = x, kv, pos
            values, cache, positions = condition(inputs, vectors, mx.array([[2, 3]]))
            self.assertEqual(values.tolist(), [[[8], [2], [3], [9]]])
            self.assertIs(cache, kv)
            self.assertIs(positions, pos)
            self.assertEqual(x.tolist(), [[[8], [9], [9], [9]]])
            for invalid in ([[]], [[1, 2, 3]], [[1], [2]]):
                with self.assertRaises(ValueError):
                    condition(inputs, vectors, mx.array(invalid))
