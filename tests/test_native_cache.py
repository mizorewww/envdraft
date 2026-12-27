import unittest
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from tuning.joint import native_cache


class CacheTest(unittest.TestCase):
    def test_sparse_training_ids_and_interiors(self):
        tr = np.array([1, 4, 7], dtype="i")
        data = SimpleNamespace(batch=lambda i: (mx.array(i), None, None))
        net = SimpleNamespace(
            forward=lambda b: (b + 10)[:, None, None].astype(mx.bfloat16)
        )
        aug = SimpleNamespace(
            owner=mx.array([1, 4, 7, 1, 7]), shift=mx.array([0, 0, 0, 2, 1])
        )
        table = native_cache(net, data, aug, tr, 2)
        np.testing.assert_array_equal(
            np.asarray(table.astype(mx.float32))[:, 0, 0], tr + 10
        )
        aug.shift = mx.array([0, 1, 0, 0, 1])
        with self.assertRaises(ValueError):
            native_cache(net, data, aug, tr, 2)
