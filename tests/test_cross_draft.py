import unittest

import mlx.core as mx
import numpy as np

from tuning.cross_draft import init, margin, predict
from tuning.cross_memory import gather, offsets
from tuning.cross_replay import oracle, parents


class CrossDraftTest(unittest.TestCase):
    def test_retrieval_only_has_no_bypass_and_ignores_invalid_labels(self):
        p = init(23, compact=True)
        p["readout"] = mx.random.normal(p["readout"].shape)
        # A non-zero output head is insufficient without retrieved values.
        z = mx.ones((1, 3, 2048))
        kv = mx.ones((1, 16, 2, 2, 2, 128), dtype=mx.bfloat16)
        args = (p, z, z, mx.arange(3), mx.array([16]), kv, mx.zeros((1, 1, 1, 16)))
        self.assertTrue(mx.all(predict(*args, zero=True) == 0).item())
        self.assertFalse(mx.all(predict(*args) == 0).item())
        no_hit = mx.zeros((1, 3, 16), dtype=mx.bool_)
        scores = mx.random.normal((1, 3, 16))
        self.assertEqual(margin(scores, scores, no_hit).item(), 0)

    def test_end_is_exclusive_in_a_concatenated_bank(self):
        pos, end = offsets(2, 2, 4)
        bank = mx.arange(12)
        rows, mask = gather(bank, mx.array(end), mx.array(pos), 5)
        self.assertEqual(rows.tolist(), [[4, 4, 4, 4, 5], [4, 4, 4, 5, 6]])
        self.assertEqual(
            (mask[:, 0, 0] == 0).tolist(),
            [[False, False, False, True, True], [False, False, True, True, True]],
        )
        later, _ = gather(
            bank + mx.where(bank >= 6, 10000, 0), mx.array(end), mx.array(pos), 5
        )
        self.assertEqual(rows[0].tolist(), later[0].tolist())
        p, e = offsets(3000, 3, 200)
        self.assertEqual(e.tolist(), [2247, 2248, 2249])
        self.assertEqual(p.tolist(), [3000, 3001, 3002])

    def test_all_hypotheses_have_only_one_parent(self):
        table = np.arange(2 * 7 * 16).reshape(2, 7, 16)
        ids = np.array([300, 400])
        result = parents(table, ids)
        self.assertEqual(result.shape, (2, 33))
        np.testing.assert_array_equal(result[:, 0], ids)
        np.testing.assert_array_equal(result[:, 1:].reshape(2, 2, 16), table[:, :2])
        raw = np.full((2, 7, 16, 16), 1 / 16, dtype=np.float32)
        gold = table[:, :, 1].copy()
        gold[0, 0] = -1
        full = oracle(table, raw, gold, 3)
        np.testing.assert_array_equal(full[:, 3:], raw[:, 3:])
        np.testing.assert_array_equal(full[0, 0], raw[0, 0])
        self.assertTrue(np.all(full[1, :3, :, 1] == 1))

    def test_zero_start_and_slot_isolation(self):
        p = init(18)
        mx.random.seed(5)
        kv = mx.random.normal((2, 32, 2, 2, 2, 128)).astype(mx.bfloat16)
        mask = mx.zeros((2, 1, 1, 32))
        z, prev = [mx.random.normal((2, 3, 2048)) for _ in range(2)]

        def call(tokens):
            return np.asarray(
                predict(p, z, tokens, mx.arange(3), mx.array([41, 60]), kv, mask)
            )

        self.assertTrue(np.all(call(prev) == 0))
        p["readout"] = mx.random.normal(p["readout"].shape) * 0.04
        base = call(prev)
        modified = call(mx.concatenate([prev[:, :2], -prev[:, 2:]], axis=1))
        np.testing.assert_array_equal(modified[:, :2], base[:, :2])
        self.assertFalse(np.allclose(modified[:, 2:], base[:, 2:]))
