import unittest

import numpy as np


class AdmissionTests(unittest.TestCase):
    def test_correct_prefix_competes_with_all_rival_branches(self):
        import mlx.core as mx

        from tuning.admission import contest
        from tuning.prefix import keep

        rng = np.random.default_rng(134)
        with mx.stream(mx.cpu):
            logits = mx.array(rng.normal(size=(80, 7, 16, 16)).astype("f") * 3.0)
            ids = np.arange(112, dtype=np.int32).reshape(1, 7, 16) + 1
            ids = np.broadcast_to(ids, (80, 7, 16)).copy()
            ids[::4, 1, 2] = 248044
            q = np.asarray(mx.softmax(logits, axis=-1))
            gold = np.empty((80, 7), dtype=np.int32)
            b = np.arange(len(q))
            prev = np.zeros(len(b), dtype=int)
            for depth in range(7):
                order = np.argsort(-q[b, depth, prev])
                prev = order[b, rng.binomial(1, 0.2, size=len(b))]
                gold[:, depth] = ids[b, depth, prev]
            gold[::5, 3:] = -1
            mass, threshold, path = contest(logits, mx.array(ids), mx.array(gold))
            admitted = (np.asarray(mass) > np.asarray(threshold)) * np.asarray(path)
            np.testing.assert_array_equal(1 + admitted.sum(1), keep(ids, q, gold))
            self.assertTrue(np.all(np.asarray(path)[::5, 3:] == 0))

    def test_cannot_rejoin_a_missed_path_and_rewards_are_finite(self):
        import mlx.core as mx

        from tuning.admission import admission, contest

        with mx.stream(mx.cpu):
            ids = mx.arange(112).reshape(1, 7, 16)
            gold = mx.array([[4, 80, 33, 50, 70, 85, 99]])
            logits = mx.zeros((1, 7, 16, 16))
            out = contest(logits, ids, gold)
            self.assertEqual(out[-1].tolist(), [[1, 0, 0, 0, 0, 0, 0]])
            with self.assertRaises(ValueError):
                contest(logits, ids, gold, 8)
            g = mx.grad(lambda x: admission(x, ids, gold).sum())(logits)
            self.assertTrue(mx.all(mx.isfinite(g)).item())
