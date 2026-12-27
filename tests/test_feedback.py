import unittest


class FeedbackTests(unittest.TestCase):
    def test_initial_block_is_identity_and_updates_are_causal(self):
        import mlx.core as mx

        from tuning.feedback import initialize, inject

        with mx.stream(mx.cpu):
            p = initialize(12, 4, 1)
            x = mx.arange(2 * 8 * 12).reshape(2, 8, 12).astype(mx.bfloat16)
            self.assertTrue(mx.array_equal(inject(x, p), x).item())
            p["write"] = mx.ones((12, 4))
            y = inject(x, p)
            self.assertFalse(mx.array_equal(y, x).item())
            cut = inject(x[:, :4], p)
            self.assertTrue(mx.array_equal(y[:, :4], cut).item())
            self.assertTrue(mx.array_equal(y[1:], inject(x[1:], p)).item())
            with self.assertRaises(ValueError):
                inject(x[:, :, :9], p)

    def test_layer_range_must_be_valid(self):
        from tuning.stack import Stack

        for start, stop in [(-1, 1), (0, 6), (1, 1), (4, 3)]:
            with self.assertRaises(ValueError):
                Stack.forward(None, (), start=start, stop=stop)
