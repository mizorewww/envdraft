import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CUDA trainer")
class GreedyPrefixTests(unittest.TestCase):
    def test_ties_and_absent_suffix(self):
        import torch

        from tuning.cuda_fit import greedy_prefix

        x = torch.zeros(2, 3, 16, requires_grad=True)
        idx = torch.tensor([[1, 4, 0], [10, 9, 7]])
        path = torch.tensor([[True, True, True], [True, False, False]])
        reward = greedy_prefix(x, idx, path)
        torch.testing.assert_close(reward, torch.tensor([0.875, 0.5]))
        reward.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad[1, 1:] == 0).all())
        self.assertGreater(x.grad[0, 0, 1], x.grad[0, 1, 4])

    def test_first_miss_discounts_all_later_wins(self):
        import torch

        from tuning.cuda_fit import greedy_prefix

        x = torch.tensor([[[20.0, 0], [0, 20], [20, 0]], [[0, 20], [20, 0], [20, 0]]])
        idx = torch.zeros(2, 3, dtype=torch.long)
        path = torch.ones_like(idx, dtype=torch.bool)
        torch.testing.assert_close(
            greedy_prefix(x, idx, path), torch.tensor([1.0, 0.0])
        )

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "optional Apple trainer")
    def test_mlx_torch_agree(self):
        import mlx.core as mx
        import numpy as np
        import torch

        from tuning.cuda_fit import greedy_prefix
        from tuning.fit import greedy_prefix as apple

        rng = np.random.default_rng(918)
        x = rng.normal(size=(4, 7, 16)).astype("float32")
        idx = rng.integers(0, 16, (4, 7))
        path = np.arange(7) < np.array([0, 3, 6, 7])[:, None]
        z = torch.tensor(x, requires_grad=True)
        truth = greedy_prefix(z, torch.tensor(idx), torch.tensor(path))
        truth.sum().backward()

        def f(values):
            return apple(values, mx.array(idx), mx.array(path))

        np.testing.assert_allclose(f(mx.array(x)), truth.detach().numpy(), atol=1e-6)
        grad = mx.grad(lambda z: f(z).sum())(mx.array(x))
        np.testing.assert_allclose(grad, z.grad.numpy(), atol=1e-6)
