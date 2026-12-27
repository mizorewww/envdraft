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
