import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
class AdaptivePoolTests(unittest.TestCase):
    def test_current_ranking_and_first_miss(self):
        import torch

        from tuning.cuda_fit import refresh

        y = torch.tensor([[2, 1, 3, 0], [0, 0, 3, 1]])
        valid = torch.tensor([[True] * 4, [True, True, False, False]])
        # Every column has a distinct ranking. The answer never enters the
        # shortlist unless the model ranked it in the first two positions.
        score = torch.tensor(
            [[[2, 1, 4, 3], [4, 1, 2, 3], [3, 1, 2, 4], [4, 3, 1, 2]]]
        ).expand(2, -1, -1)
        pool, idx, path, miss = refresh(score, y, valid, 2)
        self.assertEqual(pool[0, 1].tolist(), [0, 3])
        self.assertEqual(idx[0, 0].item(), 0)
        self.assertEqual(path.tolist(), [[True, False, False, False], [False] * 4])
        self.assertEqual(
            miss.tolist(), [[False, True, False, False], [True, False, False, False]]
        )

    def test_padding_is_not_a_hard_example(self):
        import torch

        from tuning.cuda_fit import refresh

        valid = torch.tensor([[True, False]])
        _, idx, path, miss = refresh(
            torch.tensor([[[3, 1, 2], [3, 1, 2]]]), torch.tensor([[2, 1]]), valid, 2
        )
        self.assertEqual(idx[0, 0].item(), 1)
        self.assertTrue(torch.equal(path, valid))
        self.assertFalse(miss.any())
