import importlib.util
import unittest

import numpy as np

from tuning.trajectories import fingerprint, grid


def tiny():
    # Anchors at 0, 4, 7 in one response and 0, 1 in another.
    # Only token IDs 1, 3, 5, 8, 9 have training embeddings.
    starts = [0, 4, 7, 2, 8]
    return {
        "train": np.arange(5),
        "total": np.array([20, 24, 27, 51, 57]),
        "end": np.array([20, 24, 27, 24, 30]),
        "prev": np.array([np.arange(1, 8) + x for x in starts]),
        "y": np.array([np.arange(2, 9) + x for x in starts]),
        "valid": np.ones((5, 7), bool),
    }


class GridCases(unittest.TestCase):
    def test_only_known_embeddings(self):
        plan = grid(**tiny())
        self.assertEqual(plan[:, 2].tolist(), [0, 3, 1, 2, 3, 1, 2, 4])
        self.assertEqual(plan[:, 3].tolist(), [0, 0, 0, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(plan[1, 4:], np.arange(4, 11))
        # No evaluation-only embedding can supply a new training anchor.
        data = tiny()
        data["train"] = np.arange(3)
        self.assertEqual(len(grid(**data)), 3)

    def test_inconsistent_history(self):
        data = tiny()
        data["y"][0, 5] = 777
        with self.assertRaisesRegex(ValueError, "different continuations"):
            grid(**data)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional CUDA trainer")
    def test_cuda_indices(self):
        import torch

        from tuning.cuda_fit import add_grid

        data = tiny()
        sig = fingerprint(grid(**data))
        data = {k: torch.from_numpy(v) for k, v in data.items()}
        data.update(
            x=data["prev"][:, :, None].clone(),
            ref=torch.ones(5, 7, 1),
            lookup=torch.ones(5, dtype=torch.bool),
            path=data["valid"].clone(),
            pool=torch.ones(5, 7, 16),
            idx=torch.zeros(5, 7),
        )
        with self.assertRaisesRegex(ValueError, "audited"):
            add_grid(data, "wrong")
        before = data["x"].clone()
        tr, _ = add_grid(data, sig)
        self.assertTrue(torch.equal(before, data["x"][:5]))
        self.assertEqual(data["x"][tr[1], 0, 0].item(), 3)
        self.assertEqual(data["end"][tr[1]].item(), 22)
        self.assertTrue(data["synthetic"][tr[1]])
        self.assertFalse(data["lookup"][tr[1]])
