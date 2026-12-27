import unittest
from dataclasses import replace

import numpy as np
import torch

from bench.prune import candidates
from tests.test_direct import fixture
from tuning.prune import Ancestors, admission, ancestry, path_mass


class PruningTests(unittest.TestCase):
    def test_tree_features_unchanged_by_labels(self):
        s = fixture()
        s.prob[:] = np.random.default_rng(9).dirichlet(np.ones(16), (7, 16))
        features = np.zeros((2, 31, 6), np.float32)
        parent, depth, ids = candidates(
            [s, replace(s, future=s.future[::-1])], False, 31, trace=features
        )
        np.testing.assert_array_equal(features[0], features[1])
        lag, paths = ancestry(parent, depth)
        np.testing.assert_array_equal(paths.sum(-1), depth[:, 1:] + 1)
        np.testing.assert_array_equal(lag[:, :, 0], parent[:, 1:])
        probs = torch.tensor(features[..., 0]).clamp(1e-7, 1 - 1e-7)
        scores = path_mass(torch.logit(probs), torch.from_numpy(paths))
        np.testing.assert_allclose(scores.exp().numpy(), features[..., 4], atol=3e-7)
        self.assertTrue((ids[:, 1:] > 0).all())

    def test_hit_free_gradients(self):
        scores = torch.randn(3, 15, requires_grad=True)
        hit = torch.zeros_like(scores, dtype=torch.bool)
        hit[0, :3] = True
        hit[1, :2] = True
        admission(scores, hit).backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertTrue((scores.grad[hit] < 0).all())
        self.assertTrue((scores.grad[2] == 0).all())

    def test_sibling_token_does_not_change_another_branch(self):
        s = fixture()
        parent, depth, ids = candidates([s], True, 15)
        lag, paths = ancestry(parent, depth)
        net = Ancestors()
        torch.nn.init.ones_(net.linear[-1].weight)
        codes = [torch.randn(512, 256) for _ in range(2)]
        args = (
            torch.from_numpy(lag),
            torch.from_numpy(paths),
            torch.zeros(1, 15),
            torch.ones(1, 15, 8),
        )
        scores, _ = net(codes, torch.from_numpy(ids), *args)
        ids[:, -1] = 501
        changed, _ = net(codes, torch.from_numpy(ids), *args)
        torch.testing.assert_close(scores[:, :-1], changed[:, :-1])
        top = scores.argsort(dim=-1, descending=True)[0, :7].tolist()
        for node in top:
            self.assertTrue(set(np.flatnonzero(paths[0, node])).issubset(top))
