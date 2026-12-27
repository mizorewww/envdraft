import unittest

import torch

from tuning.depth import Depth, objective


class DepthTests(unittest.TestCase):
    def test_identity_and_gradient(self):
        torch.manual_seed(21)
        model = Depth(hidden=16, rank=4)
        inputs = torch.randn(2, 15, 16)
        early = [torch.randn_like(inputs) for _ in range(4)]
        z = model(inputs, early)
        self.assertTrue(torch.equal(z, inputs))
        head = torch.randn(32, 16)
        gold = torch.randint(32, (2, 15))
        objective(z, inputs, gold, head).backward()
        for name in ("right", "alpha", "shift", "scale"):
            self.assertGreater(getattr(model, name).grad.norm().item(), 0)
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        full = model(inputs, early)
        short = model(inputs[:, :7], [x[:, :7] for x in early])
        torch.testing.assert_close(full[:, :7], short)
        with self.assertRaises(ValueError):
            model(inputs, early[:-1])

    def test_unavailable_suffix_never_contributes(self):
        torch.manual_seed(2)
        z = torch.randn(2, 15, 16, requires_grad=True)
        head = torch.randn(32, 16)
        gold = torch.randint(32, (2, 15))
        gold[:, 8:] = -1
        ref = torch.randn_like(z)
        loss = objective(z, ref, gold, head)
        ref_loss = objective(z[:, :8], ref[:, :8], gold[:, :8], head)
        torch.testing.assert_close(loss, ref_loss)
        loss.backward()
        self.assertEqual(z.grad[:, 8:].count_nonzero().item(), 0)
        self.assertGreater(z.grad[:, :8].norm().item(), 0)
