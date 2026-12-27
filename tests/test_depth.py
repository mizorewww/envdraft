import unittest

import mlx.core as mx
import numpy as np
import torch

from tuning.depth import Depth, objective
from tuning.depth_mlx import objective as mlx_objective
from tuning.depth_replay import correct


class DepthTests(unittest.TestCase):
    def test_mlx_reference_and_rival_gradient(self):
        torch.manual_seed(30)
        net = Depth(hidden=16, rank=4)
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p) * 0.2)
        ref = torch.randn(2, 15, 16)
        earlier = [torch.randn_like(ref) for _ in range(4)]
        z = net(ref, earlier)
        with mx.stream(mx.cpu):
            params = {
                k: mx.array(v.detach().numpy()) for k, v in net.named_parameters()
            }
            out = correct(
                mx.array(ref.numpy()), [mx.array(t.numpy()) for t in earlier], params
            )
            np.testing.assert_allclose(np.asarray(out), z.detach().numpy(), atol=2e-6)
            # Distinct ascending scores; gold can be first, 16th or 17th.
            y = torch.tensor([[31, 16, 15, 13, 2, -1, -1]])
            head = torch.eye(32)
            x = torch.arange(32).float().view(1, 1, 32).repeat(1, 7, 1).requires_grad_()
            baseline = torch.ones_like(x)
            total = objective(x, baseline, y, head)
            total.backward()
            loss, g = mx.value_and_grad(mlx_objective)(
                *(mx.array(t.detach().numpy()) for t in (x, baseline, y.int(), head))
            )
            self.assertAlmostEqual(total.item(), loss.item(), places=5)
            np.testing.assert_allclose(np.asarray(g), x.grad.numpy(), atol=1e-6)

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
