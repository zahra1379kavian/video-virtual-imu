import unittest
from types import SimpleNamespace

import numpy as np
import torch

import pefm as p


class Physics(unittest.TestCase):
    def test_interpolation_and_gradient(self):
        a = torch.randn(4, 3, 8, requires_grad=True)
        expected = torch.nn.functional.interpolate(a, scale_factor=2, mode="linear", align_corners=False)
        out = p.upsample(a)
        torch.testing.assert_close(out, expected)
        v = torch.randn_like(out)
        torch.testing.assert_close(torch.autograd.grad(out, a, v)[0],
                                   torch.autograd.grad(expected, a, v)[0])

    def test_parabolic_displacement(self):
        # Constant 0.02 m/s² translation on top of tilt gravity.
        t = torch.arange(128, dtype=torch.float64) / p.RATE
        h = torch.tensor([0.8, 1.1], dtype=t.dtype)[:, None, None]
        x = -p.G * 0.01 * t**2 / h
        r = p.residual(x, x + 0.02, h)
        self.assertEqual(r.shape[-1], len(t) - 2 * p.LAG)
        self.assertLess(r.abs().max(), 1e-12)

    def test_weak_identity_and_sign(self):
        t = torch.arange(256, dtype=torch.float64) / p.RATE
        d = (0.005 * torch.sin(torch.pi * t))[None, None]
        h = 0.95
        x = -p.G * d / h
        # Applying the discrete triangle to framewise acceleration must give
        # exactly the wide second difference, independent of the edges.
        y = x.clone()
        y[..., 1:-1] += d.diff(n=2) * p.RATE**2
        self.assertLess(p.residual(x, y, h).abs().max(), 1e-12)
        self.assertGreater(p.residual(x, -y, h).abs().max(), 0.1)
        self.assertLess(p.residual(x, x - torch.pi**2 * d, h).abs().max(), 0.0002)

    def test_fixed_lean_has_no_translation(self):
        x = np.ones((80, 2)) * 0.1
        np.testing.assert_allclose(p.simple(x, 1).sum(-1), x)

    def test_linear_residual_commutes_with_euler_average(self):
        rng = torch.Generator().manual_seed(51)
        x = torch.randn(3, 1, 80, generator=rng, dtype=torch.float64)
        velocities = torch.randn(7, *x.shape, generator=rng, dtype=x.dtype)
        h = torch.tensor([0.7, 0.8, 1.0])[:, None, None]
        local = torch.stack([p.residual(x, x + v, h) for v in velocities])
        endpoint = p.residual(x, x + velocities.mean(0), h)
        torch.testing.assert_close(endpoint, local.mean(0))

    def test_normalization_axes_and_integration(self):
        x = np.arange(80).reshape(40, 2) / 10
        model = (lambda z, t: torch.ones_like(z), torch.tensor(0.5), torch.tensor(2.0))
        for steps in (1, 50):
            out = p.predict(model, [x, -x], steps)
            np.testing.assert_allclose(out, 4 * np.stack([x, -x]) + 2, atol=6e-5)

    def test_fit_control(self):
        rng = np.random.default_rng(6)
        x = rng.normal(size=(100, 2))
        beta = [1.2, 0.6]
        y = p.simple(x, 0.9) @ beta
        fit = p.least_squares([SimpleNamespace(x=x, y=y, height=0.9)])
        np.testing.assert_allclose(fit, beta)


if __name__ == "__main__":
    unittest.main()
