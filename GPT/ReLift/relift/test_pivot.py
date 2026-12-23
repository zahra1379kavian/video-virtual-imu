"""No recordings required. Independent formulae for the weak residual."""

import unittest

import numpy as np
import pandas as pd
from GPT.ReLift.relift.endpoint import reorient
from GPT.ReLift.relift.pivot import ACC, GYRO, G, T, energy, fit, floor, kernels, level, loss, terms
from scipy.spatial.transform import Rotation


class PivotCheck(unittest.TestCase):
    def setUp(self):
        fs = 128
        self.t = np.arange(fs * T)[:, None] / fs
        self.k, self.bank = kernels(fs)

    def test_window(self):
        # Confirm the trigonometric expansion in kernels(), including the sign.
        w = 2 * np.pi * self.k / T
        window = np.sin(np.pi * self.t / T) ** 4
        z = window * np.exp(-1j * self.t * w) / (len(self.t) * w)
        np.testing.assert_allclose(self.bank[0], z.T, atol=1e-14)
        for kernel in self.bank:
            np.testing.assert_allclose(kernel.sum(1), 0, atol=2e-12)

    def test_identity(self):
        # Both axes, arbitrary phases. Nonperiodic signals exercise boundary terms.
        h = 0.94
        w = 2 * np.pi * np.array([0.337, 1.173])
        theta = 0.003 * np.sin(w * self.t + 0.21)
        r = 0.003 * w * np.cos(w * self.t + 0.21)
        a = -(h * w**2 + G) * theta
        u, v0, v1 = terms(self.bank, a, r)
        np.testing.assert_allclose(u, v0 + h * v1, atol=1e-11)
        self.assertLess(floor(u, v0 + h * v1), 1e-14)
        self.assertAlmostEqual(floor(u, -v0 - h * v1), 1.0, places=9)
        f = 2 * np.pi * np.array([1.23, 0.416])
        extra = 0.002 * np.cos(f * self.t - 0.18)
        y = terms(self.bank, a - f**2 * extra, r)[0] - v0 - h * v1
        # Third-derivative quadrature has an O(dt²) boundary error.
        error = np.max(abs(y - self.bank[3] @ extra))
        self.assertLess(error, 1e-10)
        _, coarse = kernels(64)
        coarse_error = np.max(
            abs(coarse[1] @ (-(f**2) * extra[::2]) - coarse[3] @ extra[::2])
        )
        self.assertLess(error, 0.3 * coarse_error)

    def test_projection(self):
        rng = np.random.default_rng(17)
        u, v, z = rng.normal(size=(3, 20, 2, 2)) @ [1.0, 1j]
        num = energy(u - z) + energy(v - z)
        exp = floor(u, v) * (energy(u) + energy(v)) + 2 * energy(z - (u + v) / 2)
        self.assertAlmostEqual(num, exp)

    def test_mounted_axes(self):
        rot = Rotation.from_rotvec([0.12, -0.04, 0])
        a = np.array([[0.07, -0.01, G], [-0.07, 0.01, G]])
        gyro = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        h, r = level(rot.apply(a), rot.apply(gyro))
        np.testing.assert_allclose(h, a[:, :2], atol=1e-12)
        np.testing.assert_allclose(r, np.array([[2.0, -1.0], [5.0, -4.0]]))

        def values(rotation):
            q = np.tile(rotation.as_quat()[[3, 0, 1, 2]], (len(a), 1))
            return {ACC: rotation.inv().apply(a), GYRO: gyro, "Orientation": q}

        reference = values(Rotation.identity())
        alt = values(rot)
        np.testing.assert_allclose(reorient(reference, alt)[ACC], alt[ACC], atol=1e-12)

    def test_fit_and_split(self):
        df = pd.DataFrame(
            {
                "cohort": ["development"] * 2,
                "subject": [1, 2],
                "condition": ["open"] * 2,
                "dd": [4.0, 4.0],
                "dy": [2.0, 2.0],
                "yy": [1.0, 1.0],
            }
        )
        weights = fit(df, "d")
        np.testing.assert_allclose(weights, [0.5])
        np.testing.assert_allclose(loss(df, "d", weights), 0.0)
        with self.assertRaises(ValueError):
            fit(df.assign(cohort="evaluation"), "d")


if __name__ == "__main__":
    unittest.main()
