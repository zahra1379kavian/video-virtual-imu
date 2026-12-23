import unittest

import numpy as np
from timing import FPS, at, common, estimate, quadratic_time, resample

# Rectified stereo. Every corresponding pair has the same image height.
F = np.array([[0.0, 0, 0], [0, 0, -1], [0, 1, 0]])


def tracks(t):
    u = t[:, None] + np.arange(5) * 1.7
    y = 100 + 52 * np.sin(0.16 * u) + 15 * np.cos(0.27 * u)
    return np.stack((250 + 20 * np.cos(0.13 * u), y), axis=-1)


class TimingTest(unittest.TestCase):
    def test_sign_and_subframe_accuracy(self):
        t = np.arange(240)
        for error in [-2.5, -0.5, 0, 0.5, 2.5]:
            a = tracks(t)
            b = tracks(t - error) - [32, 0]
            b[100:110, :3] = np.nan
            for name, d in estimate(F, a, b).items():
                self.assertAlmostEqual(d, -error, delta=0.12, msg=name)

    def test_unobservable(self):
        x = tracks(np.arange(240))
        x[:, :, 1] = 100
        self.assertTrue(np.isnan(estimate(F, x, x)["epi_init"]))
        self.assertTrue(np.isnan(estimate(F, x, x)["sampson"]))
        self.assertTrue(all(np.isnan(v) for v in estimate(F, x * 0, x * 0).values()))

    def test_root_and_fallback(self):
        d = quadratic_time(
            np.array([1.0, 0, 1]), np.array([-3.0, 2, 1]), np.array([2.0, 1, 2])
        )
        np.testing.assert_allclose(d, [1, -0.5, -2])

    def test_no_gap_bridging_or_wrapping(self):
        t = np.array([0, 1, 2, 6, 7]) / FPS
        x = np.ones((5, 1, 2))
        x[1] = np.nan
        y = resample(t, x, np.array([-1, 0, 0.5, 2, 4, 6, 8]) / FPS)
        np.testing.assert_array_equal(np.isfinite(y[:, 0, 0]), [0, 1, 0, 1, 0, 1, 0])
        a = tracks(np.arange(32))
        b = a.copy()
        b[10, 0] = np.nan
        mask = common(a, b)
        self.assertFalse(mask[:4].any() or mask[-4:].any() or mask[6:15, 0].any())
        t, j = np.where(mask)
        for shift in [-4, -3.2, 0.5, 4]:
            self.assertTrue(np.isfinite(at(b, t, j, shift)).all())


if __name__ == "__main__":
    unittest.main()
