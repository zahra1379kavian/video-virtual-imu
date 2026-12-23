import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from rays import Camera, acceleration, along_ray, corrections, fit_camera, intrinsics


class RayTests(unittest.TestCase):
    def setUp(self):
        self.cam = Camera(
            Rotation.from_euler("xyz", [0.3, -0.1, 0.4]).as_matrix(),
            np.array([-2.0, 1.0, -7.0]),
            intrinsics(),
        )

    def test_visible_coordinates_are_fixed(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(320, 15, 3)) * 0.12
        root = x.mean(1)
        change = corrections(x, root, self.cam, 128, 3)
        np.testing.assert_allclose(change["ray"] + change["transverse"], change["xyz"])
        np.testing.assert_allclose(
            self.cam.project(x + change["ray"]), self.cam.project(x), atol=1e-10
        )
        np.testing.assert_allclose(
            self.cam.project(root + change["root_ray"][:, 0]), self.cam.project(root)
        )
        moved = x + change["root_ray"]
        np.testing.assert_allclose(np.diff(moved, axis=1), np.diff(x, axis=1), atol=1e-14)
        np.testing.assert_allclose(
            np.sum((x - self.cam.center) * change["transverse"], axis=-1), 0, atol=1e-12
        )

    def test_known_depth_noise(self):
        t = np.arange(512) / 128
        ray = np.array([0.2, 0.15, 1])
        x = self.cam.center + (7 + 0.002 * np.sin(2 * np.pi * 5 * t))[:, None] * ray
        delta = corrections(x[:, None], x, self.cam, 128, 3)["ray"][:, 0]
        self.assertLess(np.std(acceleration(x + delta, 128)[64:-64]), 0.05)
        self.assertGreater(np.std(acceleration(x, 128)[64:-64]), 0.7)

    def test_camera_fit_and_missing_observations(self):
        x = np.random.default_rng(42).normal(size=(45, 12, 3)) * 0.3
        xy = self.cam.project(x)
        xy[::5, :4] = np.nan
        xy[::4, 9] += 900
        fit, residual = fit_camera(x, xy, self.cam.K)
        self.assertLess(residual, 1e-3)
        np.testing.assert_allclose(fit.center, self.cam.center, atol=1e-5)
        self.assertIsNone(fit_camera(x, np.full_like(xy, np.nan), self.cam.K)[0])

    def test_no_negative_depth(self):
        x = np.array([0, 0, 3.0])
        with self.assertRaises(ValueError):
            along_ray(x, -2 * x, np.zeros(3))


if __name__ == "__main__":
    unittest.main()
