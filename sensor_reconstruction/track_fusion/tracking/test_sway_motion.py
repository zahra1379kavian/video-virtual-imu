"""Analytic checks on the standing reconstruction without participant data."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion import GRAVITY, standing_values, sway_motion


class PendulumTest(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(20 * 128 + 1) / 128
        self.dt = np.diff(self.t)
        self.height = 0.986
        self.stationary = np.zeros((len(self.t), 2))

    def trial(self, xy, gain=1.0, mount=None, foot=False):
        if mount is None:
            mount = Rotation.identity()
        base = {
            "Orientation": np.tile(mount.as_quat()[[3, 0, 1, 2]], (len(self.t), 1)),
            "Accelerometer": np.zeros((len(self.t), 3)),
        }
        return standing_values(base, xy, self.height, self.dt, gain, foot=foot)

    def test_static_and_feet_keep_mount(self):
        mount = Rotation.from_euler("ZYX", [1.5, 0.21, -0.12])
        for foot in (False, True):
            out = self.trial(None if foot else self.stationary, mount=mount, foot=foot)
            expected = np.tile(mount.inv().apply(GRAVITY), (len(self.t), 1))
            np.testing.assert_allclose(out["Accelerometer"], expected, atol=1e-9)
            np.testing.assert_allclose(out["Gyroscope"], 0, atol=1e-10)

    def test_forward_and_left_lean_at_four_frequencies(self):
        # Planar rigid lever: tangential force is h*theta'' - g*sin(theta).
        # Radial force includes the centripetal term -h*(theta')**2.
        for axis in (0, 1):
            for f in (0.25, 0.5, 1.0, 1.5):
                with self.subTest(axis=axis, frequency=f):
                    w = 2 * np.pi * f
                    angle = 0.01 * np.sin(w * self.t)
                    rate = 0.01 * w * np.cos(w * self.t)
                    xy = self.stationary.copy()
                    xy[:, axis] = self.height * angle
                    out = self.trial(xy, mount=Rotation.from_euler("z", 1.3))
                    accel, gyro = out["Accelerometer"], out["Gyroscope"]
                    tangent = -self.height * w**2 * angle - GRAVITY[2] * np.sin(angle)
                    radial = GRAVITY[2] * np.cos(angle) - self.height * rate**2
                    sl = slice(2, -2)
                    np.testing.assert_allclose(accel[sl, axis], tangent[sl], atol=1e-8, rtol=0.002)
                    np.testing.assert_allclose(accel[sl, 2], radial[sl], atol=7e-5, rtol=0)
                    np.testing.assert_allclose(accel[sl, 1-axis], 0, atol=1e-9)
                    np.testing.assert_allclose(gyro[sl, 1-axis], (-1)**axis * rate[sl],
                                               atol=1e-9, rtol=0.001)

    def test_separate_gains_and_stopband(self):
        # Endpoints at zero so every tone falls exactly on a sine-transform bin.
        low = np.sin(2 * np.pi * 0.3 * self.t)
        high = np.sin(2 * np.pi * 1.25 * self.t)
        noise = np.sin(2 * np.pi * 4 * self.t)
        xy = np.column_stack([low + noise, high - noise])
        filtered = sway_motion(xy, self.dt, [1.1, 1.3, 1.6, 1.8])
        np.testing.assert_allclose(filtered, np.column_stack([1.1*low, 1.6*high]), atol=1e-11)


if __name__ == "__main__":
    unittest.main()
