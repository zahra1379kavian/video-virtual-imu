"""Data-free regression tests for motion, calibration and the actual sway extractor."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "movement_features/main_code")]
from analytic_pendulum import ACC, GYRO, UP, G, joint_gains, reconstruct, trajectory
from physics_checks import FS, H, identity, mixture


class Kinematics(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(20 * FS + 1) / FS
        self.dt = np.diff(self.t)
        self.base = identity(len(self.t))

    def test_planar_force_and_rate(self):
        for axis in (0, 1):
            for hz in (0.25, 0.5, 1.0, 1.5):
                with self.subTest(axis=axis, hz=hz):
                    w = 2 * np.pi * hz
                    x = 0.02 * np.sin(w * self.t)
                    dx = 0.02 * w * np.cos(w * self.t)
                    z = np.sqrt(H**2 - x**2)
                    theta_dot = dx / z
                    theta_ddot = -(w**2) * x / z + x * dx**2 / z**3
                    xy = np.zeros((len(x), 2))
                    xy[:, axis] = x
                    result = reconstruct(self.base, xy, H, self.dt)
                    np.testing.assert_allclose(
                        result[ACC][:, axis], H * theta_ddot - G * x / H, atol=1e-10
                    )
                    np.testing.assert_allclose(
                        result[ACC][:, 2], G * z / H - H * theta_dot**2, atol=1e-10
                    )
                    np.testing.assert_allclose(
                        result[GYRO][:, 1 - axis], (-1) ** axis * theta_dot, atol=1e-10
                    )

    def test_static_mount(self):
        mount = Rotation.from_euler("ZYX", [1.2, -0.3, 0.12])
        self.base["Orientation"][:] = mount.as_quat()[[3, 0, 1, 2]]
        result = reconstruct(self.base, np.zeros((len(self.t), 2)), H, self.dt)
        np.testing.assert_allclose(result[GYRO], 0.0, atol=1e-12)
        np.testing.assert_allclose(
            result[ACC], np.tile(mount.inv().apply(UP), (len(self.t), 1)), atol=1e-12
        )

    def test_rotation_and_gyro_agree_in_two_axes(self):
        mount = Rotation.from_euler("ZYX", [0.9, -0.12, 0.05])
        self.base["Orientation"][:] = mount.as_quat()[[3, 0, 1, 2]]
        xy = 0.03 * np.c_[np.sin(np.pi * self.t), np.sin(2 * np.pi * self.t)]
        result = reconstruct(self.base, xy, H, self.dt)
        gravity = reconstruct(self.base, xy, H, self.dt, translation=False)
        rot = Rotation.from_quat(result["Orientation"][:, [1, 2, 3, 0]])
        rate = (rot[:-2].inv() * rot[2:]).as_rotvec() * (FS / 2)
        np.testing.assert_allclose(result[GYRO][1:-1], rate, atol=8e-5)
        np.testing.assert_array_equal(result[GYRO], gravity[GYRO])
        np.testing.assert_allclose(gravity[ACC], rot.inv().apply(UP), atol=1e-11)

    def test_gains_stopband_and_derivatives(self):
        w = 2 * np.pi * np.array([0.3, 1.25])
        tones = np.sin(self.t[:, None] * w)
        xy = tones + np.sin(2 * np.pi * 4 * self.t)[:, None]
        gains = [[1.2, 1, 1, 1], [1, 1, 0.7, 1]]
        p, v, a = trajectory(xy, self.dt, gains)
        scale = np.array([1.2, 0.7])
        np.testing.assert_allclose(p, tones * scale, atol=1e-10)
        np.testing.assert_allclose(v, np.cos(self.t[:, None] * w) * scale * w, atol=1e-10)
        np.testing.assert_allclose(a, -tones * scale * w**2, atol=1e-10)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            trajectory(np.zeros((4, 2)), [0.1, 0, 0.1])
        with self.assertRaises(ValueError):
            reconstruct(self.base, np.ones((len(self.t), 2)), H, self.dt)

    def test_mixed_frequency_regression(self):
        scores = mixture().set_index("method")
        np.testing.assert_allclose(scores.loc["reference"], [0.07218, 0.722686], atol=1e-6)
        np.testing.assert_allclose(scores.loc["review_tilt"], [0.07216, 0.322812], atol=2e-6)
        np.testing.assert_allclose(scores.loc["analytic_unit"], scores.loc["reference"], atol=3e-6)


class Calibration(unittest.TestCase):
    def test_training_boundary_and_direction(self):
        frame = pd.DataFrame(
            [
                {
                    "sensor": "test",
                    "cohort": "development",
                    "subject": sid,
                    "clip_id": sid,
                    "signal": signal,
                    "axis": 0,
                    "band": 1,
                    "ratio": 2.0,
                    "r": 1.0,
                }
                for sid in range(5)
                for signal in (ACC, GYRO)
            ]
        )
        self.assertAlmostEqual(joint_gains(frame).joint.iat[0], 2.0)
        self.assertAlmostEqual(joint_gains(frame.assign(r=-0.6)).joint.iat[0], 1.0)
        frame.loc[0, "cohort"] = "evaluation"
        with self.assertRaises(ValueError):
            joint_gains(frame)


if __name__ == "__main__":
    unittest.main()
