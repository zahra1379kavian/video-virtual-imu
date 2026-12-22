"""Trajectory checks that need no study files or tracker checkpoints."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from trace_spline import add_translation, paper_position, trajectory


class TestSwayTrajectory(unittest.TestCase):
    def test_paper_basis_reproduces_piecewise_cubics(self):
        u = np.linspace(0, 1, 121)
        xy = np.column_stack((u**3, abs(u - 1 / 3) + np.maximum(u - 2 / 3, 0)))
        np.testing.assert_allclose(paper_position(9 + 12 * u, xy), xy, atol=1e-12)

    def test_constant_velocity_has_no_acceleration(self):
        t = np.arange(640) / 128
        xy = np.column_stack((np.full_like(t, 0.01), t * 0.002))
        position, acc = trajectory(t, xy, 2)
        np.testing.assert_allclose(position, xy, atol=1e-11)
        np.testing.assert_allclose(acc, 0, atol=1e-9)

    def test_drive_amplitude_and_phase_use_seconds(self):
        for fs in (30, 128):
            t = 42 + np.arange(fs * 14) / fs
            hz = np.array([0.5, 1.0])
            xy = 0.005 * np.sin(2 * np.pi * t[:, None] * hz)
            expected = xy / (1 + (hz / 2) ** 4)
            mid = slice(3 * fs, -3 * fs)
            position, acc = trajectory(t, xy, 2)
            np.testing.assert_allclose(position[mid], expected[mid], atol=1e-6)
            np.testing.assert_allclose(
                acc[mid], -((2 * np.pi * hz) ** 2) * expected[mid], atol=7e-4
            )

    def test_translation_is_projected_once_in_sensor_axes(self):
        # A subject facing world +Y leans to the left around their forward axis.
        heading = Rotation.from_euler("z", 90, degrees=True)
        lean = Rotation.from_euler("x", [-0.03, 0.02])
        sensor = heading * lean
        gravity = sensor.inv().apply([0, 0, 9.80665])
        tilt = {
            "Orientation": sensor.as_quat(scalar_first=True),
            "Accelerometer": gravity,
        }
        ref = np.tile(heading.as_quat(scalar_first=True), (2, 1))
        xy = np.array([[0.02, 0.1], [-0.07, 0.03]])
        predicted = add_translation(tilt, ref, xy)
        world = sensor.apply(predicted["Accelerometer"])
        np.testing.assert_allclose(
            world, [[-0.1, 0.02, 9.80665], [-0.03, -0.07, 9.80665]]
        )
        np.testing.assert_array_equal(predicted["Orientation"], tilt["Orientation"])

    def test_reject_gaps_and_invalid_samples(self):
        t = np.arange(50) / 10
        xy = np.zeros((len(t), 2))
        with self.assertRaises(ValueError):
            trajectory(np.delete(t, 9), np.delete(xy, 9, axis=0), 2)
        with self.assertRaises(ValueError):
            trajectory(t, xy, 5)
        xy[10] = np.nan
        with self.assertRaises(ValueError):
            trajectory(t, xy, 2)


if __name__ == "__main__":
    unittest.main()
