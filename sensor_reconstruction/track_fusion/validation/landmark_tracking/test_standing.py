"""Regression checks for units, anatomical axes, camera clocks and acceleration sign."""

import unittest

import numpy as np

from standing import BODY_HEIGHT_M, GRAVITY, average_views, pendulum, view_motion


class StandingTests(unittest.TestCase):
    def test_opposing_views_of_known_pendulum(self):
        height, period = .9, 1.5
        axes = np.array([[240., 490.], [175., -30.]])
        views = []
        for sign, start in [(-1, .024), (1, .011)]:
            t = start + np.arange(3600) / 30
            camera = axes.copy()
            camera[0, 0] *= sign
            xy = np.zeros((len(t), 23, 2))
            xy[:, 5] = .23 * BODY_HEIGHT_M * camera[:, 1]
            xy[:, [17, 18, 20, 21]] = .15 * BODY_HEIGHT_M * camera[:, 0]
            phase = 2 * np.pi * t / period
            position = np.column_stack([.004 * np.sin(phase), .002 * np.cos(phase)])
            image = position @ camera.T
            tracks = dict(times=t, xy=xy, usable=np.ones(xy.shape[:2], bool), displacement_px=np.stack([image, image], axis=1))
            grid, motion, recovered_axes = view_motion(tracks, {}, 'pelvis', 3.5, height)
            np.testing.assert_allclose(recovered_axes, camera)
            views.append((grid, motion))
        native = np.arange(0, 121, 1 / 128)
        selected, motion = average_views(views, native)
        t = native[selected]
        self.assertGreaterEqual(t[0], max(v[0][0] for v in views))
        self.assertLessEqual(t[-1], min(v[0][-1] for v in views))
        position = np.column_stack([.004 * np.sin(2 * np.pi * t / period), .002 * np.cos(2 * np.pi * t / period)])
        middle = (t > 30) & (t < 90)
        np.testing.assert_allclose(motion[middle, :2], position[middle], atol=.00002)
        expected = (GRAVITY / height - (2 * np.pi / period) ** 2) * position
        sensor = pendulum(t, motion)
        np.testing.assert_allclose(sensor['Accelerometer'][middle, :2], expected[middle], atol=.0007)
        np.testing.assert_allclose(np.linalg.norm(sensor['Orientation'], axis=1), 1)

    def test_stationary_lumbar_sensor(self):
        t = np.arange(128) / 128
        sensor = pendulum(t, np.zeros((len(t), 6)))
        np.testing.assert_array_equal(sensor['Accelerometer'], np.tile([0, 0, GRAVITY], (len(t), 1)))
        np.testing.assert_array_equal(sensor['Gyroscope'], np.zeros((len(t), 3)))


if __name__ == '__main__':
    unittest.main()
