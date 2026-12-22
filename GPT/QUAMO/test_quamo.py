"""Numerical checks independent of the study caches."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from quamo import estimate


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(512) / 128
        self.pose = Rotation.from_euler("zyx", [1.4, -0.3, 0.7])
        self.q = self.pose.as_quat(scalar_first=True)

    def test_static_with_sign_changes(self):
        data = np.tile(self.q, (len(self.t), 1))
        data[1::2] *= -1
        for opts in (dict(alpha=1), dict(backward=True), dict(lowpass=True)):
            rot, rate = estimate(self.t, data, 4, **opts)
            np.testing.assert_allclose(rate, 0, atol=1e-10)
            np.testing.assert_allclose(
                (rot * self.pose.inv()).magnitude(), 0, atol=1e-11
            )

    def test_world_to_sensor_during_multiple_turns(self):
        motion = Rotation.from_euler("z", self.t * 4) * self.pose
        q = motion.as_quat(scalar_first=True, canonical=True)
        target = np.tile(self.pose.inv().apply([0, 0, 4]), (len(q), 1))
        # At constant speed, proportional torque must balance damping. A
        # one-way PD follower has a predictable phase lag even for clean data.
        wn = 2 * np.pi * 4
        lag = 2 * np.arcsin(np.sqrt(2) * wn * 4 / (2 * wn**2)) - 4 / 128
        mid = slice(224, -224)
        for reverse in (False, True):
            rot, rate = estimate(self.t, q, 4, backward=reverse, alpha=1)
            error = (motion * rot.inv()).as_rotvec()
            np.testing.assert_allclose(error[mid, 2], 0 if reverse else lag, atol=1e-10)
            np.testing.assert_allclose(rate[mid], target[mid], atol=1e-10)
            self.assertLess(np.max(abs(np.diff(rate, axis=0))), 2)

    def test_relative_rotations_recover_the_updated_rate(self):
        t = self.t
        angles = np.column_stack((np.sin(4 * t), np.cos(t), np.sin(7 * t)))
        q = Rotation.from_euler("xyz", angles).as_quat(scalar_first=True)
        for reverse in (True, False):
            rot, rate = estimate(t, q, 6, backward=reverse, alpha=1)
            interval = (rot[:-1].inv() * rot[1:]).as_rotvec() / np.diff(t)[:, None]
            centered = np.vstack(
                (interval[0], (interval[:-1] + interval[1:]) / 2, interval[-1])
            )
            np.testing.assert_allclose(rate, centered, atol=1e-10)

    def test_one_step_with_and_without_enhancement(self):
        # Two static observations, then a step of 0.2 rad around the Y axis.
        t = np.arange(3) / 25
        data = Rotation.from_euler("y", [0, 0, 0.2]).as_quat(scalar_first=True)
        for alpha in (0, 1):
            rot, rate = estimate(t, data, 1, alpha=alpha)
            expected = 2 * (2 * np.pi) ** 2 * np.sin(0.1) * (1 + alpha) / 25
            np.testing.assert_allclose(rate[-1], [0, expected, 0], atol=1e-12)
            np.testing.assert_allclose(
                rot[-1].as_rotvec(), [0, expected / 25, 0], atol=1e-12
            )

    def test_no_anticipation_in_forward_update(self):
        q = np.tile(self.q, (len(self.t), 1))
        q[256:] = [1, 0, 0, 0]
        rot, rate = estimate(self.t, q, 2)
        np.testing.assert_allclose(
            (rot[:256] * self.pose.inv()).magnitude(), 0, atol=1e-12
        )
        # The centered sample at 255 includes the next interval.
        np.testing.assert_allclose(rate[:255], 0, atol=1e-12)

    def test_invalid_or_unstable_inputs(self):
        q = np.tile(self.q, (len(self.t), 1))
        with self.assertRaises(ValueError):
            estimate(np.delete(self.t, 10), q[1:], 2)
        with self.assertRaises(ValueError):
            estimate(self.t, q, 35)
        for value in (0, np.nan):
            q[2] = value
            with self.assertRaises(ValueError):
                estimate(self.t, q, 1)
