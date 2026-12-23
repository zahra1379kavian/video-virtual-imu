"""No study files, models or CUDA required."""

import unittest

import numpy as np

from temporal import LOCKED, STAGGERED, complete


class InterleavingTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.arange(60) / 30.0
        self.times = [self.grid[p::3] for p in range(3)]

    def test_schedule_balance(self):
        for schedules, distinct in [(LOCKED, 1), (STAGGERED, 3)]:
            self.assertEqual(len(set(schedules)), len(schedules))
            for phases in schedules:
                self.assertEqual(len(set(phases)), distinct)
            for camera in zip(*schedules):
                np.testing.assert_array_equal(np.bincount(camera), [len(camera) // 3] * 3)

    def test_preserve_real_samples(self):
        paths = [np.random.default_rng(i).normal(size=(20, 2)) for i in range(3)]
        for method in ("linear", "own", "cross"):
            dense = complete(self.grid, self.times, paths, method)
            for i, x in enumerate(paths):
                np.testing.assert_allclose(dense[i, i::3], x, atol=1e-13)

    def test_constant_velocity(self):
        paths = [np.column_stack([3 * t + i, -2 * t]) for i, t in enumerate(self.times)]
        baseline = complete(self.grid, self.times, paths, "linear")
        cross = complete(self.grid, self.times, paths, "cross")
        np.testing.assert_allclose(cross, baseline, atol=1e-13)

    def test_quadratic_motion_with_view_offsets(self):
        truth = np.column_stack([self.grid**2, -3 * self.grid**2])
        paths = [truth[i::3] + i for i in range(3)]
        for method in ("own", "cross"):
            dense = complete(self.grid, self.times, paths, method)
            for i in range(3):
                np.testing.assert_allclose(dense[i, 6:-6], truth[6:-6] + i, atol=1e-12)
        baseline = complete(self.grid, self.times, paths, "linear")
        self.assertGreater(np.max(abs(baseline[0, 6:-6] - truth[6:-6])), 0.001)

    def test_donor_matters_only_to_cross(self):
        paths = [np.zeros((20, 2)) for _ in range(3)]
        paths[1][10, 0] = 1.0
        own = complete(self.grid, self.times, paths, "own")
        cross = complete(self.grid, self.times, paths, "cross")
        np.testing.assert_equal(own[0], 0)
        self.assertAlmostEqual(cross[0, 31, 0], 2 / 9)

    def test_reject_incorrect_track_rate(self):
        times = [t * 2 for t in self.times]
        paths = [np.column_stack([t, t]) for t in times]
        with self.assertRaises(AssertionError):
            complete(self.grid, times, paths, "cross")


if __name__ == "__main__":
    unittest.main()
