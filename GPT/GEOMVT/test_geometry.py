"""Numerical controls independent of the lab recordings."""

import unittest

import numpy as np

from geometry import combine, correct_motion, fundamental, planar_support, sampson


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.axes = np.array(
            [[[100.0, 0], [0, 200]], [[0, 250], [-120, 0]], [[-230, -60], [80, -150]]]
        )
        self.truth = np.random.default_rng(5237).normal(size=(60, 2)) * 0.004
        self.pixels = self.truth @ self.axes.transpose(0, 2, 1)
        self.valid = np.ones(self.pixels.shape[:2], dtype=bool)
        self.weights = np.array([2.0, 3.0, 5.0])

    def test_projection_in_two_different_cameras(self):
        ka = np.array([[500, 0, 128], [0, 520, 128], [0, 0, 1]])
        kb = np.array([[800, 0, 200], [0, 805, 180], [0, 0, 1]])
        h = np.eye(4)
        h[:3, :3] = [[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]]
        h[:3, 3] = [-2, 0.1, 0.4]
        p = np.column_stack([self.truth, np.full(len(self.truth), 3.0)])
        a, b = p @ ka.T, (p @ h[:3, :3].T + h[:3, 3]) @ kb.T
        a, b = (x[:, :2] / x[:, 2:] for x in (a, b))
        matrix = fundamental(ka, kb, h)
        d, _ = sampson(matrix, a, b)
        np.testing.assert_allclose(d, 0, atol=1e-20)
        changed = b + [0.0, 10.0]
        d, _ = sampson(matrix, a, changed)
        self.assertGreater(d.min(), 1)
        np.testing.assert_allclose(d, sampson(-2 * matrix.T, changed, a)[0])

    def test_rectified_pair_units_and_direction(self):
        h = np.eye(4)
        h[0, 3] = 1
        matrix = fundamental(np.eye(3), np.eye(3), h)
        d, normal = sampson(matrix, np.array([10, 7]), np.array([20, 3]))
        self.assertAlmostEqual(d, 4**2 / 2)
        p = np.array([[[4.0, 2.0]], [[1.0, 0.0]]])
        expected = np.array([[[4.0, 1.0]], [[1.0, 1.0]]])
        pairs = [(0, 1, normal, 0.25)]
        mask = np.ones((2, 1), bool)
        np.testing.assert_allclose(
            correct_motion(p, mask, pairs, guided=False), expected
        )
        np.testing.assert_allclose(
            correct_motion(p, mask, pairs, guided=True), 0.75 * p + 0.25 * expected
        )
        mask[0] = False
        np.testing.assert_array_equal(correct_motion(p, mask, pairs, guided=True), p)

    def test_zero_baseline(self):
        with self.assertRaises(ValueError):
            fundamental(np.eye(3), np.eye(3), np.eye(4))

    def test_exact_motion_with_partial_support(self):
        self.valid[0, 1:11] = False
        self.valid[1:, :4] = False
        self.pixels[~self.valid] = np.nan
        expected = self.truth.copy()
        expected[~self.valid.any(axis=0)] = 0
        np.testing.assert_allclose(
            planar_support(self.pixels, self.valid, self.axes), 1
        )
        for joint in (False, True):
            result = combine(
                self.pixels, self.valid, self.axes, self.weights, joint=joint
            )
            np.testing.assert_allclose(result, expected, atol=1e-14)

    def test_disagreement_needs_a_third_view(self):
        self.pixels[2] += [5.0, -5.0]
        votes = planar_support(self.pixels, self.valid, self.axes)
        self.assertLess(votes[2], 0.01)
        self.assertGreater(votes[0], 0.49)
        pair = planar_support(self.pixels[1:], self.valid[1:], self.axes[1:])
        self.assertEqual(pair[0], pair[1])
        for joint in (False, True):
            args = self.pixels, self.valid, self.axes
            plain = combine(*args, self.weights, joint=joint)
            guided = combine(*args, self.weights * votes, joint=joint)
            self.assertLess(
                np.linalg.norm(guided - self.truth), np.linalg.norm(plain - self.truth)
            )

    def test_joint_fit_matches_stacked_least_squares(self):
        self.pixels[0] += [1.0, -0.5]
        result = combine(self.pixels, self.valid, self.axes, self.weights, joint=True)
        scale = np.sqrt(self.weights) / np.linalg.norm(self.axes, axis=(1, 2))
        A = np.vstack(self.axes * scale[:, None, None])
        b = np.vstack(self.pixels.transpose(0, 2, 1) * scale[:, None, None])
        np.testing.assert_allclose(result, np.linalg.lstsq(A, b, rcond=None)[0].T)


if __name__ == "__main__":
    unittest.main()
