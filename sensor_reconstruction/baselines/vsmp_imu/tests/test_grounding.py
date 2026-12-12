"""Unit tests for the real-IMU steps of Method A (synthetic signals only).

Run:  cd VSMP_IMU && $PY -m unittest tests.test_grounding -v
"""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from method_a import grounding as g


def real_like(n=256 * 40, seed=0):
    """A stand-in for recorded data: gravity on +Z, different motion on every axis, small noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / g.RATE
    acc = np.column_stack([1.5 * np.sin(2 * np.pi * 1.0 * t), .6 * np.sin(2 * np.pi * 2.0 * t + 1), g.GRAVITY + .9 * np.sin(2 * np.pi * 3.0 * t + 2)])
    gyro = np.column_stack([.8 * np.sin(2 * np.pi * 1.0 * t + .5), .2 * np.sin(2 * np.pi * 0.5 * t), .4 * np.sin(2 * np.pi * 1.5 * t + 1)])
    acc[:, 0] += .4                                                                  # a mean that identifies the sign of X
    acc[:, 1] -= .3
    return np.concatenate([acc, gyro], axis=1) + rng.normal(0, [.05, .05, .05, .01, .01, .01], (n, 6))


class Statistics(unittest.TestCase):
    def test_identical_signals_have_zero_loss(self):
        windows = g.to_windows(real_like())
        target = g.stat_target(windows)
        self.assertLess(float(g.loss(g.statistics(windows, target['scale']), target['stats'])), 1e-12)

    def test_band_shares_sum_to_one(self):
        windows = g.to_windows(real_like())
        stats = g.statistics(windows, np.ones(6))
        np.testing.assert_allclose(stats['psd'].sum(0), 1, atol=1e-6)
        self.assertEqual(stats['cov'].shape, (6, 6))
        self.assertEqual(stats['r'].shape, (4 + 6 * len(g.LAGS),))


class Convention(unittest.TestCase):
    def test_there_are_96_conventions(self):
        self.assertEqual(len(g.conventions()), 96)

    def test_known_convention_is_recovered_from_scrambled_axes(self):
        real = real_like(seed=1)
        target = g.stat_target(g.to_windows(real))
        scramble = np.array([[0, -1., 0], [0, 0, 1.], [-1., 0, 0]])                  # the simulator uses other axes and signs
        synthetic = real_like(seed=2)
        synthetic = np.concatenate([synthetic[:, :3] @ scramble.T, synthetic[:, 3:] @ scramble.T], axis=1)
        gravity = np.tile(scramble @ np.array([0, 0, g.GRAVITY]), (len(synthetic), 1))
        chosen, info = g.choose_convention({'walk': synthetic}, {'walk': gravity}, {'walk': target})
        np.testing.assert_allclose(chosen['matrix'] @ scramble, np.eye(3), atol=1e-12)
        self.assertEqual(chosen['gravity'], 'included')

    def test_identity_is_chosen_when_axes_already_match(self):
        real = real_like(seed=1)
        target = g.stat_target(g.to_windows(real))
        synthetic = real_like(seed=3)
        gravity = np.tile([0, 0, g.GRAVITY], (len(synthetic), 1))
        _, info = g.choose_convention({'walk': synthetic}, {'walk': gravity}, {'walk': target})
        self.assertTrue(info['equals_known_convention'])


class SimulationInTheLoop(unittest.TestCase):
    def setUp(self):
        self.real = real_like(seed=4)
        self.target = g.stat_target(g.to_windows(self.real))
        self.identity = next(c for c in g.conventions() if c['order'] == (0, 1, 2) and c['signs'] == (1., 1., 1.) and c['gravity'] == 'included')
        self.noise = np.array([.05, .01])

    def test_candidates_stay_inside_the_bounds_and_loss_does_not_increase(self):
        tilt = Rotation.from_euler('xyz', [6, -4, 9], degrees=True).as_matrix()
        signal = real_like(n=256 * 6, seed=5)
        signal = np.concatenate([signal[:, :3] @ tilt, signal[:, 3:] @ tilt], axis=1)        # sensor mounted with an offset
        gravity = np.tile(tilt.T @ np.array([0, 0, g.GRAVITY]), (len(signal), 1))
        eta, final, info = g.fit_eta(signal, gravity, self.identity, self.target, self.noise, seed=7)
        self.assertLessEqual(info['loss_end'], info['loss_start'] + 1e-12)
        self.assertTrue(np.all(np.abs(eta[:3]) <= g.BOUNDS['angle_deg'] + 1e-9))
        self.assertTrue(np.all(np.abs(eta[3:6]) <= g.BOUNDS['acc_bias'] + 1e-9))
        self.assertTrue(np.all(np.abs(eta[6:9]) <= g.BOUNDS['gyro_bias'] + 1e-9))
        self.assertTrue(np.all((eta[9:] >= g.BOUNDS['noise'][0] - 1e-9) & (eta[9:] <= g.BOUNDS['noise'][1] + 1e-9)))
        self.assertEqual(final.shape, signal.shape)

    def test_fast_loss_equals_the_plain_computation(self):
        rng = np.random.default_rng(3)
        signal = real_like(n=256 * 5 + 77, seed=9)
        gravity = np.tile([.2, -.1, g.GRAVITY], (len(signal), 1))
        noise = rng.standard_normal(signal.shape)
        candidates = np.column_stack([rng.uniform(-10, 10, (40, 3)), rng.uniform(-.5, .5, (40, 3)), rng.uniform(-.05, .05, (40, 3)), rng.uniform(.5, 2, (40, 2))])
        for convention in [self.identity, g.conventions()[37], g.conventions()[90]]:
            plain = g.direct_loss(signal, gravity, convention, self.target, self.noise, noise, candidates)
            fast = g.FastLoss(signal, gravity, convention, self.target, self.noise, noise)(candidates)
            np.testing.assert_allclose(fast, plain, rtol=1e-9, atol=1e-9)

    def test_fit_is_reproducible(self):
        signal = real_like(n=256 * 4, seed=6)
        gravity = np.tile([0, 0, g.GRAVITY], (len(signal), 1))
        a = g.fit_eta(signal, gravity, self.identity, self.target, self.noise, seed=11)[0]
        b = g.fit_eta(signal, gravity, self.identity, self.target, self.noise, seed=11)[0]
        np.testing.assert_array_equal(a, b)

    def test_zero_residual_leaves_the_signal_unchanged_except_noise(self):
        signal = real_like(n=512, seed=8)
        eta = np.concatenate([np.zeros(9), np.ones(2)])
        out = g.apply_eta(signal, eta, np.zeros_like(signal), self.noise)[0]
        np.testing.assert_allclose(out, signal, atol=1e-12)


class RankGrounding(unittest.TestCase):
    def test_mapped_distribution_matches_the_real_one_and_order_is_kept(self):
        rng = np.random.default_rng(0)
        synthetic = rng.normal(0, 1, (20000, 6))
        real = rng.normal(3, .2, (20000, 6))
        mapping = g.RankMap(synthetic, real)
        mapped = mapping(synthetic)
        np.testing.assert_allclose(np.quantile(mapped, [.1, .5, .9], axis=0), np.quantile(real, [.1, .5, .9], axis=0), atol=.01)
        order = np.argsort(synthetic[:, 0])
        self.assertTrue(np.all(np.diff(mapped[order, 0]) >= -1e-12))

    def test_larger_synthetic_values_stay_larger_for_a_new_person(self):
        rng = np.random.default_rng(1)
        mapping = g.RankMap(rng.normal(0, 1, (20000, 6)), rng.normal(0, 5, (20000, 6)))
        quiet, lively = rng.normal(0, .5, (4000, 6)), rng.normal(0, 1.5, (4000, 6))
        self.assertLess(mapping(quiet).std(), mapping(lively).std())

    def test_split_is_disjoint_and_even(self):
        windows = np.arange(11 * 256 * 6, dtype=float).reshape(11, 256, 6)
        a, b = g.split_windows(windows, seed=3)
        self.assertEqual(len(a) + len(b), 11)
        self.assertLessEqual(abs(len(a) - len(b)), 1)
        self.assertFalse(set(a[:, 0, 0]) & set(b[:, 0, 0]))


if __name__ == '__main__':
    unittest.main()
