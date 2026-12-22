import unittest

import numpy as np
import torch

from compare_gait import folds
from score_events import fill_gaps, gait_features
from temporal import decode, fit_predict, labels, shifted, windows
from thresholds import stride_pairs


class GaitTest(unittest.TestCase):
    def test_stride_matching(self):
        ref = np.array([[0.0, 1.0], [1.0, 2.0]])
        self.assertEqual(stride_pairs(ref, np.array([[0.0, 2.0]])), {0: 0})
        self.assertFalse(stride_pairs(ref, np.array([[0.0, 2.0]]), 0.7))
        self.assertEqual(
            stride_pairs(ref, np.array([[0.01, 0.99], [0.2, 1.1], [1.1, 2.0]])),
            {0: 0, 1: 2},
        )
        self.assertFalse(stride_pairs(ref, np.empty((0, 4))))

    def test_swings_with_half_sample_crossing(self):
        t = np.arange(512) / 128
        p = np.array([[50, 98], [200, 252], [388, 438]])
        # A rising 0.5 tie counts as swing, one native sample before the first high tick.
        np.testing.assert_array_equal(decode(labels(len(t), p), t, 128), p + [-1, 0])

    def test_filter_partial_and_spurious_swings(self):
        t = np.arange(512) / 128
        mask = labels(len(t), [(0, 60), (100, 110), (200, 250), (468, 511)])
        mask[110] = False
        np.testing.assert_array_equal(decode(mask, t, 128), [[199, 250]])

    def test_no_reordering(self):
        base = np.array([[12, 64], [140, 180]])
        np.testing.assert_array_equal(shifted(base, [-0.5, 0], 128, 300), base)
        np.testing.assert_array_equal(shifted(base, [0.25, -0.25], 128, 300), base)
        np.testing.assert_array_equal(
            shifted(base, [1 / 128, 0], 128, 300), [[13, 64], [141, 180]]
        )

    def test_fill(self):
        base = np.array([[30, 75], [270, 320]])
        new = np.array([[15, 60], [128, 170], [215, 268], [277, 310]])
        t = np.arange(400) / 128
        np.testing.assert_array_equal(
            fill_gaps(base, new, t), [[30, 75], [128, 170], [215, 268], [270, 320]]
        )

    def test_swing_and_step_time(self):
        t = np.arange(512) / 128
        intervals = np.array([[30, 78], [158, 206], [286, 334]])
        data = {
            "t": t,
            "fs": 128,
            "lane": np.ones(len(t), bool),
            "current": {"left": intervals, "right": intervals + 64},
        }
        obs = gait_features(data, "current")
        self.assertAlmostEqual(obs["cadence", "both"], 120.0)
        self.assertAlmostEqual(obs["stride_time", "left"], 1.0)
        self.assertAlmostEqual(obs["swing_time", "right"], 0.375)

    def test_folds(self):
        data = [{"person": i} for i in range(35) for _ in range(3)]
        test = []
        for _, tr, te in folds(data):
            self.assertFalse(tr & te)
            test.extend(te)
        self.assertEqual(sorted(test), list(range(35)))

    def test_window_and_training_isolation(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(19)
        a = rng.normal(size=(223, 10)).astype(np.float32)
        np.testing.assert_array_equal(np.unique(windows(len(a))), np.arange(len(a)))
        for temporal in (True, False):
            args = ([a], [a[:, 0] > 0])
            first = fit_predict(*args, [a], temporal, 42, "cpu", epochs=1)
            second = fit_predict(*args, [a, a * 100], temporal, 42, "cpu", epochs=1)
            np.testing.assert_allclose(first[0], second[0], atol=1e-6)
            self.assertTrue(((first[0] >= 0) & (first[0] <= 1)).all())


if __name__ == "__main__":
    unittest.main()
