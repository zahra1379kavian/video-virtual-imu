"""Check multi-region physics, fixed-cohort fallback and the leave-one-person-out mean."""
import unittest

import numpy as np
import pandas as pd

from compare import all_metrics, loo_means
from sweep import FEATURES, multiregion


class Step2Tests(unittest.TestCase):
    def test_three_regions_recover_a_known_lumbar_displacement(self):
        times = np.arange(3600) / 30
        axes = np.array([[-240., 470.], [190., 30.]])
        xy = np.zeros((len(times), 23, 2))
        xy[:, [15, 16], 1] = 490
        xy[:, [13, 14], 1] = 350
        xy[:, [11, 12], 1] = 220
        xy[:, [5, 6], 1] = 40
        xy[:, 5] += .5 * .23 * 1.6 * axes[:, 1]
        xy[:, 6] -= .5 * .23 * 1.6 * axes[:, 1]
        xy[:, [17, 18, 20, 21]] = .15 * 1.6 * axes[:, 0]
        slope = np.column_stack([.004 * np.sin(2 * np.pi * .6 * times), .002 * np.cos(2 * np.pi * .6 * times)])
        projected = slope @ axes.T
        heights = .9 * np.array([450, 270, 70]) / 270
        tracks = dict(times=times, xy=xy, usable=np.ones(xy.shape[:2], bool), displacement_px=np.stack([heights[0] * projected, heights[1] * projected], axis=1))
        _, motion = multiregion(tracks, heights[2] * projected, 'left', 3.5)
        middle = (times > 30) & (times < 90)
        np.testing.assert_allclose(motion[middle, :2], .9 * slope[middle], atol=.00002)
        _, missing = multiregion(tracks, np.zeros_like(projected), 'left', 3.5)
        expected_ratio = heights[:2] @ heights[:2] / (heights @ heights)
        np.testing.assert_allclose(missing[:, :2], expected_ratio * motion[:, :2], atol=1e-10)

    def test_mean_and_fallback(self):
        data = pd.DataFrame(dict(subject=list('abcd'), condition='eyes_open', tracker='lk', camera='ch1', motion='pelvis', upper_hz=1., conversion='pendulum'))
        for f in FEATURES:
            data[f'real_{f}'] = data[f'real_tilt_{f}'] = [1., 2., 3., 4.]
            data[f'current_{f}'] = [2., 2., 1., 4.]
            data[f] = [1., 2., np.nan, 4.]
        data = loo_means(data)
        self.assertEqual(data.real_mean_ap[0], 3.)
        scores = all_metrics(data).iloc[0]
        self.assertEqual(scores.n_reference, 4)
        self.assertEqual(scores.n_camera, 3)
        self.assertEqual(scores.full_mae, .5)
        self.assertEqual(scores.available_mae, 0.)


if __name__ == '__main__':
    unittest.main()
