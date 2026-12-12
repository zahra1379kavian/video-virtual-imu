import unittest

import numpy as np

if __package__:
    from .measure_alignment_lag import analyze_signals, zero_lag_comparison
else:
    from measure_alignment_lag import analyze_signals, zero_lag_comparison


class AlignmentLagTests(unittest.TestCase):
    def setUp(self):
        self.settings = dict(fit_hz=30, min_overlap_s=4, min_coverage=0.8, min_motion_rad_s=0.05, offset_step_s=0.005, peak_separation_s=1, min_correlation=0.7, min_peak_margin=0.05, max_gap_s=0.1, boundary_s=0.2)
        self.times = np.arange(1800) / 30

    def motion(self, times):
        return np.sin(1.9 * times + 0.075 * times ** 2) + 0.5 * np.cos(5.1 * times + 0.019 * times ** 2)

    def signals(self, delay, correction):
        before = dict(times=self.times, values=self.motion(self.times))
        after = dict(times=self.times + correction, values=before["values"].copy())
        pose = dict(times=self.times, values=self.motion(self.times - delay))
        return pose, before, after

    def test_known_correction_moves_peak_to_zero_with_missing_data(self):
        pose, before, after = self.signals(1.35, 1.35)
        pose["values"][400:450] = np.nan
        before["values"][950:1010] = np.nan
        after["values"][950:1010] = np.nan
        metrics = analyze_signals(pose, before, after, self.settings, False, 1.35)["metrics"]
        self.assertAlmostEqual(metrics["before_peak_lag_s"], 1.35, delta=0.01)
        self.assertAlmostEqual(metrics["after_peak_lag_s"], 0, delta=0.01)
        self.assertGreater(metrics["zero_score_gain"], 0.4)
        self.assertEqual(metrics["outcome"], "strong_peak_near_zero")

    def test_wrong_correction_retains_a_nonzero_peak(self):
        pose, before, after = self.signals(1.35, 0.75)
        metrics = analyze_signals(pose, before, after, self.settings, False, 0.75)["metrics"]
        self.assertAlmostEqual(metrics["after_peak_lag_s"], 0.6, delta=0.01)
        self.assertEqual(metrics["outcome"], "strong_peak_away_from_zero")

    def test_local_score_handles_projection_direction_changes(self):
        pose, before, after = self.signals(0.43, 0.43)
        pose["values"] *= np.where((self.times // 12).astype(int) % 2, -1, 1)
        metrics = analyze_signals(pose, before, after, self.settings, True, 0.43)["metrics"]
        self.assertAlmostEqual(metrics["after_peak_lag_s"], 0, delta=0.02)
        self.assertEqual(metrics["outcome"], "strong_peak_near_zero")

    def test_low_motion_has_no_reportable_peak(self):
        pose, before, after = self.signals(1.35, 1.35)
        for signal in [pose, before, after]:
            signal["values"] *= 0.001
        metrics = analyze_signals(pose, before, after, self.settings, False, 1.35)["metrics"]
        self.assertIsNone(metrics["after_peak_lag_s"])
        self.assertIsNone(metrics["after_zero_score"])
        self.assertEqual(metrics["outcome"], "insufficient_motion_or_coverage")

    def test_periodic_peaks_remain_ambiguous_after_correct_shift(self):
        before = dict(times=self.times, values=np.sin(2 * np.pi * self.times))
        after = dict(times=self.times + 0.43, values=before["values"].copy())
        pose = dict(times=self.times, values=np.sin(2 * np.pi * (self.times - 0.43)))
        metrics = analyze_signals(pose, before, after, self.settings, False, 0.43)["metrics"]
        self.assertGreater(metrics["after_peak_score"], 0.99)
        self.assertEqual(metrics["outcome"], "weak_or_ambiguous_peak")

    def test_zero_lag_gain_uses_the_same_samples(self):
        pose, before, after = self.signals(1.35, 1.35)
        pose["values"][100:120] = np.nan
        result = zero_lag_comparison(pose, before, after, self.settings, False, [])
        interpolated = np.interp(self.times, after["times"], after["values"], left=np.nan, right=np.nan)
        valid = np.isfinite(pose["values"]) & np.isfinite(interpolated)
        expected_before = abs(np.corrcoef(pose["values"][valid], before["values"][valid])[0, 1])
        expected_after = abs(np.corrcoef(pose["values"][valid], interpolated[valid])[0, 1])
        self.assertEqual(result["common_zero_samples"], valid.sum())
        self.assertAlmostEqual(result["before_zero_score"], expected_before)
        self.assertAlmostEqual(result["after_zero_score"], expected_after)


if __name__ == "__main__":
    unittest.main()
