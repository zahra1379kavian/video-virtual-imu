import unittest

import numpy as np

if __package__:
    from .alignment_motion import fit_local_motion
else:
    from alignment_motion import fit_local_motion


class LocalMotionTests(unittest.TestCase):
    def setUp(self):
        self.settings = dict(fit_hz=30, min_overlap_s=4, min_coverage=0.8, min_motion_rad_s=0.05, offset_step_s=0.005, peak_separation_s=1, min_correlation=0.7, min_peak_margin=0.05)
        self.times = np.arange(1800) / 30

    def motion(self, times):
        return np.sin(1.9 * times + 0.075 * times ** 2) + 0.5 * np.cos(5.1 * times + 0.019 * times ** 2)

    def fit(self, reference, source):
        return fit_local_motion(dict(times=self.times, values=reference), dict(times=self.times, values=source), self.settings)

    def test_direction_changes_recover_one_timing_map(self):
        source = self.motion(self.times)
        sign = np.where((self.times // 12).astype(int) % 2, -1, 1)
        reference = sign * self.motion(self.times - 0.43)
        reference[(self.times > 17) & (self.times < 19)] = np.nan
        fit = self.fit(reference, source)
        self.assertEqual(fit["status"], "estimated")
        self.assertAlmostEqual(fit["offset_s"], 0.43, delta=0.02)
        self.assertTrue(fit["local_motion"]["changing_projection_sign"])
        self.assertGreater(fit["local_motion"]["contributing_windows"], 10)

    def test_periodic_motion_remains_ambiguous(self):
        source = np.sin(2 * np.pi * self.times)
        reference = np.sin(2 * np.pi * (self.times - 0.43))
        fit = self.fit(reference, source)
        self.assertEqual(fit["status"], "unresolved")
        self.assertLess(fit["peak_margin"], self.settings["min_peak_margin"])

    def test_low_motion_cannot_pass_local_normalization(self):
        source = 0.001 * self.motion(self.times)
        reference = 0.001 * self.motion(self.times - 0.43)
        fit = self.fit(reference, source)
        self.assertEqual(fit["status"], "unresolved")
        self.assertNotIn("offset_s", fit)

    def test_short_isolated_match_does_not_replace_recording_coverage(self):
        source = self.motion(self.times)
        reference = np.full(len(self.times), np.nan)
        reference[600:720] = self.motion(self.times[600:720] - 0.43)
        fit = self.fit(reference, source)
        self.assertEqual(fit["status"], "unresolved")

    def test_unrelated_motion_is_rejected(self):
        random = np.random.default_rng(21)
        fit = self.fit(random.normal(size=len(self.times)), random.normal(size=len(self.times)))
        self.assertEqual(fit["status"], "unresolved")
        self.assertLess(fit["correlation"], self.settings["min_correlation"])


if __name__ == "__main__":
    unittest.main()
