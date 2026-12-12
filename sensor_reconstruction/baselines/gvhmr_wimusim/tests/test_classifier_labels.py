import unittest

from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.classify_reconstruction import baseline_group


class ClassifierLabelTests(unittest.TestCase):
    def test_followup_and_legacy_group_cannot_change_zero_prior_falls(self):
        for followup, group in [('1', 'Patients'), ('2', 'Patients'), ('N/A', 'Unclassified')]:
            self.assertEqual(baseline_group(dict(previous_falls='0', future_falls=followup, group=group)), 'Healthy')

    def test_missing_prior_falls_cannot_use_followup_or_legacy_group(self):
        self.assertEqual(baseline_group(dict(previous_falls='', future_falls='1', group='Patients')), 'Unclassified')

    def test_prior_falls_define_positive_label_and_reject_invalid_counts(self):
        self.assertEqual(baseline_group(dict(previous_falls='2', future_falls='0', group='Healthy')), 'Patients')
        for value in ['-1', '.5']:
            with self.assertRaises(ValueError):
                baseline_group(dict(previous_falls=value))


if __name__ == '__main__':
    unittest.main()
