"""Keep clinical/vendor references distinct and match saved measurements by identity."""

import unittest

from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.audit_feature_targets import compare_saved, measurement_key, reference_role


class ReferenceSourceTests(unittest.TestCase):
    def test_clinical_and_vendor_values_are_not_signal_targets(self):
        clinical = dict(modality='clinical_record', feature='Recorded clinical gait speed')
        vendor = dict(modality='imu', feature='gait_speed', source_stage='vendor_summary', analysis_scope='vendor_reference')
        aligned = dict(modality='imu', feature='gait_speed', source_stage='aligned', analysis_scope='aligned_imu')
        clean = aligned | dict(source_stage='clean', analysis_scope='native_imu_only')
        self.assertEqual(reference_role(clinical), 'clinical_reference')
        self.assertEqual(reference_role(vendor), 'vendor_reference')
        self.assertEqual(reference_role(aligned), 'paired_sensor_target')
        self.assertEqual(reference_role(clean), 'sensor_feature_requires_paired_coverage')

    def test_unknown_sensor_source_is_not_accepted_as_paired(self):
        self.assertEqual(reference_role(dict(modality='imu')), 'unclassified_sensor_source')

    def test_mount_alias_and_subject_prefix_preserve_measurement_identity(self):
        row = dict(subject='Sub001', trial='Sub001_20251105_walk', source='/mnt/share/preprocessed/Sub001/imu/alignedData/run_01/walk.h5', start_s='0', end_s='3.0')
        alias = row | dict(trial='20251105_walk', source='/Volumes/share/preprocessed/Sub001/imu/alignedData/run_01/walk.h5', start_s='0.0', end_s='3')
        self.assertEqual(measurement_key(row), measurement_key(alias))

    def test_different_sides_intervals_units_tasks_and_runs_do_not_match(self):
        row = dict(subject='Sub001', trial='walk', feature='gait_speed', side='left', task='walk', unit='m/s', start_s='1', end_s='2', source='/data/preprocessed/Sub001/imu/alignedData/run_01/walk.h5')
        changes = [dict(side='right'), dict(start_s='1.1'), dict(unit='cm/s'), dict(task='tug'), dict(method='different stride algorithm'), dict(analysis_scope='vendor_reference'), dict(source='/data/preprocessed/Sub001/imu/alignedData/run_02/walk.h5')]
        for change in changes:
            with self.subTest(change=change):
                self.assertNotEqual(measurement_key(row), measurement_key(row | change))

    def test_duplicate_or_missing_saved_measurements_do_not_pass(self):
        row = dict(value='0.61')
        self.assertEqual(compare_saved(row, [])['status'], 'missing_saved_measurement')
        self.assertEqual(compare_saved(row, [row, row])['status'], 'ambiguous_saved_measurement')

    def test_missing_values_are_not_treated_as_zero(self):
        self.assertEqual(compare_saved(dict(value=''), [dict(value='0')])['status'], 'unavailable_in_paired_audit')
        self.assertEqual(compare_saved(dict(value='0'), [dict(value='')])['status'], 'saved_value_unavailable')

    def test_changed_values_are_reported(self):
        row = dict(value='0.61')
        self.assertEqual(compare_saved(row, [dict(value='0.6100000000000001')])['status'], 'matches_saved')
        self.assertEqual(compare_saved(row, [dict(value='0.71')])['status'], 'value_differs')


if __name__ == '__main__':
    unittest.main()
