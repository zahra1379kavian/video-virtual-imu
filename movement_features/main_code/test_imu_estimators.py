"""Analytic motion and reference-invariance checks for the cohort estimators."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation

from extract_imu_features import Features, analyze_rise_kinematics, save_rise_details
from head_features import HEAD_SIGNAL_METHOD, analyze_head_posture
from imu_feature_math import phase_rise_velocity
from preprocessing.imu.preprocess_imu import MOUNTING, body_frame, forward_candidates
from test_additional_features import rise_fixture


def nominal_fixture(reference_angle):
    trial, _ = rise_fixture()
    count = len(trial['t'])
    trunk = Rotation.from_euler('z', np.full(count, 70), degrees=True)
    head = trunk * Rotation.from_euler('y', np.full(count, 20), degrees=True)
    saved = Rotation.from_euler('xyz', [reference_angle, reference_angle / 2, 15], degrees=True)
    for sid, rotation in [('7507', head), ('7490', trunk)]:
        frame, _, _ = body_frame(np.asarray(MOUNTING[sid]['up']), forward_candidates(sid, False))
        vendor = rotation * Rotation.from_matrix(frame)
        orientation = (vendor * saved.inv()).as_quat()[:, [3, 0, 1, 2]]
        attrs = dict(R_body_from_sensor=saved.as_matrix(), frame_ok=False, quiet_ok=False)
        trial['sensors'][sid] = dict(values=dict(Orientation=orientation), attrs=attrs, valid=np.ones(count, bool))
    phase = dict(quality=[], lanes={'task': np.full(count, 'unclassified')})
    return trial, phase


class IMUEstimatorTests(unittest.TestCase):
    def test_nominal_head_angles_are_independent_of_the_failed_quiet_reference(self):
        for reference_angle in [-35, 0, 40]:
            trial, phase = nominal_fixture(reference_angle)
            results = Features(trial, phase)
            analyze_head_posture(results)
            for feature in ['head_pitch', 'neck_flexion_proxy']:
                row = next(row for row in results.rows if row['feature'] == feature)
                self.assertAlmostEqual(row['value'], 20, places=8)
                self.assertEqual(row['signal_source'], HEAD_SIGNAL_METHOD)
            self.assertFalse(trial['sensors']['7507']['attrs']['quiet_ok'])

    def test_head_processing_splits_gaps_and_requires_the_saved_transform(self):
        trial, phase = nominal_fixture(25)
        count = len(trial['t'])
        trial['sensors']['7507']['values']['Orientation'][count // 2] = 0
        results = Features(trial, phase)
        analyze_head_posture(results)
        observed = [row for row in results.rows if row['feature'] == 'head_pitch']
        self.assertEqual(len(observed), 2)
        self.assertLess(max(row['n'] for row in observed), count // 2 + 1)
        del trial['sensors']['7507']['attrs']['R_body_from_sensor']
        results = Features(trial, phase)
        analyze_head_posture(results)
        self.assertTrue(all(row['value'] is None for row in results.rows))

    def test_short_rise_reports_missing_filtered_timing(self):
        trial, item = rise_fixture()
        item['end'] = item['start'] + 15
        results = Features(trial, dict(quality=[], transitions=[item]))
        analyze_rise_kinematics(results, item, 1, {})
        timing = next(row for row in results.rows if row['feature'] == 'rise_peak_flexion_to_peak_extension_time')
        self.assertIsNone(timing['value'])
        self.assertIn('too short', timing['notes'])

    def test_phase_velocity_recovers_known_motion_without_stationary_anchors(self):
        trial, item = rise_fixture()
        trial['sensors']['6360']['values']['Gyroscope'][:] = 1
        times = trial['t']
        moving = (times >= 1.5) & (times <= 3.5)
        acceleration = trial['sensors']['6360']['values']['Accelerometer']
        acceleration[:, 2] = 9.80665
        acceleration[moving, 2] += .4 * np.pi / 2 * np.sin(np.pi * (times[moving] - 1.5))
        result, reason = phase_rise_velocity(trial, item)
        self.assertIsNotNone(result, reason)
        self.assertAlmostEqual(result['velocity'].max(), .4, delta=.004)
        self.assertAlmostEqual(result['displacement_m'], .4, delta=.01)
        np.testing.assert_allclose(result['velocity'][[0, -1]], 0, atol=1e-12)
        self.assertLessEqual(result['sensitivity_lower'], result['velocity'].max())
        self.assertGreaterEqual(result['sensitivity_upper'], result['velocity'].max())

    def test_phase_velocity_rejects_gaps_truncation_drift_and_downward_motion(self):
        for failure in ['gap', 'truncated', 'drift', 'downward']:
            trial, item = rise_fixture()
            if failure == 'gap':
                trial['sensors']['6360']['valid'][300] = False
            elif failure == 'truncated':
                item['flags'] = ['boundary_truncated']
            elif failure == 'drift':
                trial['sensors']['6360']['values']['Accelerometer'][:, 2] += .4
            else:
                acceleration = trial['sensors']['6360']['values']['Accelerometer']
                acceleration[:, 2] = 2 * 9.80665 - acceleration[:, 2]
            result, _ = phase_rise_velocity(trial, item)
            self.assertIsNone(result, failure)

    def test_saved_velocity_evidence_reproduces_the_exported_peak_and_integral(self):
        trial, item = rise_fixture()
        results = Features(trial, dict(quality=[], transitions=[item]))
        analyze_rise_kinematics(results, item, 1, {})
        with TemporaryDirectory() as directory:
            save_rise_details(results, Path(directory))
            row = next(row for row in results.rows if row['feature'] == 'sit_to_stand_peak_vertical_velocity')
            with np.load(Path(directory) / row['details_file']) as saved:
                self.assertEqual(row['value'], saved['velocity'].max())
                expected = cumulative_trapezoid(saved['acceleration'], saved['times'], initial=0)
                np.testing.assert_allclose(expected, saved['velocity'], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
