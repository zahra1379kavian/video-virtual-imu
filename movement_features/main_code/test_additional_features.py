"""Independent formula checks and eligibility boundaries for the added features."""

import itertools
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from balance_math import sample_entropy, sway_shape
from extract_imu_features import Features, analyze_freezing_index, analyze_rise_kinematics, turning_contacts
from extract_movement_features import Results, analyze_sway, read_catalog
from imu_feature_math import GRAVITY, freezing_index, rise_velocity
from video_task_features import tug_components, turning_placements
from vendor_features import vendor_walking_features
from head_features import analyze_head_posture_quiet_reference as analyze_head_posture, analyze_turn_coordination


def rise_fixture():
    fs = 128
    times = np.arange(0, 5, 1 / fs)
    moving = (times >= 1.5) & (times <= 3.5)
    acceleration = np.zeros((len(times), 3))
    acceleration[:, 2] = GRAVITY
    acceleration[moving, 2] += 0.4 * np.pi ** 2 / 8 * np.cos(np.pi * (times[moving] - 1.5) / 2)
    gyro = np.zeros_like(acceleration)
    gyro[moving, 1] = np.radians(10)
    values = dict(Accelerometer=acceleration, Gyroscope=gyro, Orientation=np.tile([1., 0, 0, 0], (len(times), 1)), Angles=np.zeros((len(times), 4)))
    trial = dict(t=times, fs=fs, valid=np.ones(len(times), bool), sensors={'6360': dict(values=values, valid=np.ones(len(times), bool))}, subject='Sub998', task='sit_to_stand', condition='unknown', alignment={}, clean_path=Path('synthetic.h5'), path=Path('synthetic.h5'))
    item = dict(start=round(1.5 * fs), end=round(3.5 * fs), complete=True, flags=[])
    return trial, item


class AdditionalFeatureTests(unittest.TestCase):
    def test_tug_chair_rise_requires_initial_seated_posture_and_allows_a_wait(self):
        times = np.arange(0, 8, 1 / 30)
        progress = np.clip(times - 4, 0, 1)
        names = ['nose', 'left_hip', 'right_hip', 'left_shoulder', 'right_shoulder', 'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
        points = np.zeros((len(times), len(names), 2))
        points[:, :, 0] = 100
        for side in ['left', 'right']:
            points[:, names.index(side + '_hip'), 1] = 300 - 100 * progress
            points[:, names.index(side + '_shoulder'), 1] = 200 - 100 * progress
            points[:, names.index(side + '_knee'), 0] += 40 * (1 - progress)
            points[:, names.index(side + '_knee'), 1] = 300
            points[:, names.index(side + '_ankle'), 0] += 40 * (1 - progress)
            points[:, names.index(side + '_ankle'), 1] = 400
        points[:, 0, 1] = 150 - 100 * progress
        components = tug_components(points, times, np.ones(len(times), int), names)
        rise = next(item for item in components if item['component'] == 'chair_rise')
        self.assertGreater(rise['start_s'], 3.8)

    def test_entropy_matches_direct_pair_counting(self):
        values = np.random.default_rng(17).normal(size=90)
        tolerance = 0.2 * np.std(values, ddof=1)
        matches = []
        for dimension in (2, 3):
            count = sum(np.max(np.abs(values[a:a + dimension] - values[b:b + dimension])) <= tolerance for a, b in itertools.combinations(range(len(values) - 2), 2))
            matches.append(count)
        expected = -np.log(matches[1] / matches[0])
        self.assertAlmostEqual(sample_entropy(values), expected)
        self.assertIsNone(sample_entropy(np.ones(200)))

    def test_ellipse_area_matches_covariance_determinant_and_rotation(self):
        times = np.arange(0, 30, 0.1)
        values = np.column_stack([2 * np.sin(2 * np.pi * times), 0.5 * np.cos(2 * np.pi * times)])
        result = {feature: value for feature, value, _ in sway_shape(times, values, ['u', 'v'], 'px^2')}
        covariance = np.cov(values.T)
        expected = np.pi * 5.99146454710798 * np.sqrt(np.linalg.det(covariance))
        self.assertAlmostEqual(result['ellipse_95_area'], expected)
        rotated = values @ np.array([[0.6, -0.8], [0.8, 0.6]])
        rotated_result = {feature: value for feature, value, _ in sway_shape(times, rotated, ['u', 'v'], 'px^2')}
        self.assertAlmostEqual(rotated_result['ellipse_95_area'], expected)
        short = {feature: value for feature, value, _ in sway_shape(times[:100], values[:100], ['u', 'v'], 'px^2')}
        self.assertIsNone(short['sample_entropy_u'])

    def test_video_entropy_does_not_join_two_short_tracks(self):
        times = np.arange(0, 30, 1 / 30)
        values = np.column_stack([100 + np.sin(times), 100 + np.cos(times)])
        points = np.repeat(values[:, None], 2, axis=1)
        ids = np.where(times < 15, 1, 2)
        names = ['left_hip', 'right_hip']
        clip = dict(task='sway_open', channel='ch1', times=times, points=points, ids=ids, names=names, lookup={name: i for i, name in enumerate(names)}, interpolated=np.zeros((len(times), 2), bool), folder=Path('synthetic'), metadata=dict(source_video='synthetic.mp4'))
        catalog = read_catalog(Path(__file__).resolve().parents[1] / 'movement_feature.md')
        with tempfile.TemporaryDirectory() as directory:
            results = Results('Sub998', catalog, Path(directory))
            analyze_sway(results, clip, {})
        entropy = [row for row in results.rows if row['metric'] == 'Sway sample entropy']
        self.assertEqual(len(entropy), 4)
        self.assertTrue(all(row['value'] is None for row in entropy))

    def test_freezing_ratio_recovers_known_band_powers(self):
        fs = 128
        times = np.arange(0, 7, 1 / fs)
        signal = np.sin(2 * np.pi * times) + 2 * np.sin(10 * np.pi * times)
        result = freezing_index(times, signal, fs)
        self.assertEqual(len(result), 3)
        np.testing.assert_allclose([item['value'] for item in result], 4, atol=1e-8)
        self.assertIsNone(freezing_index(times, np.zeros(len(times)), fs)[0]['value'])
        self.assertEqual(freezing_index(times, signal, 16), [])

    def test_freezing_rejects_source_with_band_already_removed(self):
        trial, item = rise_fixture()
        times = np.arange(0, 8, 1 / trial['fs'])
        trial.update(t=times, valid=np.ones(len(times), bool))
        vertical = GRAVITY + np.sin(2 * np.pi * times) + 2 * np.sin(10 * np.pi * times)
        values = dict(Accelerometer=np.column_stack([np.zeros(len(times)), np.zeros(len(times)), vertical]), Orientation=np.tile([1., 0, 0, 0], (len(times), 1)))
        trial['sensors']['7450'] = dict(values=values, valid=np.ones(len(times), bool), attrs={'acc_cutoff_hz': 5})
        results = Features(trial, dict(quality=[]))
        analyze_freezing_index(results)
        self.assertTrue(all(row['value'] is None for row in results.rows))
        self.assertTrue(all(row['status'] == 'unavailable' for row in results.rows))
        trial['sensors']['7450']['acceleration_unfiltered'] = True
        results = Features(trial, dict(quality=[]))
        analyze_freezing_index(results)
        ratios = [row['value'] for row in results.rows if row['value'] is not None]
        self.assertEqual(len(ratios), 5)
        np.testing.assert_allclose(ratios, 4, atol=1e-8)

    def test_rise_velocity_matches_known_vertical_motion_and_rejects_gaps(self):
        trial, item = rise_fixture()
        result, reason = rise_velocity(trial, item)
        self.assertIsNotNone(result, reason)
        self.assertAlmostEqual(np.max(result['velocity']), 0.4 * np.pi / 4, delta=0.004)
        self.assertAlmostEqual(result['displacement_m'], 0.4, delta=0.01)
        trial['sensors']['6360']['valid'][round(2.5 * trial['fs'])] = False
        result, reason = rise_velocity(trial, item)
        self.assertIsNone(result)
        self.assertIn('continuous', reason)

    def test_power_requires_reviewed_unsupported_interval_and_mass(self):
        trial, item = rise_fixture()
        phase = dict(quality=[], transitions=[item])
        results = Features(trial, phase)
        analyze_rise_kinematics(results, item, 1, {})
        self.assertIsNone(next(row['value'] for row in results.rows if row['feature'] == 'relative_sit_to_stand_peak_power'))
        config = dict(body_mass_kg=53, reviewed_rises=[dict(start_s=1.4, end_s=3.6, seat_off_s=1.5, standing_s=3.5, reviewed=True, com_model='lumbar_proxy')])
        results = Features(trial, phase)
        analyze_rise_kinematics(results, item, 1, config)
        relative = next(row['value'] for row in results.rows if row['feature'] == 'relative_sit_to_stand_peak_power')
        absolute = next(row['value'] for row in results.rows if row['feature'] == 'sit_to_stand_peak_power')
        self.assertGreater(relative, 0)
        self.assertAlmostEqual(absolute, 53 * relative)

    def test_turn_contacts_are_detected_without_straight_walking_labels(self):
        fs = 128
        times = np.arange(0, 6, 1 / fs)
        rate = np.radians(80 * np.cos(2 * np.pi * times))
        values = dict(Gyroscope=np.column_stack([np.zeros(len(times)), rate, np.zeros(len(times))]))
        sensor = dict(values=values, valid=np.ones(len(times), bool))
        trial = dict(t=times, fs=fs, valid=np.ones(len(times), bool), sensors={'7450': sensor, '7464': sensor})
        events = turning_contacts(trial)
        self.assertGreaterEqual(len(events), 8)
        self.assertEqual({item['side'] for item in events}, {'left', 'right'})

    def test_video_placements_require_translation_and_continuous_visibility(self):
        times = np.arange(0, 5, 1 / 60)
        names = ['left_heel', 'right_heel', 'left_big_toe', 'right_big_toe', 'left_hip', 'right_hip', 'left_shoulder', 'right_shoulder']
        points = np.zeros((len(times), len(names), 2))
        points[:, :4, 1] = 220
        points[:, 4:6, 1] = 100
        for side, start in [('left', 1), ('right', 2)]:
            progress = np.clip((times - start) / 0.5, 0, 1)
            movement = 30 * (3 * progress ** 2 - 2 * progress ** 3)
            points[:, names.index(side + '_heel'), 0] = movement
            points[:, names.index(side + '_big_toe'), 0] = movement + 15
        ids = np.ones(len(times), int)
        events, covered = turning_placements(points, times, ids, names, 0.5, 4)
        self.assertTrue(covered)
        self.assertEqual(len(events), 2)
        pivot = points.copy()
        pivot[:, names.index('left_heel'), 0] = 0
        events, _ = turning_placements(pivot, times, ids, names, 0.5, 4)
        self.assertEqual([item['side'] for item in events], ['right'])
        points[100] = np.nan
        self.assertFalse(turning_placements(points, times, ids, names, 0.5, 4)[1])

    def test_tug_turnaround_never_bridges_missing_frames(self):
        times = np.arange(0, 12, 1 / 30)
        names = ['nose', 'left_hip', 'right_hip', 'left_shoulder', 'right_shoulder']
        points = np.zeros((len(times), len(names), 2))
        points[:, :, 0] = np.interp(times, [0, 2, 5, 7, 10, 12], [0, 0, 300, 300, 0, 0])[:, None]
        points[:, 1:3, 1] = 100
        ids = np.ones(len(times), int)
        components = tug_components(points, times, ids, names)
        self.assertEqual([item['component'] for item in components], ['pelvis_reversal_window'])
        self.assertGreater(components[0]['end_s'] - components[0]['start_s'], 1.5)
        points[180] = np.nan
        self.assertEqual(tug_components(points, times, ids, names), [])

    def test_vendor_import_preserves_units_and_excludes_unscoped_invalid_values(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = Path(directory) / 'Sub998'
            source = subject / 'imu/walk.csv'
            source.parent.mkdir(parents=True)
            with source.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=['h5_file', 'status', 'apa_apa_duration', 'lower_limb_foot_strike_angle_l_mean'])
                writer.writeheader()
                writer.writerows([dict(h5_file='valid.h5', status='valid', apa_apa_duration=0.3, lower_limb_foot_strike_angle_l_mean=14), dict(h5_file='invalid.h5', status='invalid', apa_apa_duration=9)])
            rows, manifest = vendor_walking_features(subject)
            apa = [row for row in rows if row['feature'] == 'vendor_apa_duration']
            self.assertEqual([row['value'] for row in apa], [0.3, None])
            self.assertEqual([row['source_status'] for row in apa], ['valid', 'invalid'])
            self.assertEqual(apa[0]['unit'], 's')
            self.assertIn("'9'", apa[1]['notes'])
            self.assertTrue(all(row['analysis_scope'] == 'vendor_reference' for row in rows))
            self.assertEqual(manifest['source'], str(source))
            metadata = subject / 'imu/vendor/SubjectMetadata.xml'
            metadata.parent.mkdir()
            metadata.write_text('<root><trial fileName="invalid.h5"><log>Error::Unable to find still period (7507) Neck/Middle angles will be unavailable.:::Info::Found 100 valid gait cycles</log></trial></root>')
            rows, manifest = vendor_walking_features(subject)
            apa = [row for row in rows if row['feature'] == 'vendor_apa_duration']
            self.assertEqual([row['value'] for row in apa], [0.3, 9.0])
            self.assertEqual(apa[1]['source_status'], 'invalid')
            self.assertIn('vendor_metadata_sha256', manifest)

    def test_vendor_status_is_scoped_to_the_failed_feature(self):
        from vendor_features import vendor_field_issue
        neck = 'Error::Unable to find still period (7507) Neck/Middle angles will be unavailable.:::Info::Found 113 valid gait cycles'
        apa = 'Warning::Unable to find first step for anticipatory postural adjustment detection.'
        foot = 'Warning::The algorithm did not find a period within the recording where the Right Foot sensor was stationary.'
        self.assertEqual(vendor_field_issue('apa_apa_duration', 'invalid', neck), '')
        self.assertEqual(vendor_field_issue('lower_limb_foot_strike_angle_l_mean', 'invalid', neck), '')
        self.assertTrue(vendor_field_issue('joint_neck_flex_ext_min_mean', 'invalid', neck))
        self.assertEqual(vendor_field_issue('lower_limb_foot_strike_angle_l_mean', 'warning_2', apa), '')
        self.assertTrue(vendor_field_issue('apa_apa_duration', 'warning_2', apa))
        self.assertTrue(vendor_field_issue('lower_limb_foot_strike_angle_r_mean', 'invalid', foot))
        self.assertEqual(vendor_field_issue('lower_limb_foot_strike_angle_l_mean', 'invalid', foot), '')
        self.assertTrue(vendor_field_issue('apa_apa_duration', 'invalid', 'Error::std::exception'))
        self.assertTrue(vendor_field_issue('apa_apa_duration', 'invalid', ''))

    def test_neck_pitch_uses_relative_body_rotation(self):
        trial, item = rise_fixture()
        count = len(trial['t'])
        trunk = Rotation.from_euler('z', np.full(count, 70), degrees=True)
        head = trunk * Rotation.from_euler('y', np.full(count, 20), degrees=True)
        for sid, rotation in [('7507', head), ('7490', trunk)]:
            values = dict(Orientation=rotation.as_quat()[:, [3, 0, 1, 2]], Angles=np.zeros((count, 4)))
            trial['sensors'][sid] = dict(values=values, valid=np.ones(count, bool), attrs=dict(frame_ok=True, quiet_ok=True))
        phase = dict(quality=[], lanes={'task': np.full(count, 'standing')})
        results = Features(trial, phase)
        analyze_head_posture(results)
        neck = next(row for row in results.rows if row['feature'] == 'neck_flexion_proxy')
        self.assertAlmostEqual(neck['value'], 20)
        trial['sensors']['7507']['attrs']['frame_ok'] = False
        results = Features(trial, phase)
        analyze_head_posture(results)
        self.assertTrue(all(row['value'] is None for row in results.rows))

    def test_turn_coordination_retains_onset_order_and_rejects_missing_orientation(self):
        trial, item = rise_fixture()
        times = trial['t']
        for sid, onset in [('7507', 1.2), ('7490', 1.4), ('6360', 1.6)]:
            progress = np.clip((times - onset) / 1.5, 0, 1)
            yaw = 180 * (3 * progress ** 2 - 2 * progress ** 3)
            orientation = Rotation.from_euler('z', yaw, degrees=True).as_quat()[:, [3, 0, 1, 2]]
            trial['sensors'][sid] = dict(values=dict(Orientation=orientation), valid=np.ones(len(times), bool), attrs={})
        phase = dict(quality=[], turns=[dict(start=round(trial['fs']), end=round(4 * trial['fs']))])
        results = Features(trial, phase)
        analyze_turn_coordination(results)
        delay = next(row['value'] for row in results.rows if row['feature'] == 'head_sternum_turn_onset_delay')
        self.assertAlmostEqual(delay, -0.2, delta=0.05)
        separation = next(row['value'] for row in results.rows if row['feature'] == 'head_lumbar_turn_peak_heading_separation')
        self.assertGreater(separation, 20)
        trial['sensors']['7507']['valid'][round(2 * trial['fs'])] = False
        results = Features(trial, phase)
        analyze_turn_coordination(results)
        self.assertTrue(all(row['value'] is None for row in results.rows))


if __name__ == '__main__':
    unittest.main()
