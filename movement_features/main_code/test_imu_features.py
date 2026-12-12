"""Numerical reference signals, missing-data boundaries, provenance and CLI exports."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from clinical_features import numeric_measurement, read_clinical, sha256
from extract_imu_features import Features, analyze_turns, load_trial, process_trial, recover_turn_prefix
from unittest.mock import patch
from imu_feature_math import GRAVITY, distance_summary, foot_strides, harmonic_ratio, integrate_stride, sway_features, temporal_features, world_acceleration


def walking_fixture(seconds=8, fs=128):
    times = np.arange(0, seconds, 1 / fs)
    phase = times % 1
    moving = (phase >= 0.2) & (phase <= 0.8)
    progress = np.clip((phase - 0.2) / 0.6, 0, 1)
    acceleration = np.zeros((len(times), 3))
    acceleration[:, 2] = GRAVITY
    acceleration[moving, 0] = 2 * np.pi * 1.2 / 0.6 ** 2 * np.sin(2 * np.pi * progress[moving])
    gyro = np.zeros_like(acceleration)
    gyro[moving, 1] = np.radians(200) * np.sin(np.pi * progress[moving]) ** 2
    quaternion = np.tile([1., 0, 0, 0], (len(times), 1))
    values = dict(Accelerometer=acceleration, Gyroscope=gyro, Orientation=quaternion)
    sensor = dict(values=values, valid=np.ones(len(times), bool), attrs={})
    trial = dict(t=times, fs=fs, valid=np.ones(len(times), bool), sensors={'7469': sensor, '7452': sensor})
    found = dict(lanes={'task': np.full(len(times), 'straight_walking')})
    return trial, found


class IMUFeatureTests(unittest.TestCase):
    def test_distance_coverage_excludes_sustained_stillness_but_rejects_missing_foot_motion(self):
        trial, phase = walking_fixture()
        strides = []
        for side in ['left', 'right']:
            for second in range(8):
                start, end = round((second + 0.15) * trial['fs']), round((second + 0.85) * trial['fs'])
                strides.append(dict(side=side, start_s=trial['t'][start], end_s=trial['t'][end], start_index=start, end_index=end, length_m=1))
        summary = distance_summary(trial, strides, phase, 0, 8)
        self.assertTrue(summary['full_window'])
        self.assertGreater(summary['left_motion_coverage'], 0.99)
        self.assertLess(summary['left_task_motion_coverage'], 0.75)
        self.assertEqual(summary['distance_m'], 8)
        incomplete = distance_summary(trial, strides[1:], phase, 0, 8)
        self.assertFalse(incomplete['full_window'])
        self.assertLess(incomplete['left_motion_coverage'], 0.9)

    def test_vendor_invalid_walk_is_processed_with_status_preserved(self):
        from imu_feature_math import SPATIAL_PARAMETERS
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'walk.h5'
            trial, _ = walking_fixture()
            with h5py.File(path, 'w') as handle:
                handle.attrs.update(subject='Sub999', task='walk', condition='6min', status='invalid')
                handle['t'] = trial['t']
                handle['Time'] = np.rint(trial['t'] * 1e6).astype(np.int64)
                for sid in ['6360', '6306', '6307', '7450', '7464', '7469', '7452']:
                    sensor = handle.create_group('Sensors/' + sid)
                    for name, values in trial['sensors']['7469']['values'].items():
                        sensor[name] = values
                    sensor['Angles'] = np.zeros((len(trial['t']), 4))
            before = sha256(path)
            result = process_trial(path, root / 'out', SPATIAL_PARAMETERS, {})
            self.assertEqual(result['status'], 'processed')
            with (root / 'out/features.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(any(row['value'] != '' for row in rows))
            self.assertTrue(all(row['source_status'] == 'invalid' for row in rows))
            self.assertTrue(all('source_status:invalid' in row['quality'] for row in rows))
            distance = next(row for row in rows if row['feature'] == 'six_minute_walk_distance')
            self.assertEqual(distance['status'], 'unavailable')
            self.assertEqual(sha256(path), before)

    def test_turn_angle_uses_gyro_and_keeps_a_heading_jump_as_a_diagnostic(self):
        times = np.arange(121) / 30
        yaw = 90 * times + np.where(times >= 2, 12, 0)
        orientation = Rotation.from_euler('z', yaw, degrees=True).as_quat()[:, [3, 0, 1, 2]]
        values = dict(Angles=np.column_stack([np.zeros(len(times)),np.zeros(len(times)),yaw,np.zeros(len(times))]), Gyroscope=np.tile([0.,0,np.pi/2],(len(times),1)), Orientation=orientation)
        trial = dict(subject='Sub999',task='turn_360',condition='',clean_path=Path('synthetic'),path=Path('synthetic'),t=times,fs=30,valid=np.ones(len(times),bool),sensors={'6360':dict(values=values,valid=np.ones(len(times),bool))},alignment={})
        turn = dict(start=0,end=len(times),direction='left',angle_deg=372,hesitations=[],flags=[])
        results = Features(trial,dict(quality=[],turns=[turn]))
        with patch('extract_imu_features.turning_contacts',return_value=[]):
            analyze_turns(results)
        self.assertAlmostEqual(next(row['value'] for row in results.rows if row['feature']=='turn_angle'),360)
        self.assertEqual(next(row['value'] for row in results.rows if row['feature']=='turn_heading_excursion'),372)

    def test_raw_turn_prefix_recovery_preserves_calibration_clock_and_unsigned_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw_path = root / 'rawData/turn.h5'
            raw_path.parent.mkdir()
            times = np.arange(241) / 30
            yaw = np.clip(times - 1, 0, 6) * 50
            quaternions = Rotation.from_euler('z', yaw, degrees=True).as_quat()[:, [3, 0, 1, 2]]
            absolute = (1762370559000000 + np.rint(times * 1e6)).astype(np.uint64)
            acc = np.tile([0., 0, GRAVITY], (len(times), 1))
            gyro = np.zeros_like(acc)
            gyro[(times > 1) & (times < 7), 2] = np.radians(50)
            with h5py.File(raw_path, 'w') as handle:
                handle['Sensors/6360/Time'] = absolute
                handle['Sensors/6360/Accelerometer'] = acc
                handle['Sensors/6360/Gyroscope'] = gyro
                handle['Processed/6360/Orientation'] = quaternions
            attrs = dict(R_body_from_sensor=np.eye(3), gyro_bias_rad_s=np.zeros(3), quiet_start_s=0, quiet_end_s=.5)
            values = dict(Accelerometer=acc[90:].copy(), Gyroscope=gyro[90:].copy(), Orientation=quaternions[90:].copy(), Angles=np.column_stack([np.zeros(len(yaw)), np.zeros(len(yaw)), yaw, np.zeros(len(yaw))])[90:])
            trial = dict(task='turn_360', clean_path=root/'cleanData/turn.h5', t=times[90:]-3, time_us=absolute[90:], video_t=times[90:]+1, attrs=dict(imu_rate=1), sensors={'6360': dict(values=values, attrs=attrs, valid=np.ones(151, bool))}, valid=np.ones(151, bool))
            recovered = recover_turn_prefix(trial)
            self.assertEqual(recovered['t'][0], -3)
            self.assertEqual(recovered['raw_prefix_recovery']['recovered_s'], 3)
            np.testing.assert_allclose(recovered['video_t'], times+1, atol=1e-6)
            np.testing.assert_array_equal(recovered['time_us'], absolute)
            for name, original in values.items():
                np.testing.assert_array_equal(recovered['sensors']['6360']['values'][name][90:], original)
            values['Angles'][0, 2] += 10
            with self.assertRaisesRegex(ValueError, 'calibration does not reproduce'):
                recover_turn_prefix(trial)

    def test_truncated_turn_keeps_observations_separate_from_full_turn_features(self):
        times = np.arange(121) / 30
        values = dict(Angles=np.column_stack([np.zeros(len(times)),np.zeros(len(times)),times*80,np.zeros(len(times))]))
        trial = dict(subject='Sub999', task='turn_360', condition='', clean_path=Path('synthetic'), path=Path('synthetic'), t=times, fs=30, valid=np.ones(len(times),bool), sensors={'6360': dict(values=values, valid=np.ones(len(times),bool))}, alignment={})
        turn = dict(start=0,end=len(times),direction='right',angle_deg=320,hesitations=[],flags=['boundary_truncated'])
        results = Features(trial,dict(quality=[],turns=[turn]))
        with patch('extract_imu_features.turning_contacts',return_value=[]):
            analyze_turns(results)
        self.assertIsNone(next(row['value'] for row in results.rows if row['feature']=='turn_duration'))
        self.assertIsNone(next(row['value'] for row in results.rows if row['feature']=='turn_step_count'))
        self.assertEqual(next(row['value'] for row in results.rows if row['feature']=='partial_turn_observed_angle'),320)

    def clean_sway(self, path):
        times = np.arange(0, 12, 1 / 128)
        with h5py.File(path, 'w') as handle:
            handle.attrs.update(subject='Sub997', task='sway', condition='eyes_closed', status='valid')
            handle['t'] = times
            handle['Time'] = np.round(times * 1e6).astype(np.int64)
            sensor = handle.create_group('Sensors/6360')
            sensor['Accelerometer'] = np.column_stack([0.05 * np.sin(2 * np.pi * times), np.zeros(len(times)), np.full(len(times), GRAVITY)])
            sensor['Gyroscope'] = np.zeros((len(times), 3))
            sensor['Angles'] = np.zeros((len(times), 4))
            sensor['Orientation'] = np.tile([1., 0, 0, 0], (len(times), 1))

    def test_clean_sway_cli_keeps_native_measurements_without_video(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'inputs/Sub997/imu/cleanData/recording_Sway.h5'
            path.parent.mkdir(parents=True)
            self.clean_sway(path)
            before = sha256(path)
            command = [sys.executable, str(Path(__file__).with_name('extract_imu_features.py')), '--data-root', str(root / 'inputs'), '--output', str(root / 'outputs'), '--tasks', 'sway', '--no-clinical']
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            run = next((root / 'outputs').glob('run_*'))
            manifest = json.loads((run / 'run.json').read_text())
            self.assertEqual(manifest['source_stage'], 'clean')
            with (run / 'features.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            rms = next(row for row in rows if row['feature'] == 'sway_acceleration_rms_horizontal')
            self.assertAlmostEqual(float(rms['value']), 0.05 / np.sqrt(2), delta=0.001)
            self.assertGreater(float(rms['end_s']), 11.9)
            self.assertEqual(rms['analysis_scope'], 'native_imu_only')
            events = next(run.glob('Sub997/*/events.csv'))
            with events.open() as handle:
                self.assertTrue(all(row['video_time_s'] == '' for row in csv.DictReader(handle)))
            self.assertEqual(sha256(path), before)

    def test_condition_review_preserves_the_recorded_label_and_rejects_stale_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'recording_Sway.h5'
            self.clean_sway(path)
            review = dict(source_sha256=sha256(path), recorded_condition='eyes_closed', status='unresolved')
            trial = load_trial(path, review)
            result = Features(trial, dict(quality=trial['quality'])).add('sway_acceleration_rms_horizontal', 0.1)
            self.assertEqual(result['status'], 'imu_estimate_condition_unresolved')
            self.assertEqual(result['condition'], 'unknown')
            self.assertEqual(result['recorded_condition'], 'eyes_closed')
            corrected = load_trial(path, review | dict(status='corrected', condition='eyes_open', evidence=['reviewed video and source identity']))
            self.assertEqual(corrected['condition'], 'eyes_open')
            self.assertEqual(corrected['recorded_condition'], 'eyes_closed')
            with self.assertRaises(ValueError):
                load_trial(path, review | dict(source_sha256='stale'))
            with self.assertRaises(ValueError):
                process_trial(path, root / 'out', {}, dict(source_audit=dict(native_eligible=False, clean_sha256=sha256(path))))

    def test_sway_quality_uses_lumbar_flags_and_retains_other_sensor_warnings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'recording_Sway.h5'
            self.clean_sway(path)
            with h5py.File(path, 'a') as handle:
                handle.create_group('Sensors/6306').attrs['quiet_ok'] = False
            trial = load_trial(path)
            self.assertNotIn('6306:quiet_ok=false', trial['quality'])
            self.assertIn('6306:quiet_ok=false', trial['sensor_quality'])
            with h5py.File(path, 'a') as handle:
                handle['Sensors/6360'].attrs['quiet_ok'] = False
            self.assertIn('6360:quiet_ok=false', load_trial(path)['quality'])

    def test_rotation_removes_gravity_even_with_rotated_sensor_axes(self):
        rotation = Rotation.from_euler('xyz', [[30, -40, 80], [-20, 15, -45]], degrees=True)
        expected = np.array([[1., 2, 0.5], [0.1, -0.2, -0.3]])
        measured = rotation.inv().apply(expected + [0, 0, GRAVITY])
        quaternion = rotation.as_quat()[:, [3, 0, 1, 2]]
        np.testing.assert_allclose(world_acceleration(measured, quaternion), expected, atol=1e-12)

    def test_stride_integration_recovers_known_distance_despite_constant_bias(self):
        times = np.linspace(0, 1, 1001)
        acceleration = np.zeros((len(times), 3))
        acceleration[:, 0] = 0.5 * np.pi ** 2 * np.cos(np.pi * times)
        acceleration += [0.1, -0.15, 0.2]
        position, velocity, correction = integrate_stride(times, acceleration)
        np.testing.assert_allclose(position[-1], [1, 0, 0], atol=2e-6)
        np.testing.assert_allclose(velocity[[0, -1]], 0, atol=1e-12)
        np.testing.assert_allclose(correction, [0.1, -0.15, 0.2], atol=1e-12)

    def test_stationary_anchor_strides_recover_known_walking_distance(self):
        trial, phase = walking_fixture()
        strides, _ = foot_strides(trial, phase)
        self.assertGreaterEqual(len(strides), 12)
        self.assertAlmostEqual(np.median([row['length_m'] for row in strides]), 1.2, delta=0.04)
        self.assertAlmostEqual(np.median([row['speed_m_s'] for row in strides]), 1.2, delta=0.08)

    def test_foot_integration_never_crosses_a_native_gap_or_invalid_sample(self):
        trial, phase = walking_fixture()
        trial['t'][512:] += 2
        trial['valid'][256:272] = False
        strides, _ = foot_strides(trial, phase)
        self.assertTrue(strides)
        self.assertTrue(all(not (row['start_index'] < 512 <= row['end_index']) for row in strides))
        self.assertTrue(all(not (row['start_index'] < 272 and row['end_index'] >= 256) for row in strides))

    def test_distance_averages_feet_and_requires_full_six_minute_coverage(self):
        times = np.arange(0, 360, 0.01)
        trial = dict(t=times, fs=100, valid=np.ones(len(times), bool))
        phase = dict(lanes={'task': np.full(len(times), 'straight_walking')})
        strides = [dict(side=side, start_s=float(i), end_s=float(i + 1), start_index=i * 100, end_index=(i + 1) * 100, length_m=1.) for side in ['left', 'right'] for i in range(359)]
        summary = distance_summary(trial, strides, phase, 0, 360)
        self.assertEqual(summary['distance_m'], 359)
        self.assertTrue(summary['full_window'])
        trial['valid'][1000] = False
        trial['valid'][2000] = False
        trial['valid'][3000] = False
        self.assertFalse(distance_summary(trial, strides, phase, 0, 360)['full_window'])
        trial['t'] = times[:9000]
        trial['valid'] = trial['valid'][:9000]
        phase['lanes']['task'] = phase['lanes']['task'][:9000]
        partial = [row for row in strides if row['end_s'] <= 89]
        self.assertFalse(distance_summary(trial, partial, phase, 0, 360)['full_window'])

    def test_missing_spatial_strides_do_not_become_a_full_distance(self):
        times = np.arange(0, 60, 0.01)
        trial = dict(t=times, fs=100, valid=np.ones(len(times), bool))
        phase = dict(lanes={'task': np.full(len(times), 'straight_walking')})
        strides = [dict(side=side, start_s=0., end_s=1., start_index=0, end_index=100, length_m=1.) for side in ['left', 'right']]
        summary = distance_summary(trial, strides, phase, 0, 60)
        self.assertFalse(summary['full_window'])
        self.assertAlmostEqual(summary['left_motion_coverage'], 1 / 60)
        self.assertEqual(summary['distance_m'], 1)

    def test_sway_rms_jerk_and_frequency_match_analytic_sinusoid(self):
        fs, duration, amplitude = 128, 30, 0.05
        times = np.arange(0, duration, 1 / fs)
        values = np.column_stack([amplitude * np.sin(2 * np.pi * times), 0.5 * amplitude * np.cos(2 * np.pi * times), np.zeros(len(times))])
        metrics = {name: value for name, value, unit in sway_features(times, values, fs)}
        self.assertAlmostEqual(metrics['sway_acceleration_rms_AP'], amplitude / np.sqrt(2), delta=0.0005)
        self.assertAlmostEqual(metrics['sway_acceleration_rms_ML'], amplitude / (2 * np.sqrt(2)), delta=0.0005)
        self.assertAlmostEqual(metrics['sway_median_frequency_AP'], 1, delta=0.04)
        self.assertAlmostEqual(metrics['sway_centroidal_frequency_AP'], 1, delta=0.04)
        expected = 0.25 * duration * 1.25 * amplitude ** 2 * (2 * np.pi) ** 2
        self.assertAlmostEqual(metrics['sway_jerk_cost'], expected, delta=expected * 0.03)

    def test_constant_sway_has_zero_rms_and_no_invented_frequency(self):
        times = np.arange(0, 15, 1 / 128)
        metrics = dict((name, value) for name, value, unit in sway_features(times, np.zeros((len(times), 3)), 128))
        self.assertEqual(metrics['sway_acceleration_rms_horizontal'], 0)
        self.assertEqual(metrics['sway_jerk_cost'], 0)
        self.assertNotIn('sway_centroidal_frequency_AP', metrics)

    def test_harmonic_ratios_use_the_direction_specific_even_odd_convention(self):
        times = np.arange(200) / 200
        ap = np.sin(4 * np.pi * times) + 0.5 * np.sin(2 * np.pi * times)
        ml = np.sin(2 * np.pi * times) + 0.5 * np.sin(4 * np.pi * times)
        self.assertAlmostEqual(harmonic_ratio(times, ap, 0, 1, 'AP'), 2, places=10)
        self.assertAlmostEqual(harmonic_ratio(times, ml, 0, 1, 'ML'), 2, places=10)

    def test_temporal_reference_has_two_double_support_intervals_per_stride(self):
        times = np.arange(0, 2.01, 0.01)
        left = np.where((times % 1) < 0.6, 'stance', 'swing')
        right = np.where(((times - 0.5) % 1) < 0.6, 'stance', 'swing')
        trial = dict(t=times, fs=100)
        for method in ['shank', 'shank_foot', 'foot_baseline']:
            phase = dict(gait_method=method, lanes={'task': np.full(len(times), 'straight_walking'), f'left_{method}': left, f'right_{method}': right}, events=[], cycles=[dict(eligible=True, side='left', ic=0, tc=60, next_ic=100)])
            observations = temporal_features(trial, phase)
            values = {row['feature']: row['value'] for row in observations}
            self.assertAlmostEqual(values['stride_time'], 1)
            self.assertAlmostEqual(values['stance_time'], 0.6)
            self.assertAlmostEqual(values['swing_time'], 0.4)
            self.assertAlmostEqual(values['double_support_time'], 0.2, delta=0.011)
            self.assertAlmostEqual(values['double_support_percent'], 20, delta=1.1)

    def test_single_observation_has_no_variability_or_missing_zero_substitution(self):
        trial = dict(subject='Sub999', task='walk', condition='', alignment={}, clean_path=Path('trial.h5'), path=Path('aligned.h5'), valid=np.ones(4, bool))
        rows = Features(trial, dict(quality=[]))
        one = rows.summary('stride_length', [1.2], 'm', include_cv=True)
        self.assertIsNone(one['sample_sd'])
        self.assertIsNone(one['cv_percent'])
        self.assertEqual(rows.add('zero', 0)['value'], 0)
        missing = rows.add('not_measured')
        self.assertIsNone(missing['value'])
        self.assertEqual(missing['status'], 'unavailable')

    def test_clinical_units_and_review_flags_are_required(self):
        field = dict(value='1.33 cm', status='recorded', needs_review=False)
        self.assertEqual(numeric_measurement(field, 'cm', (0, 20))[0], 1.33)
        self.assertIsNone(numeric_measurement(field | dict(value='1.33'), 'cm', (0, 20))[0])
        self.assertIsNone(numeric_measurement(field | dict(needs_review=True), 'cm', (0, 20))[0])
        self.assertIsNone(numeric_measurement(field | dict(value='1.33 or 1.55 cm'), 'cm', (0, 20))[0])

    def test_clinical_hashes_identity_and_recorded_frailty(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            review = root / 'csv_files/review/Subject03'
            review.mkdir(parents=True)
            (root / 'Subject03.pdf').write_bytes(b'test-source')
            (root / 'csv_files/Subject03.csv').write_text('field_label,value\nMuscle thickness,1.33 cm\n')
            fields = [dict(field=name, value=value, status='recorded', needs_review=False, page=1) for name, value in [('subject_number', '3'), ('muscle_thickness', '1.33 cm'), ('fried_score', ''), ('cfs_summary_score', '3'), ('cfs_scale_selected', '3')]]
            data = dict(source_sha256=sha256(root / 'Subject03.pdf'), review_complete=True, reviewed_pages=[1], page_count=1, fields=fields)
            transcription = review / 'transcription.json'
            transcription.write_text(json.dumps(data))
            receipt = dict(source_sha256=data['source_sha256'], transcription_sha256=sha256(transcription), csv_sha256=sha256(root / 'csv_files/Subject03.csv'))
            (review / 'export.json').write_text(json.dumps(receipt))
            rows, provenance = read_clinical('Sub003', root)
            values = {row['feature']: row for row in rows}
            self.assertEqual(values['Muscle thickness']['value'], 1.33)
            self.assertEqual(values['Muscle thickness']['modality'], 'clinical_record')
            self.assertIsNone(values['Fried frailty phenotype score']['value'])
            self.assertEqual(values['Clinical Frailty Scale score']['value'], 3)
            self.assertIn('source_hashes', provenance)
            transcription.write_text(transcription.read_text() + '\n')
            with self.assertRaises(ValueError):
                read_clinical('Sub003', root)

    def test_cli_exports_native_sway_and_reports_subjects_without_aligned_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'inputs/Sub997/imu/alignedData/sway_open'
            folder.mkdir(parents=True)
            (root / 'inputs/Sub998').mkdir()
            path = folder / 'imu_aligned_estimated.h5'
            times = np.arange(0, 12, 1 / 128)
            with h5py.File(path, 'w') as handle:
                handle.attrs['alignment_metadata'] = json.dumps(dict(subject='Sub997', task='sway', condition='eyes_open', id='test_sway', status='valid'))
                handle.attrs.update(imu_source=str(root / 'missing-clean.h5'), cut_elapsed_s=3.)
                handle['Native/u'] = times + 3
                handle['Native/timestamps'] = times + 8
                handle['Native/Time'] = np.round(times * 1e6).astype(np.int64)
                handle['Native/source_sample_index'] = np.arange(len(times))
                handle['Native/valid'] = np.ones(len(times), bool)
                sensor = handle.create_group('Native/Sensors/6360')
                acc = np.zeros((len(times), 3))
                acc[:, 0] = 0.05 * np.sin(2 * np.pi * times)
                acc[:, 2] = GRAVITY
                sensor['Accelerometer'] = acc
                sensor['Gyroscope'] = np.zeros_like(acc)
                sensor['Angles'] = np.zeros((len(times), 4))
                sensor['Orientation'] = np.tile([1., 0, 0, 0], (len(times), 1))
                sensor['valid'] = np.ones(len(times), bool)
            before = sha256(path)
            command = [sys.executable, str(Path(__file__).with_name('extract_imu_features.py')), '--data-root', str(root / 'inputs'), '--output', str(root / 'outputs'), '--stage', 'aligned', '--no-clinical']
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            run = next((root / 'outputs').glob('run_*'))
            with (run / 'features.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(any(row['feature'] == 'sway_acceleration_rms_horizontal' and row['modality'] == 'imu' for row in rows))
            manifest = json.loads((run / 'run.json').read_text())
            self.assertTrue(any(row['subject'] == 'Sub998' and row['status'] == 'skipped_no_aligned_input' for row in manifest['summary']))
            self.assertEqual(sha256(path), before)


if __name__ == '__main__':
    unittest.main()
