"""Independent motion/work references and missing-input boundaries for power."""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from clinical_features import numeric_measurement
from extract_imu_features import Features, analyze_transitions
from extract_movement_features import Results, analyze_muscle_power, read_catalog
from muscle_features import chair_height, five_rise_power, measurement_config, merge_anthropometry, video_five_rise_interval, video_rise_power
from run_paired_features import normalize, write_workbook


def power_config():
    return dict(body_height_m=1.7, body_mass_kg=70, chair_height_m=0.45, sts_protocol=dict(reviewed=True, fastest=True, arm_assistance=False))


def video_fixture():
    times = np.arange(0, 5, 1 / 60)
    progress = np.clip((times - 1.5) / 2, 0, 1)
    displacement = 0.4 * (10 * progress ** 3 - 15 * progress ** 4 + 6 * progress ** 5)
    names = ['nose', 'left_shoulder', 'right_shoulder', 'left_hip', 'right_hip']
    points = np.zeros((len(times), len(names), 2))
    points[:, :, 0] = 200
    points[:, :, 1] = 500 - displacement[:, None] / 0.002
    clip = dict(times=times, ids=np.ones(len(times), int), points=points, names=names, lookup={name: i for i, name in enumerate(names)}, task='sit_to_stand', channel='ch1', folder=Path('synthetic'), metadata=dict(source_video='synthetic.mp4'), interpolated=np.zeros((len(times), len(names)), bool))
    config = power_config() | dict(video_power=dict(reviewed=True, sagittal_view=True, same_depth_approximation=True, metres_per_pixel=0.002, up_direction_image=[0, -1], com_model='pelvis_proxy'))
    rise = dict(start_s=0.5, end_s=4.5, seat_off_s=1.5, standing_s=3.5, reviewed=True)
    return clip, config, rise


class MuscleFeatureTests(unittest.TestCase):
    def test_timing_power_matches_work_per_concentric_time_and_mass_cancels(self):
        config = power_config()
        result, _ = five_rise_power(10, config)
        work = 0.9 * 70 * 9.80665 * 0.4
        self.assertAlmostEqual(result['power'], work / 1)
        doubled, _ = five_rise_power(10, config | dict(body_mass_kg=140))
        self.assertAlmostEqual(doubled['power'], 2 * result['power'])
        self.assertAlmostEqual(doubled['relative_power'], result['relative_power'])
        del config['body_mass_kg']
        relative, _ = five_rise_power(10, config)
        self.assertIsNone(relative['power'])
        self.assertAlmostEqual(relative['relative_power'], work / 70)

    def test_timing_power_requires_complete_time_chair_and_confirmed_protocol(self):
        config = power_config()
        for key in ('body_height_m', 'chair_height_m', 'sts_protocol'):
            missing = {name: value for name, value in config.items() if name != key}
            self.assertIsNone(five_rise_power(10, missing)[0])
        for duration in (None, 0, np.nan):
            self.assertIsNone(five_rise_power(duration, config)[0])
        self.assertIsNone(five_rise_power(10, config | dict(chair_height_m=0.9))[0])
        self.assertIsNone(five_rise_power(10, config | dict(sts_protocol=dict(reviewed=True, fastest=True, arm_assistance=True)))[0])
        with self.assertRaises(ValueError):
            five_rise_power(10, config | dict(body_mass_kg=True))

    def test_video_chair_height_and_sensitivity_preserve_estimated_input(self):
        config = power_config()
        del config['chair_height_m']
        config['chair_height_video'] = dict(reviewed=True, same_depth_approximation=True, source_video='synthetic.mp4', standing_height_px=850, seat_to_floor_px=225, sensitivity_fraction=0.1)
        seat, note = chair_height(config)
        self.assertAlmostEqual(seat, 0.45)
        self.assertIn('Video-estimated', note)
        result, note = five_rise_power(10, config)
        self.assertLess(result['power_lower'], result['power'])
        self.assertGreater(result['power_upper'], result['power'])
        self.assertAlmostEqual(result['power_upper'] - result['power'], 0.9 * 70 * 9.80665 * 0.045)
        self.assertIn('not confidence', note)
        config['chair_height_video']['reviewed'] = False
        self.assertIsNone(chair_height(config)[0])

    def test_config_overrides_remain_subject_and_trial_specific(self):
        config = dict(defaults=dict(chair_height_m=0.4), Sub001=dict(chair_height_m=0.45, trials=dict(a=dict(chair_height_m=0.5))))
        self.assertEqual(measurement_config(config, 'Sub001', 'trials', 'a')['chair_height_m'], 0.5)
        self.assertEqual(measurement_config(config, 'Sub001', 'trials', 'b')['chair_height_m'], 0.45)
        self.assertEqual(measurement_config(config, 'Sub002', 'trials', 'a')['chair_height_m'], 0.4)
        explicit = merge_anthropometry(dict(body_mass_kg=80), dict(body_mass_kg=70, body_mass_source='clinical', body_height_m=1.7))
        self.assertEqual(explicit['body_mass_kg'], 80)
        self.assertNotIn('body_mass_source', explicit)
        self.assertEqual(explicit['body_height_m'], 1.7)

    def test_video_power_recovers_known_smooth_motion_and_is_rotation_invariant(self):
        clip, config, rise = video_fixture()
        data, reason = video_rise_power(clip, rise, config)
        self.assertIsNotNone(data, reason)
        progress = np.linspace(0, 1, 10001)
        velocity = 0.4 / 2 * (30 * progress ** 2 - 60 * progress ** 3 + 30 * progress ** 4)
        acceleration = 0.4 / 4 * (60 * progress - 180 * progress ** 2 + 120 * progress ** 3)
        reference = np.max(70 * (acceleration + 9.80665) * velocity)
        self.assertAlmostEqual(data['peak_power'], reference, delta=1.5)
        self.assertAlmostEqual(data['peak_velocity'], 0.375, delta=0.003)
        rotation = np.array([[0.6, -0.8], [0.8, 0.6]])
        clip['points'] = clip['points'] @ rotation.T
        config['video_power']['up_direction_image'] = (rotation @ np.array([0., -1.])).tolist()
        rotated, _ = video_rise_power(clip, rise, config)
        self.assertAlmostEqual(rotated['peak_power'], data['peak_power'])

    def test_video_power_never_crosses_missing_landmarks_ids_or_time_gaps(self):
        for failure in ('missing', 'id', 'time'):
            clip, config, rise = video_fixture()
            if failure == 'missing':
                clip['points'][150, 3] = np.nan
            elif failure == 'id':
                clip['ids'][150:] = 2
            else:
                clip['times'][150:] += 0.05
            self.assertIsNone(video_rise_power(clip, rise, config)[0], failure)
        clip, config, rise = video_fixture()
        self.assertIsNone(video_rise_power(clip, rise | dict(reviewed=False), config)[0])
        config['video_power']['sagittal_view'] = False
        self.assertIsNone(video_rise_power(clip, rise, config)[0])

    def test_video_five_rise_time_needs_one_continuous_interval_or_reviewed_count(self):
        clip, config, rise = video_fixture()
        rises = [dict(start_frame=a, end_frame=a + 10, posture_verified=True) for a in [10, 50, 90, 130, 170]]
        interval, _ = video_five_rise_interval(clip, rises, {})
        self.assertAlmostEqual(interval['duration_s'], 170 / 60)
        self.assertIsNone(video_five_rise_interval(clip, rises[:4], {})[0])
        self.assertIsNone(video_five_rise_interval(clip, rises + [rises[-1]], {})[0])
        self.assertIsNone(video_five_rise_interval(clip, [rises[0] | dict(posture_verified=False), *rises[1:]], {})[0])
        clip['ids'][100:] = 2
        self.assertIsNone(video_five_rise_interval(clip, rises, {})[0])
        reviewed = dict(five_rise_interval=dict(reviewed=True, rise_count=5, start_s=0.5, end_s=4))
        self.assertAlmostEqual(video_five_rise_interval(clip, [], reviewed)[0]['duration_s'], 3.5)

    def test_imu_transfer_extraction_exports_timing_power_and_leaves_incomplete_blank(self):
        times = np.arange(0, 15, 1 / 128)
        values = dict(Angles=np.zeros((len(times), 4)), Gyroscope=np.zeros((len(times), 3)))
        trial = dict(t=times, fs=128, valid=np.ones(len(times), bool), sensors={'6360': dict(values=values)}, subject='Sub998', task='sit_to_stand', condition='unknown', alignment={}, path=Path('synthetic.h5'), clean_path=Path('synthetic.h5'))
        transitions = [dict(phase='rising', start=int(start * 128), end=int((start + 1) * 128), complete=True, flags=[]) for start in (1, 3, 5, 7, 9)]
        phase = dict(transitions=transitions, lanes=dict(task=np.full(len(times), 'sit_to_stand')), quality=[])
        from unittest.mock import patch
        with patch('extract_imu_features.analyze_rise_kinematics'):
            results = Features(trial, phase)
            analyze_transitions(results, power_config())
            row = next(row for row in results.rows if row['feature'] == 'sit_to_stand_mean_concentric_power')
            self.assertAlmostEqual(row['value'], 0.9 * 70 * 9.80665 * 0.4 / 0.9)
            self.assertEqual((row['start_s'], row['end_s']), (1, 10))
            phase['transitions'] = transitions[:4]
            results = Features(trial, phase)
            analyze_transitions(results, power_config())
            self.assertIsNone(next(row['value'] for row in results.rows if row['feature'] == 'sit_to_stand_mean_concentric_power'))
            phase['transitions'] = transitions
            trial['valid'][256] = False
            results = Features(trial, phase)
            analyze_transitions(results, power_config())
            self.assertIsNone(next(row['value'] for row in results.rows if row['feature'] == 'sit_to_stand_mean_concentric_power'))

    def test_video_export_and_paired_workbook_retain_power_and_sensitivity(self):
        clip, config, rise = video_fixture()
        del config['chair_height_m']
        config['chair_height_video'] = dict(reviewed=True, same_depth_approximation=True, source_video='synthetic.mp4', standing_height_px=850, seat_to_floor_px=225, sensitivity_fraction=0.1)
        config['reviewed_rises'] = [rise]
        config['five_rise_interval'] = dict(reviewed=True, rise_count=5, start_s=0.5, end_s=4.5)
        catalog = read_catalog(Path(__file__).resolve().parents[1] / 'movement_feature.md')
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            results = Results('Sub998', catalog, output)
            analyze_muscle_power(results, clip, config, [])
            row = next(row for row in results.rows if row['metric'] == 'Timing-based sit-to-stand mean power')
            self.assertGreater(row['value'], 0)
            normalized = normalize(row, 'video_pose', output / '19_features.csv', output, 1)
            self.assertEqual(normalized['feature'], row['metric'])
            self.assertLess(normalized['sensitivity_lower'], normalized['value'])
            self.assertGreater(normalized['sensitivity_upper'], normalized['value'])
            write_workbook(output / 'features.xlsx', [normalized])
            from openpyxl import load_workbook
            workbook = load_workbook(output / 'features.xlsx')
            self.assertEqual(workbook.sheetnames, ['video', 'imu'])
            self.assertAlmostEqual(workbook['video']['B2'].value, row['value'])
            header = [cell.value for cell in workbook['video'][1]]
            self.assertAlmostEqual(workbook['video'].cell(2, header.index('sensitivity_lower') + 1).value, row['sensitivity_lower'])
            with (output / 'details/ch1_sit_to_stand_power.csv').open() as handle:
                details = list(csv.DictReader(handle))
            self.assertGreater(len(details), 100)
            self.assertIn('relative_power_w_kg', details[0])

    def test_recorded_grip_keeps_its_source_scale(self):
        value, _ = numeric_measurement(dict(status='recorded', value='25.5'), 'source units', (0, 150))
        self.assertEqual(value, 25.5)
        self.assertIsNone(numeric_measurement(dict(status='recorded', value='25.5', needs_review=True), 'source units', (0, 150))[0])


if __name__ == '__main__':
    unittest.main()
