"""Check short visible swings, evidence rejection and preservation of existing values."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from extract_movement_features import Results, analyze_clearance_proxy, read_catalog
from feature_math import temporal_observations, walking_events
from refresh_toe_proxy import publish_subject, stage_subject
from run_paired_features import FIELDS, read_csv, write_csv, write_workbook
from toe_proxy import short_bout_swings, toe_excursions


def walking_clip(duration=2.2):
    times = np.arange(0, duration, 1 / 30)
    names = ['left_hip', 'right_hip', 'left_heel', 'right_heel', 'left_big_toe', 'right_big_toe']
    points = np.zeros((len(times), len(names), 2))
    points[:, :, 0] = 100 * times[:, None]
    points[:, :, 1] = 240
    points[:, :2, 1] = 100
    phase = 2 * np.pi * (times + .2)
    points[:, [2, 4], 0] += 25 * np.cos(phase)[:, None]
    points[:, [3, 5], 0] -= 25 * np.cos(phase)[:, None]
    points[:, 4, 1] += 10 * np.sin(phase)
    points[:, 5, 1] -= 10 * np.sin(phase)
    return dict(task='walking', channel='ch1', points=points, times=times, ids=np.ones(len(times), int), names=names, lookup={name: i for i, name in enumerate(names)}, interpolated=np.zeros(points.shape[:2], bool), folder=Path('synthetic'), metadata=dict(source_video='synthetic.mp4'))


class ToeProxyTests(unittest.TestCase):
    def test_short_bout_recovery_does_not_change_default_gait_detection(self):
        clip = walking_clip()
        args = [clip[key] for key in ['points', 'times', 'ids', 'names']]
        self.assertEqual(walking_events(*args), ([], []))
        complete, isolated = short_bout_swings(*args)
        self.assertEqual({row['side'] for row in complete}, {'left', 'right'})
        self.assertTrue(isolated)
        self.assertEqual(short_bout_swings(*args, intervals=[[3, 4]]), ([], []))

    def test_isolated_swing_requires_observed_contacts_and_forward_toe_motion(self):
        clip = walking_clip(1.3)
        args = [clip[key] for key in ['points', 'times', 'ids', 'names']]
        complete, isolated = short_bout_swings(*args)
        self.assertEqual(complete, [])
        swing, = isolated
        self.assertAlmostEqual(swing['start_s'], .3)
        self.assertAlmostEqual(swing['end_s'], .8)
        clip['points'][:, 4] = clip['points'][0, 4]
        self.assertEqual(short_bout_swings(*args), ([], []))

    def test_stationary_pose_is_not_a_walking_swing(self):
        clip = walking_clip(8)
        clip['points'][:] = clip['points'][0]
        self.assertEqual(short_bout_swings(*[clip[key] for key in ['points', 'times', 'ids', 'names']]), ([], []))

    def test_mid_swing_range_and_missing_samples(self):
        times = np.arange(31) / 30
        toe = np.column_stack([times, 10 * times])
        ids, interpolated = np.ones(31, int), np.zeros(31, bool)
        swing = dict(side='left', start_s=0, end_s=1, bout=0, frame=30)
        row, = toe_excursions(toe, times, ids, interpolated, [swing])
        self.assertTrue(row['accepted'])
        self.assertAlmostEqual(row['value'], 10 * (22 - 8) / 30)
        short = dict(swing, end_s=.1, frame=3)
        rejected, = toe_excursions(toe, times, ids, interpolated, [short])
        self.assertEqual(rejected['rejection_reason'], 'fewer_than_three_finite_mid_swing_samples')
        toe[15] = np.nan
        row, = toe_excursions(toe, times, ids, interpolated, [swing])
        self.assertFalse(row['accepted'])
        self.assertEqual(row['rejection_reason'], 'missing_mid_swing_toe_samples')
        self.assertIsNone(row['value'])

    def test_no_excursion_across_identity_switches_or_timestamp_gaps(self):
        times = np.arange(31) / 30
        toe = np.column_stack([times, times])
        ids = np.ones(31, int)
        swing = dict(side='left', start_s=0, end_s=1, bout=0, frame=30)
        for change in ['identity', 'time']:
            selected_times, selected_ids = times.copy(), ids.copy()
            if change == 'identity':
                selected_ids[15:] = 2
            else:
                selected_times[15:] += .1
                swing['end_s'] = selected_times[-1]
            row, = toe_excursions(toe, selected_times, selected_ids, np.zeros(31, bool), [swing])
            self.assertEqual(row['rejection_reason'], 'identity_or_timestamp_gap')

    def test_existing_swings_take_priority_and_supplied_annotations_are_honored(self):
        clip = walking_clip(8)
        events, _ = walking_events(*[clip[key] for key in ['points', 'times', 'ids', 'names']])
        observations = temporal_observations(events)
        catalog = read_catalog(Path(__file__).resolve().parents[1] / 'movement_feature.md')
        with TemporaryDirectory() as directory:
            results = Results('Sub999', catalog, Path(directory))
            with patch('extract_movement_features.short_bout_swings', side_effect=AssertionError('Unnecessary recovery')):
                analyze_clearance_proxy(results, clip, observations)
            for row in results.rows:
                values = []
                for swing in [item for item in observations if item['measure'] == 'swing time' and item['side'] == row['side']]:
                    selected = (clip['times'] >= swing['start_s'] + .25 * swing['value']) & (clip['times'] <= swing['start_s'] + .75 * swing['value'])
                    values.append(np.ptp(clip['points'][selected, clip['lookup'][row['side'] + '_big_toe'], 1]))
                self.assertEqual(row['value'], np.mean(values))
                self.assertEqual(row['n'], len(values))
            results = Results('Sub999', catalog, Path(directory))
            with patch('extract_movement_features.short_bout_swings', side_effect=AssertionError('Annotations must take priority')):
                analyze_clearance_proxy(results, clip, [], dict(events=[]))
            self.assertTrue(all(row['status'] == 'unavailable' and row['n'] == 0 for row in results.rows))

    def test_refresh_preserves_other_features_and_backs_up_published_tables(self):
        clip = walking_clip()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            target, staged = root / 'Sub999', root / 'staged'
            (target / 'video/details').mkdir(parents=True)
            source = root / 'pose/ch1/walking'
            source.mkdir(parents=True)
            for name in ['pose_clean.h5', 'metadata.json', 'qc.json']:
                (source / name).write_text('{}')
            clip['folder'] = source
            clip['metadata'].update(subject='Sub999', task='walking', channel='ch1')
            item = dict(clip='ch1/walking', pose=str(source / 'pose_clean.h5'), measurement_config={})
            (target / 'video/manifest.json').write_text(json.dumps(dict(inputs=[item], rows=1)))
            (target / 'manifest.json').write_text(json.dumps(dict(feature_rows=1, native_imu_trials=['retained'])))
            imu = dict(subject='Sub999', modality='imu', feature='stride_time', value='1.23', record_id='imu:original')
            write_csv(target / 'features.csv', [imu], FIELDS)
            write_workbook(target / 'features.xlsx', [imu])
            write_csv(target / 'video/08_foot_clearance_and_placement.csv', [], ['metric', 'measure'])
            write_csv(target / 'keyframe_sources.csv', [dict(modality='imu', path='imu/events.csv')])
            before = (target / 'features.csv').read_bytes()
            with patch('refresh_toe_proxy.load_clip', return_value=clip):
                result = stage_subject(dict(target=str(target), staged=str(staged)))
            self.assertEqual(result['recovered'], 2)
            proxy = [row for row in read_csv(staged / 'features.csv') if row['modality'] == 'video_pose']
            self.assertTrue(all(row['frame_example'] == '' for row in proxy))
            self.assertEqual(next(row for row in read_csv(staged / 'features.csv') if row['modality'] == 'imu'), read_csv(target / 'features.csv')[0])
            backup = root / 'backup'
            publish_subject(target, staged, backup, 'today', {})
            self.assertEqual((backup / 'features.csv').read_bytes(), before)
            self.assertEqual(json.loads((target / 'manifest.json').read_text())['native_imu_trials'], ['retained'])
            self.assertEqual(len(read_csv(target / 'features.csv')), 3)
            self.assertTrue((target / 'video/details/ch1_walking_toe_excursions.csv').is_file())
            self.assertTrue((target / 'toe_proxy_audit.csv').is_file())
            publish_subject(target, staged, backup, 'later', {})
            self.assertEqual((backup / 'features.csv').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
