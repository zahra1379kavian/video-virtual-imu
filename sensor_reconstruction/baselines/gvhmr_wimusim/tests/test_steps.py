"""Regression checks for clocks, segment boundaries and reference eligibility."""

from fractions import Fraction
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import av
import numpy as np

from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.common import fall_group, sha256, subject_ids
from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.reference import comparisons, crop_trial, summarize, trim_audit, vendor_value
from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.snapshot import Snapshot
from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.synchronize import fit_clock, matched_segments
from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.video import cut_video, pts_us, recorder_clock
from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.turn_motion import fit_turn_projection


class ClockTests(unittest.TestCase):
    def test_turn_matches_integrated_gyro_without_known_camera_heading(self):
        imu_t = np.linspace(0, 18, 2305)
        yaw = 2 * np.pi * (1 / (1 + np.exp(-(imu_t - 5))) - 1 / (1 + np.exp(-(imu_t - 12))))
        video_t = np.cumsum(np.resize([.033, .034, .04], 450))
        true_offset = -.8
        angle = np.interp(video_t - true_offset, imu_t, yaw)
        width = .6 * np.cos(angle + .7) + .2
        result = fit_turn_projection(video_t, width, imu_t, yaw)
        self.assertEqual(result['status'], 'estimated')
        self.assertAlmostEqual(result['offset_s'], true_offset, delta=.025)

    def test_static_turn_projection_does_not_establish_a_clock(self):
        times = np.linspace(0, 15, 451)
        result = fit_turn_projection(times, np.ones(len(times)), times, times)
        self.assertEqual(result['status'], 'unresolved')

    def test_constant_turn_rate_cannot_determine_lag_and_camera_heading(self):
        times = np.linspace(0, 15, 451)
        result = fit_turn_projection(times, np.cos(times + .7), times, times)
        self.assertEqual(result['status'], 'unresolved')

    def test_dav_calendar_is_local_wall_time_not_utc(self):
        encoded = round(datetime(2026, 3, 10, 12, 30, 11, tzinfo=timezone.utc).timestamp() * 1e6)
        with tempfile.TemporaryDirectory() as folder, patch('reconstruct_sensors_by_camera.video.frame_at', return_value=(None, encoded, 'dhav')):
            clock = recorder_clock('source.dav', Path(folder) / 'clock')
        self.assertEqual(clock['recorder_origin_us'] - encoded, 7 * 3600 * 1_000_000)

    def anchor(self, seconds, task, offset=3612.5, rate=1.0001, clip=None):
        epoch = 1_700_000_000_000_000
        return dict(imu_us=epoch + round(seconds * 1e6), recorder_us=epoch + round((offset + rate * seconds) * 1e6), task=task, clip=clip or task)

    def test_one_hour_offset_and_drift_are_measured(self):
        result = fit_clock([self.anchor(0, 'turn_360'), self.anchor(180, 'sit_to_stand')])
        self.assertEqual(result['status'], 'estimated')
        self.assertAlmostEqual(result['offset_s'], 3612.5, places=6)
        self.assertAlmostEqual(result['rate'], 1.0001, places=8)
        self.assertFalse(result['independently_validated'])

    def test_one_task_cannot_authorize_recutting(self):
        self.assertEqual(fit_clock([self.anchor(0, 'sit_to_stand')])['status'], 'provisional')

    def test_conflicting_repeated_attempts_are_unresolved(self):
        anchors = [self.anchor(0, 'turn_360', offset=offset, rate=1) for offset in (5, 25)]
        anchors += [self.anchor(100, 'sit_to_stand', offset=offset, rate=1) for offset in (5, 25)]
        self.assertEqual(fit_clock(anchors)['status'], 'unresolved')

    def test_drift_limit_is_not_silently_relaxed(self):
        result = fit_clock([self.anchor(0, 'turn_360', rate=1.01), self.anchor(200, 'sit_to_stand', rate=1.01)])
        self.assertNotEqual(result['status'], 'estimated')

    def test_imu_segment_is_intersected_with_visible_walk(self):
        record = dict(subject='Sub001', session='day', trial='walk', task='walk', origin_us=100_000_000, end_us=460_000_000)
        source = dict(recorder_origin_us=50_000_000)
        clock = dict(epoch_us=100_000_000, offset_s=10, rate=1)
        evidence = dict(source_file='source.avi', source_start_s=55, source_end_s=500)
        rows = matched_segments(record, evidence, source, clock, [(0, 20), (30, 40)])
        self.assertEqual([(row['source_start_s'], row['source_end_s']) for row in rows], [(60, 75), (85, 95)])
        self.assertEqual(rows[0]['imu_start_us'], 100_000_000)
        self.assertEqual(rows[-1]['imu_end_us'], 135_000_000)
        self.assertFalse(rows[0]['complete_trial_in_segment'])

    def test_turn_cut_ignores_old_hand_trimmed_boundaries(self):
        record = dict(subject='Sub001', session='day', trial='turn', task='turn_360', origin_us=100_000_000, end_us=120_000_000)
        evidence = dict(source_file='source.avi', source_start_s=65, source_end_s=70)
        rows = matched_segments(record, evidence, dict(recorder_origin_us=50_000_000), dict(epoch_us=100_000_000, offset_s=10, rate=1), [])
        self.assertEqual((rows[0]['source_start_s'], rows[0]['source_end_s']), (60, 80))

    def test_walking_video_cannot_start_before_retained_imu_samples(self):
        record = dict(subject='Sub001', session='day', trial='walk', task='walk', origin_us=100_000_000, clean_start_us=103_000_000, end_us=120_000_000)
        evidence = dict(source_file='source.avi', source_start_s=60, source_end_s=90)
        rows = matched_segments(record, evidence, dict(recorder_origin_us=50_000_000), dict(epoch_us=100_000_000, offset_s=10, rate=1), [(0, 25)])
        self.assertEqual(rows[0]['imu_start_us'], 103_000_000)
        self.assertEqual(rows[0]['source_start_s'], 63)


class ReferenceTests(unittest.TestCase):
    def test_cli_participant_ids_use_the_same_format_as_the_snapshot(self):
        self.assertEqual(subject_ids(['3', 'Sub004', '003']), ['Sub003', 'Sub004'])
        self.assertIsNone(subject_ids(['all']))

    def test_baseline_falls_define_group(self):
        for previous, future, expected in [('0', '', 'Healthy'), ('', '0', 'Unclassified'), ('1', '', 'Patients'), ('', '2', 'Unclassified'), ('0', '0', 'Healthy'), ('0', '1', 'Healthy')]:
            self.assertEqual(fall_group(previous, future), expected)

    def test_cv_uses_side_matched_mean_and_sd(self):
        vendor = dict(lower_limb_gait_cycle_duration_l_mean='2', lower_limb_gait_cycle_duration_l_std='.1')
        self.assertEqual(vendor_value(vendor, 'stride_time_cv', 'left')[0], 5)
        self.assertIsNone(vendor_value(vendor, 'stride_time_cv', 'right')[0])

    def test_turn_count_mismatch_cannot_improve_reference_agreement(self):
        record = dict(subject='Sub001', session='day', trial='turn', task='turn_360')
        native = [dict(feature='turn_duration', value=4, n=1, unit='s')]
        vendor = dict(status='valid', turns_n='2', turns_duration_mean='4')
        rows = comparisons(record, native, vendor, '', dict(status='complete_after_recovery'))
        self.assertEqual(rows[0]['difference'], 0)
        self.assertFalse(rows[0]['comparable'])

    def test_invalid_vendor_value_is_retained_but_excluded(self):
        record = dict(subject='Sub001', session='day', trial='walk', task='walk')
        native = [dict(feature='gait_speed', side='left', value=1, n=10, unit='m/s')]
        rows = comparisons(record, native, dict(status='invalid', lower_limb_gait_speed_l_mean='.9'), '')
        self.assertEqual(rows[0]['vendor'], .9)
        self.assertFalse(rows[0]['comparable'])

    def test_participant_summary_does_not_weight_extra_trials(self):
        base = dict(comparable=True, feature='gait_speed', unit='m/s', vendor=1, actual=2)
        rows = [base | dict(subject='Sub001', trial='one'), base | dict(subject='Sub001', trial='two'), base | dict(subject='Sub002', trial='one', actual=1)]
        participants, summary = summarize(rows)
        self.assertEqual(len(participants), 2)
        self.assertEqual(summary[0]['mean_bias'], .5)

    def test_raw_audit_detects_a_first_turn_entirely_removed_by_trim(self):
        trial = dict(subject='Sub001', clean_path=Path('turn.h5'), t=np.arange(10) / 10)
        recovered = trial | dict(t=np.arange(-30, 10) / 10, raw_prefix_recovery=dict(recovered_s=3))
        first = dict(start=5, end=20, flags=[])
        result = trim_audit(trial, recovered, dict(turns=[]), dict(turns=[first]))
        self.assertTrue(result['first_turn_cut_by_trim'])
        self.assertEqual(result['status'], 'complete_after_recovery')

    def test_raw_boundary_turn_is_not_declared_complete(self):
        trial = dict(subject='Sub001', clean_path=Path('turn.h5'), t=np.arange(10) / 10)
        recovered = trial | dict(t=np.arange(-30, 10) / 10, raw_prefix_recovery=dict(recovered_s=3))
        result = trim_audit(trial, recovered, dict(turns=[]), dict(turns=[dict(start=0, end=20, flags=['boundary_truncated'])]))
        self.assertEqual(result['status'], 'unresolved')

    def test_crop_uses_integer_absolute_time_and_half_open_interval(self):
        t = np.arange(100) / 100
        trial = {key: t.copy() for key in ('t', 'video_t', 'source_index')}
        trial.update(time_us=1_700_000_000_000_000 + np.arange(100, dtype=np.int64) * 10_000, valid=np.ones(100, bool), sensors={'6360': dict(values={'Gyroscope': np.zeros((100, 3))}, valid=np.ones(100, bool))})
        cropped = crop_trial(trial, trial['time_us'][10], trial['time_us'][50])
        self.assertEqual(len(cropped['t']), 40)
        self.assertEqual(cropped['time_us'][-1], trial['time_us'][49])
        self.assertEqual(len(trial['t']), 100)


class FileTests(unittest.TestCase):
    def test_snapshot_refuses_a_changed_input(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'source.bin'
            source.write_bytes(b'original')
            manifest = dict(files=[dict(path=str(source), roles=['raw'], size=8, sha256=sha256(source))])
            (root / 'snapshot.json').write_text(json.dumps(manifest))
            self.assertEqual(Snapshot(root).get(source), source)
            source.write_bytes(b'changed!')
            with self.assertRaisesRegex(ValueError, 'Frozen input changed'):
                Snapshot(root).get(source)

    def test_recut_keeps_irregular_pts_and_checks_encoded_video(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'source.mp4'
            times = np.cumsum([0] + [33000, 34000, 70000] * 20)
            with av.open(str(source), 'w') as container:
                stream = container.add_stream('libx264', rate=30)
                stream.width, stream.height, stream.pix_fmt = 64, 64, 'yuv420p'
                stream.time_base = stream.codec_context.time_base = Fraction(1, 1_000_000)
                stream.options = dict(bf='0')
                for i, stamp in enumerate(times):
                    frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 3, np.uint8), format='rgb24')
                    frame.pts, frame.time_base = int(stamp), Fraction(1, 1_000_000)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            clock = dict(first_pts_us=0, recorder_origin_us=1_700_000_000_000_000)
            session = dict(epoch_us=1_700_000_000_000_000, offset_s=0, rate=1)
            result = cut_video(source, root / 'clip', .1, 2, clock, session)
            with av.open(str(root / 'clip/video.mp4')) as container:
                decoded = [pts_us(frame) for frame in container.decode(video=0)]
            expected = times[(times >= 100_000) & (times < 2_000_000)]
            np.testing.assert_array_equal(decoded, expected - expected[0])
            self.assertEqual(result['frames'], len(expected))
            self.assertGreater(len(set(np.diff(decoded))), 1)
            with self.assertRaises(FileExistsError):
                cut_video(source, root / 'clip', .1, 2, clock, session)


if __name__ == '__main__':
    unittest.main()
