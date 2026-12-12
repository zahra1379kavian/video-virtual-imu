"""Independent formula, signal-domain and export checks for the sway inventory."""

import json
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy.integrate import trapezoid
from scipy.spatial.transform import Rotation

from extract_movement_features import Results, analyze_sway, read_catalog
from extract_imu_features import Features, analyze_motion, analyze_sway as analyze_native_sway
from imu_feature_math import GRAVITY, sway_features, sway_signals
from preprocessing.imu.movement_phase.algorithms import extract
from run_paired_features import sway_annotations
from sway_catalog import SWAY_CATALOG
from sway_extraction import analyze_imu_sway, external_sway_features, regular_sway, spectrogram_embedding
from sway_math import aggregate_sway, approximate_entropy, cross_features, dfa, diffusion_features, entropy_rate, lempel_ziv, nonlinear_features, trajectory_features, wavelet_spectrogram
from sway_models import angular_zone, cop_features, default_segments, pendulum_center_of_mass, reviewed_trial_features, segment_center_of_mass


def measurement(rows, label):
    return next(row for row in rows if row['measure'] == label)


def imu_sway_trial():
    times = np.arange(768) / 128
    acceleration = np.column_stack([.07 * np.sin(2 * np.pi * times), .02 * np.cos(np.pi * times), np.full(len(times), GRAVITY)])
    values = dict(Accelerometer=acceleration, Gyroscope=np.zeros((len(times), 3)), Angles=np.zeros((len(times), 4)), Orientation=np.tile([1., 0, 0, 0], (len(times), 1)))
    sensor = dict(values=values, valid=np.ones(len(times), bool), attrs=dict(frame_ok=True, quiet_ok=True))
    return dict(subject='Sub998', task='sway', condition='eyes_open', alignment={}, clean_path=Path('synthetic.h5'), path=Path('synthetic.h5'), t=times, fs=128, valid=np.ones(len(times), bool), sensors={'6360': sensor}, quality=[])


class SwayFeatureTests(unittest.TestCase):
    def test_centered_acceleration_feature_10_is_offset_invariant_and_matches_mad(self):
        times = np.arange(60) / 10
        values = np.column_stack([.07 * np.sin(2 * np.pi * times), .02 * np.cos(np.pi * times)])
        original, _ = trajectory_features(times, values, ['AP', 'ML'], 'acceleration')
        shifted, _ = trajectory_features(times, values + [.4, -.2], ['AP', 'ML'], 'acceleration')
        for axis in ['AP', 'ML']:
            value = measurement(original, f'mean_absolute_acceleration_{axis}')
            self.assertAlmostEqual(value['value'], measurement(shifted, f'mean_absolute_acceleration_{axis}')['value'])
            self.assertAlmostEqual(value['value'], measurement(original, f'mean_absolute_deviation_{axis}')['value'])
            self.assertIn('not an independent predictor', value['method'])

    def test_fixed_reference_acceleration_recovers_amplitude_and_rejects_static_offsets(self):
        trial = imu_sway_trial()
        sensor = trial['sensors']['6360']['values']
        prepared = sway_signals(sensor['Accelerometer'], trial['fs'])
        values = dict((feature, value) for feature, value, _ in sway_features(trial['t'], prepared['acceleration'], trial['fs'], prefiltered=True))
        self.assertAlmostEqual(values['sway_acceleration_rms_AP'], .07 / np.sqrt(2), delta=.001)
        self.assertAlmostEqual(values['sway_acceleration_rms_ML'], .02 / np.sqrt(2), delta=.001)
        shifted = sway_signals(sensor['Accelerometer'] + [.3, -.2, 0], trial['fs'])
        np.testing.assert_allclose(prepared['acceleration'], shifted['acceleration'], atol=1e-12)
        constant = sway_signals(np.tile([.3, -.2, GRAVITY], (768, 1)), 128)
        np.testing.assert_allclose(constant['acceleration'], 0, atol=1e-12)

    def test_apparent_tilt_recovers_known_slow_pitch_and_roll(self):
        times = np.arange(1536) / 128
        pitch, roll = np.sin(np.pi * times / 2), .5 * np.cos(np.pi * times / 2)
        rotation = Rotation.from_euler('ZYX', np.column_stack([np.zeros(len(times)), pitch, -roll]), degrees=True)
        acceleration = rotation.inv().apply(np.tile([0, 0, GRAVITY], (len(times), 1)))
        prepared = sway_signals(acceleration, 128)
        np.testing.assert_allclose(prepared['apparent_tilt'][128:-128], np.column_stack([pitch, roll])[128:-128], atol=.002)

    def test_primary_sway_outputs_ignore_corrupt_vendor_orientation_and_angles(self):
        trial = imu_sway_trial()
        with tempfile.TemporaryDirectory() as directory:
            outputs = []
            for name in ['original', 'corrupt']:
                if name == 'corrupt':
                    trial['sensors']['6360']['values']['Orientation'][:] = np.nan
                    trial['sensors']['6360']['values']['Angles'][:] = np.nan
                results = Features(trial, extract(trial))
                analyze_native_sway(results)
                analyze_motion(results)
                analyze_imu_sway(results, {}, Path(directory) / name)
                outputs.append({row['feature']: row['value'] for row in results.rows if not row['feature'].startswith('sway_diagnostic_')})
            self.assertEqual(outputs[0], outputs[1])
            self.assertTrue(any('lumbar_apparent_tilt_rms_roll' in name for name in outputs[1]))

    def test_sway_details_preserve_invalid_sample_boundaries_and_diagnostics(self):
        trial = imu_sway_trial()
        trial['valid'][300:400] = False
        trial['sensors']['6360']['values']['Accelerometer'][300:400] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            results = Features(trial, extract(trial))
            analyze_native_sway(results)
            analyze_imu_sway(results, {}, output)
            paths = sorted((output / 'details').glob('lumbar_acceleration_*.npz'))
            self.assertEqual(len(paths), 2)
            for path in paths:
                with np.load(path) as saved:
                    times = saved['trajectory_times_s']
                    self.assertTrue(times[-1] < 300 / 128 or times[0] >= 400 / 128)
                    self.assertIn('uncentered_trajectory_values', saved.files)
            diagnostics = [row for row in results.rows if row['feature'].startswith('sway_diagnostic_')]
            self.assertTrue(diagnostics)
            self.assertTrue(all('sway_feature_id' not in row for row in diagnostics))

    def test_paired_sway_intervals_use_mapped_clock_and_keep_explicit_annotations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'aligned.h5'
            metadata = dict(subject='Sub998', id='trial', task='sway', condition='eyes_open', reference_camera='ch1', synchronized_cameras=['ch1', 'ch2'], imu_map=dict(status='estimated'), independently_validated=False)
            with h5py.File(path, 'w') as handle:
                handle.attrs['alignment_metadata'] = json.dumps(metadata)
                handle.attrs['shared_camera_timeline'] = True
                handle['Native/timestamps'] = [8., 8.25, 8.5]
            trial = dict(path=str(path), video_task='sway_open')
            folders = [Path(directory) / camera / 'sway_open' for camera in ['ch1', 'ch2']]
            for folder in folders:
                folder.mkdir(parents=True)
                with h5py.File(folder / 'pose_clean.h5', 'w') as handle:
                    handle['timestamps'] = [0., 10., 20., 30., 40.]
            subject = dict(subject='Sub998', pose_folders=folders, imu_trials=[trial])
            annotations = {'Sub998': {'clips': {'ch1/sway_open': {'image_vertical': [0, -1]}, 'ch2/sway_open': {'scored_interval_s': [9, 39]}}}}
            clips = sway_annotations([subject], annotations)['Sub998']['clips']
            self.assertEqual(clips['ch1/sway_open']['scored_interval_s'], [8, 8.75])
            self.assertEqual(clips['ch1/sway_open']['image_vertical'], [0, -1])
            self.assertEqual(clips['ch1/sway_open']['scored_interval_source']['alignment_status'], 'estimated')
            self.assertFalse(clips['ch1/sway_open']['scored_interval_source']['independently_validated'])
            self.assertEqual(clips['ch2/sway_open'], annotations['Sub998']['clips']['ch2/sway_open'])
            self.assertNotIn('scored_interval_s', annotations['Sub998']['clips']['ch1/sway_open'])
            for folder, times in zip(folders, [[8., 8.25], [8.25, 8.5, 8.75]]):
                with h5py.File(folder / 'pose_clean.h5', 'w') as handle:
                    handle['timestamps'] = times
            clipped = sway_annotations([subject], {})['Sub998']['clips']
            self.assertEqual(clipped['ch1/sway_open']['scored_interval_s'], [8, 8.5])
            self.assertEqual(clipped['ch2/sway_open']['scored_interval_s'], [8.25, 8.75])
            source = clipped['ch1/sway_open']['scored_interval_source']
            self.assertEqual(source['mapped_interval_s'], [8, 8.75])
            self.assertEqual(source['pose_interval_s'], [8, 8.5])
            self.assertTrue(source['clipped_to_pose'])
            self.assertIsNot(source, clipped['ch2/sway_open']['scored_interval_source'])
            with h5py.File(folders[0] / 'pose_clean.h5', 'r+') as handle:
                handle['timestamps'][:] = [9., 9.25]
            with self.assertRaisesRegex(ValueError, 'no overlap'):
                sway_annotations([subject], {})
            with h5py.File(folders[0] / 'pose_clean.h5', 'r+') as handle:
                handle['timestamps'][:] = [8., 8.25]
            with self.assertRaisesRegex(ValueError, 'found 2 trials'):
                sway_annotations([subject | dict(imu_trials=[trial, trial])], {})
            with self.assertRaisesRegex(ValueError, 'found 0 trials'):
                sway_annotations([subject | dict(pose_folders=['ch3/sway_open'])], {})
            with h5py.File(path, 'r+') as handle:
                handle.attrs['shared_camera_timeline'] = False
            with self.assertRaisesRegex(ValueError, 'ch2/sway_open'):
                sway_annotations([subject], {})
            with h5py.File(path, 'r+') as handle:
                metadata['imu_map']['status'] = 'unresolved'
                handle.attrs['alignment_metadata'] = json.dumps(metadata)
            with self.assertRaisesRegex(ValueError, 'usable video clock map'):
                sway_annotations([subject], {})
            explicit = {'Sub998': {'clips': {key: {'scored_interval_s': [9, 39]} for key in ['ch1/sway_open', 'ch2/sway_open']}}}
            self.assertEqual(sway_annotations([subject], explicit), explicit)

    def test_video_sway_excludes_motion_outside_trial_for_all_descriptors(self):
        times = np.arange(1380) / 30
        names = sorted({name for segment in default_segments() for key in ('proximal', 'distal') for name in segment[key]})
        values = np.column_stack([100 + np.sin(times), 400 + np.cos(times)])
        points = np.repeat(values[:, None], len(names), axis=1)
        points[:, names.index('left_shoulder'), 1] -= 100
        points[:, names.index('right_shoulder'), 1] -= 100
        clip = dict(task='sway_open', channel='ch1', times=times, points=points, ids=np.ones(len(times), int), names=names, lookup={name: i for i, name in enumerate(names)}, interpolated=np.zeros((len(times), len(names)), bool), folder=Path('synthetic'), metadata=dict(source_video='synthetic.mp4'))
        config = dict(scored_interval_s=[8.01, 38.01])
        selected = (times >= 8.01) & (times <= 38.01)
        catalog = read_catalog(Path(__file__).resolve().parents[1] / 'movement_feature.md')
        changed = points.copy()
        changed[~selected] += 10000 * times[~selected, None, None]
        with tempfile.TemporaryDirectory() as directory:
            baseline = Results('Sub998', catalog, Path(directory))
            altered = Results('Sub998', catalog, Path(directory))
            analyze_sway(baseline, clip, config)
            analyze_sway(altered, clip | dict(points=changed), config)
            self.assertEqual([row['value'] for row in baseline.rows], [row['value'] for row in altered.rows])
            for row in altered.rows:
                if row.get('start_s') is not None:
                    self.assertGreaterEqual(row['start_s'], 8.01)
                    self.assertLessEqual(row['end_s'], 38.01)
            rms = next(row for row in altered.rows if row['measure'] == 'pelvis sway RMS image horizontal')
            self.assertAlmostEqual(rms['value'], np.std(values[selected, 0]))
            self.assertEqual(rms['n'], 900)
            for window in [[], [-1, 30], [20, 50], [30, 20], [0, np.inf]]:
                with self.subTest(window=window), self.assertRaisesRegex(ValueError, 'Invalid sway scored_interval_s'):
                    analyze_sway(altered, clip, dict(scored_interval_s=window))

    def test_position_amplitude_path_and_shape_on_known_circle(self):
        times = np.arange(201) / 10
        values = np.column_stack([np.sin(2 * np.pi * times / 5), np.cos(2 * np.pi * times / 5)])
        rows, _ = trajectory_features(times, values, ['AP', 'ML'], 'position_m')
        path = measurement(rows, 'path_length_planar')['value']
        self.assertAlmostEqual(path, 8 * np.pi, delta=.02)
        self.assertAlmostEqual(measurement(rows, 'time_normalized_path_planar')['value'], path / 20)
        self.assertEqual(measurement(rows, 'time_normalized_path_planar')['sway_feature_id'], '15;24')
        self.assertAlmostEqual(measurement(rows, 'rms_AP')['value'], np.sqrt(100 / 201))
        expected = np.pi * 5.99146454710798 * np.sqrt(np.linalg.det(np.cov(values.T)))
        self.assertAlmostEqual(measurement(rows, 'ellipse_95_area')['value'], expected)
        self.assertAlmostEqual(measurement(rows, 'convex_hull_area')['value'], np.pi, delta=.01)
        self.assertEqual(measurement(rows, 'path_length_planar')['unit'], 'm')
        self.assertTrue(all(row['signal_domain'] == 'position_m' for row in rows))

    def test_shape_and_radius_invariance_to_rigid_image_transforms(self):
        times = np.arange(300) / 10
        values = np.column_stack([2 * np.sin(times), .5 * np.cos(times)])
        rotation = np.array([[.6, -.8], [.8, .6]])
        original, _ = trajectory_features(times, values, ['u', 'v'], 'displacement')
        transformed, _ = trajectory_features(times, values @ rotation + [400, -150], ['u', 'v'], 'displacement')
        for name in ('mean_radius_planar', 'rms_planar', 'path_length_planar', 'ellipse_95_area', 'convex_hull_area', 'swept_area_per_second'):
            self.assertAlmostEqual(measurement(original, name)['value'], measurement(transformed, name)['value'])

    def test_spectral_moments_and_acceleration_units_for_sinusoid(self):
        times = np.arange(400) / 10
        values = np.column_stack([2 * np.sin(2 * np.pi * times), np.zeros(len(times))])
        rows, _ = trajectory_features(times, values, ['AP', 'ML'], 'acceleration')
        for number in (30, 31, 32, 33, 35):
            self.assertAlmostEqual(measurement(rows, f'spectral_{number}_AP')['value'], 1, delta=.04)
        self.assertAlmostEqual(measurement(rows, 'spectral_37_AP')['value'], 2, places=6)
        self.assertEqual(measurement(rows, 'spectral_37_AP')['unit'], 'm^2/s^4')
        self.assertEqual(measurement(rows, 'time_normalized_path_planar')['unit'], 'm/s^3')
        self.assertEqual(measurement(rows, 'time_normalized_path_planar')['sway_feature_id'], '15')
        self.assertFalse(any('24' in row['sway_feature_id'].split(';') for row in rows))

    def test_acceleration_jerk_recovers_analytic_cost(self):
        times = np.arange(401) / 10
        frequency = .2
        values = np.column_stack([np.sin(2 * np.pi * frequency * times), np.zeros(len(times))])
        rows, _ = trajectory_features(times, values, ['AP', 'ML'], 'acceleration')
        expected = .5 * trapezoid((2 * np.pi * frequency * np.cos(2 * np.pi * frequency * times)) ** 2, times)
        self.assertAlmostEqual(measurement(rows, 'jerk_cost')['value'], expected, delta=.01 * expected)
        self.assertAlmostEqual(measurement(rows, 'duration_normalized_jerk_cost')['value'], measurement(rows, 'jerk_cost')['value'] / 40)

    def test_constant_signal_does_not_create_frequency_or_complexity(self):
        times = np.arange(300) / 10
        rows, _ = trajectory_features(times, np.zeros((len(times), 2)), ['AP', 'ML'], 'position_m')
        for name in ('rms_AP', 'ellipse_95_area', 'convex_hull_area', 'jerk_cost', 'spectral_37_AP'):
            self.assertEqual(measurement(rows, name)['value'], 0)
        for name in ('spectral_30_AP', 'spectral_38_AP', 'nonlinear_42_AP', 'nonlinear_43_AP', 'nonlinear_49_AP', 'diffusion_52_AP'):
            self.assertIsNone(measurement(rows, name)['value'])
        self.assertIsNone(measurement(rows, 'multiscale_complexity_index_AP')['value'])

    def test_apen_matches_small_direct_distance_matrices(self):
        signal = np.array([0., .1, .2, .1, 0., .1, .2, .1, .05, .15])
        tolerance = .2 * np.std(signal, ddof=1)
        phi = []
        for size in (2, 3):
            templates = np.asarray([signal[i:i + size] for i in range(len(signal) - size + 1)])
            matches = np.max(np.abs(templates[:, None] - templates[None]), axis=2) <= tolerance
            phi.append(np.log(matches.mean(axis=1)).mean())
        self.assertAlmostEqual(approximate_entropy(signal), phi[0] - phi[1])

    def test_nonlinear_features_use_identical_twenty_seconds_when_recording_is_extended(self):
        times = np.arange(401) / 10 + 37.1
        values = np.random.default_rng(8).normal(size=(401, 2))
        fixed = nonlinear_features(times[:201], values[:201], ['AP', 'ML'])
        extended = nonlinear_features(times, values, ['AP', 'ML'])
        self.assertEqual(fixed, extended)
        self.assertTrue(all(row['n'] == 201 for row in extended))
        self.assertTrue(all(np.isclose(row['end_s'] - row['start_s'], 20) for row in extended))

    def test_twenty_seconds_supports_all_five_mse_scales_without_partial_sum(self):
        times = np.arange(201) / 10
        values = np.column_stack([np.sin(2 * np.pi * times / 2), np.cos(2 * np.pi * times / 2)])
        rows = nonlinear_features(times, values, ['AP', 'ML'])
        for axis in ['AP', 'ML']:
            scales = [measurement(rows, f'multiscale_entropy_scale_{scale}_{axis}')['value'] for scale in range(1, 6)]
            self.assertTrue(all(value is not None for value in scales))
            self.assertAlmostEqual(measurement(rows, f'multiscale_complexity_index_{axis}')['value'], sum(scales))
        coarse_noise = np.random.default_rng(43).normal(size=(40, 2))
        noise = np.vstack([np.repeat(coarse_noise, 5, axis=0), coarse_noise[-1]])
        rows = nonlinear_features(times, noise, ['AP', 'ML'])
        missing = [row for row in rows if row['sway_feature_id'] == '44' and row['value'] is None]
        self.assertTrue(missing)
        self.assertTrue(all('No matching template pairs' in row['notes'] for row in missing))
        for row in rows:
            if row['sway_feature_id'] == '45':
                self.assertIsNone(row['value'])
                self.assertIn('no partial-scale sum', row['notes'])

    def test_nonlinear_missing_reasons_distinguish_short_and_constant_signals(self):
        times = np.arange(201) / 10
        short = nonlinear_features(times[:-1], np.zeros((200, 2)), ['AP', 'ML'])
        self.assertTrue(all(row['value'] is None for row in short))
        self.assertIn('observed 19.9 s, 200 samples', measurement(short, 'nonlinear_42_AP')['notes'])
        constant = nonlinear_features(times, np.zeros((201, 2)), ['AP', 'ML'])
        self.assertIn('Constant signal', measurement(constant, 'nonlinear_42_AP')['notes'])

    def test_complexity_distinguishes_periodic_and_random_sequences(self):
        periodic = np.tile([0., 1.], 500)
        noise = np.random.default_rng(43).normal(size=1000)
        self.assertAlmostEqual(entropy_rate(periodic), 0)
        self.assertAlmostEqual(entropy_rate(noise), np.log(2), delta=.02)
        self.assertGreater(lempel_ziv(noise), lempel_ziv(periodic))
        self.assertAlmostEqual(dfa(np.random.default_rng(8).normal(size=10000)), .5, delta=.15)

    def test_diffusion_does_not_invent_crossover_for_ballistic_motion(self):
        times = np.arange(300) / 10
        values = np.column_stack([times, 2 * times])
        rows = diffusion_features(times, values, ['AP', 'ML'], 'm^2')
        self.assertTrue(all(row['value'] is None for row in rows))

    def test_cross_correlation_recovers_sign_and_delay(self):
        reference = np.random.default_rng(51).normal(size=300)
        delayed = -np.r_[np.zeros(3), reference[:-3]]
        rows = cross_features(delayed, reference)
        self.assertAlmostEqual(measurement(rows, 'cross_correlation_lag_axis_pair')['value'], .3)
        self.assertAlmostEqual(measurement(rows, 'cross_correlation_peak_axis_pair')['value'], -1, delta=.003)
        self.assertIsNone(measurement(cross_features(np.ones(300), reference), 'pearson_axis_pair')['value'])

    def test_wavelet_power_peak_and_export_dimensions(self):
        times = np.arange(300) / 10
        values = np.column_stack([np.sin(2 * np.pi * times), np.cos(2 * np.pi * times)])
        spectrum = wavelet_spectrogram(times, values)
        self.assertEqual(spectrum['power'].shape, (32, 300, 2))
        self.assertEqual(spectrum['outside_cone_of_influence'].shape, (32, 300))
        peak = np.argmax(spectrum['power'][:, 100:200, 0].mean(axis=1))
        self.assertAlmostEqual(spectrum['frequencies_hz'][peak], 1, delta=.15)
        self.assertFalse(spectrum['outside_cone_of_influence'][:, 0].any())

    def test_segment_com_preserves_global_translation_and_missing_mass(self):
        model = default_segments()
        names = sorted({name for segment in model for key in ('proximal', 'distal') for name in segment[key]})
        points = np.random.default_rng(12).normal(size=(30, len(names), 3))
        base, _ = segment_center_of_mass(points, names)
        shifted, _ = segment_center_of_mass(points + [4, 5, 6], names)
        np.testing.assert_allclose(shifted - base, np.tile([4, 5, 6], (30, 1)))
        points[4, names.index('left_wrist')] = np.nan
        missing, _ = segment_center_of_mass(points, names)
        self.assertTrue(np.isnan(missing[4]).all())
        self.assertTrue(np.isfinite(missing[3]).all())
        with self.assertRaises(ValueError):
            segment_center_of_mass(points, names, [model[0]])

    def test_custom_segment_com_uses_declared_mass_and_endpoint_fractions(self):
        points = np.array([[[0., 0.], [4., 0.], [0., 8.]]])
        model = [dict(mass_fraction=.25, proximal={'a': 1}, distal={'b': 1}, com_fraction=.5), dict(mass_fraction=.75, proximal={'a': 1}, distal={'c': 1}, com_fraction=.25)]
        result, _ = segment_center_of_mass(points, ['a', 'b', 'c'], model)
        np.testing.assert_allclose(result, [[.5, 1.5]])

    def test_pendulum_position_needs_declared_length_and_reference(self):
        angles = np.array([[0., 0.], [30., 0.], [0., 30.]])
        self.assertIsNone(pendulum_center_of_mass(angles, {'body_height_m': 1.7})[0])
        self.assertIsNone(pendulum_center_of_mass(angles, {'sway_com_height_m': 1})[0])
        position, _ = pendulum_center_of_mass(angles, {'sway_com_height_m': 1, 'sway_pendulum_reviewed': True})
        np.testing.assert_allclose(position, [[0, 0], [.5, 0], [0, -.5]], atol=1e-15)

    def test_angular_zone_and_cop_distance_use_correct_domains(self):
        times = np.arange(21) / 10
        angles = np.column_stack([np.zeros(21), np.ones(21)])
        self.assertEqual(angular_zone(times, angles, [[-1, 1], [0, 2]])['value'], 100)
        self.assertEqual(angular_zone(times, angles, [[2, 3], [0, 2]])['value'], 0)
        cop = np.column_stack([times, -times])
        rows = cop_features(cop + [.03, .04], cop, cop * 20)
        self.assertAlmostEqual(measurement(rows, 'mean_com_cop_distance')['value'], .05)
        self.assertAlmostEqual(measurement(rows, 'joint_angle_cop_correlation_AP')['value'], 1)

    def test_trial_outcomes_and_trends_require_explicit_repetitions(self):
        trials = [dict(trial_id=f'r{i}', order=i, reviewed=True, condition='open', stance='bipedal', start_s=0, end_s=30, complete=True, stepped_out=False, features={'radius': dict(value=2 * i + 5, unit='m')}) for i in (1, 2, 3)]
        rows = reviewed_trial_features(trials)
        self.assertEqual(measurement(rows, 'reviewed_trials_without_stepping_out')['value'], 3)
        self.assertAlmostEqual(measurement(rows, 'trial_trend_open_bipedal_radius')['value'], 2)
        self.assertIsNone(measurement(rows, 'longest_reviewed_single_leg_standing_duration')['value'])
        trials[1]['stepped_out'] = None
        trials[2]['trial_id'] = 'r1'
        rows = reviewed_trial_features(trials)
        self.assertIsNone(measurement(rows, 'reviewed_trials_without_stepping_out')['value'])
        self.assertIsNone(measurement(rows, 'trial_trend_open_bipedal_radius')['value'])

    def test_window_summaries_do_not_pool_com_and_pelvis(self):
        rows = [dict(sway_feature_id='1', measure='mean_radius', value=value, unit='px', signal_domain='displacement', signal_source=source) for source, value in [('pelvis', 1), ('pelvis', 3), ('segment_com', 30)]]
        result = aggregate_sway(rows)
        self.assertEqual(measurement(result, 'window_mean_mean_radius')['value'], 2)
        self.assertTrue(all(row['signal_source'] == 'pelvis' for row in result))

    def test_external_joint_cop_features_do_not_require_com_for_correlation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'joint_cop.csv'
            data = np.column_stack([np.arange(30) / 10, np.arange(30), -np.arange(30), np.arange(30) / 100, -np.arange(30) / 100])
            np.savetxt(path, data, delimiter=',', header='time_s,ankle_AP_deg,ankle_ML_deg,cop_AP_m,cop_ML_m', comments='')
            external = dict(path=str(path), reviewed=True, time_base='imu_clean_task_seconds', anatomical_joint_axes=True, model_source='synthetic', measured_cop=True, coordinate_frame='AP/ML floor')
            rows = external_sway_features({'sway_external_signals': external}, 'imu_clean_task_seconds', [[0, 2.9]])
            self.assertEqual({row['sway_feature_id'] for row in rows}, {'22', '58'})
            self.assertTrue(all(row['value'] is not None for row in rows))
            self.assertTrue(all('sha256=' in row['notes'] for row in rows))
            with self.assertRaises(ValueError):
                external_sway_features({'sway_external_signals': external}, 'source_video_presentation_seconds', [[0, 2.9]])

    def test_video_inventory_respects_track_boundaries_and_saves_details(self):
        times = np.arange(900) / 30
        model = default_segments()
        names = sorted({name for segment in model for key in ('proximal', 'distal') for name in segment[key]})
        values = np.column_stack([100 + np.sin(times), 400 + np.cos(times)])
        points = np.repeat(values[:, None], len(names), axis=1)
        points[:, names.index('left_shoulder'), 1] -= 100
        points[:, names.index('right_shoulder'), 1] -= 100
        ids = np.where(times < 15, 1, 2)
        clip = dict(task='sway_open', channel='ch1', times=times, points=points, ids=ids, names=names, lookup={name: i for i, name in enumerate(names)}, interpolated=np.zeros((len(times), len(names)), bool), folder=Path('synthetic'), metadata=dict(source_video='synthetic.mp4'))
        catalog = read_catalog(Path(__file__).resolve().parents[1] / 'movement_feature.md')
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            results = Results('Sub998', catalog, output)
            analyze_sway(results, clip, {})
            present = {int(number) for row in results.rows for number in row.get('sway_feature_id', '').split(';') if number}
            self.assertEqual(present, set(SWAY_CATALOG))
            extended = [row for row in results.rows if row['metric'] == 'Additional sway descriptors']
            nonlinear = [row for row in extended if row['sway_feature_id'] in ('42', '43', '44', '49')]
            self.assertTrue(nonlinear)
            self.assertTrue(all(row['value'] is None for row in nonlinear))
            for number in ('41', '56', '57', '58', '62', '64', '70'):
                self.assertTrue(all(row['value'] is None for row in extended if row['sway_feature_id'] == number))
            details = next(row['details_file'] for row in extended if row.get('details_file'))
            with np.load(output / details) as saved:
                self.assertLess(saved['trajectory_times_s'][-1] - saved['trajectory_times_s'][0], 15)
                self.assertIn('outside_cone_of_influence', saved.files)
            durations = [row['value'] for row in extended if row['measure'].endswith('observed_continuous_standing_duration')]
            self.assertTrue(all(value < 15 for value in durations))
            second_clip = clip | dict(task='sway_close')
            analyze_sway(results, second_clip, {})
            second_rows = [row for row in results.rows if row.get('task') == 'sway_close']
            second_ids = {int(number) for row in second_rows for number in row.get('sway_feature_id', '').split(';') if number}
            self.assertEqual(second_ids, set(SWAY_CATALOG))

    def test_short_invalid_and_nonuniform_inputs_are_not_silently_used(self):
        self.assertIsNone(regular_sway(np.array([0.]), np.zeros((1, 2))))
        with self.assertRaises(ValueError):
            trajectory_features(np.r_[np.arange(10) / 10, np.arange(10) / 10 + 2], np.zeros((20, 2)), ['u', 'v'], 'displacement')
        self.assertIsNone(spectrogram_embedding({}, None)[0]['value'])
        rows = spectrogram_embedding({}, lambda spectrum: [1, 2, 3])
        self.assertEqual([row['value'] for row in rows], [1, 2, 3])

    def test_imu_pendulum_runs_in_metres_with_valid_references(self):
        times = np.arange(900) / 30
        pitch = 5 * np.sin(2 * np.pi * .2 * times)
        acceleration = np.column_stack([-GRAVITY * np.sin(np.radians(pitch)), np.zeros(len(times)), GRAVITY * np.cos(np.radians(pitch))])
        values = dict(Angles=np.column_stack([pitch, np.zeros((len(times), 3))]), Accelerometer=acceleration, Orientation=np.tile([1., 0, 0, 0], (len(times), 1)))
        sensor = dict(values=values, valid=np.ones(len(times), bool), attrs=dict(frame_ok=True, quiet_ok=True))
        trial = dict(subject='Sub998', task='sway', condition='eyes_open', alignment={}, clean_path=Path('synthetic.h5'), path=Path('synthetic.h5'), t=times, fs=30, valid=np.ones(len(times), bool), sensors={'6360': sensor})
        phase = dict(quality=[], lanes=dict(task=np.full(len(times), 'standing_eyes_open')))
        with tempfile.TemporaryDirectory() as directory:
            results = Features(trial, phase)
            analyze_native_sway(results)
            analyze_imu_sway(results, dict(sway_com_height_m=.8, sway_pendulum_reviewed=True), Path(directory))
            rows = [row for row in results.rows if row.get('signal_source') == 'pendulum_com']
            rms = next(row for row in rows if row['measure'] == 'rms_AP_model')
            self.assertEqual(rms['unit'], 'm')
            self.assertEqual(rms['signal_domain'], 'position_m')
            self.assertAlmostEqual(rms['value'], .8 * np.radians(5) / np.sqrt(2), delta=.001)
            self.assertTrue((Path(directory) / rms['details_file']).is_file())
            speed = next(row for row in rows if row['sway_feature_id'] == '15;24')
            self.assertEqual(speed['unit'], 'm/s')


if __name__ == '__main__':
    unittest.main()
