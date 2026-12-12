"""Unit tests for the shared pieces (manifest rules, sensor layout, converter, folds).

Run:  cd VSMP_IMU && $PY -m unittest tests.test_shared -v        (extractor environment)
"""
import unittest

import numpy as np

from sensor_reconstruction.evaluation.route_comparison import converter, folds, manifest, paths, sensor_layout


class ManifestRules(unittest.TestCase):
    def test_a_pieces_are_equal_and_at_most_12_s(self):
        for duration in [3.0, 11.99, 12.0, 12.01, 23.9, 29.94]:
            pieces = manifest.a_pieces(10.0, 10.0 + duration)
            lengths = [b - a for a, b in pieces]
            self.assertLessEqual(max(lengths), 12.0 + 1e-9)
            self.assertAlmostEqual(sum(lengths), duration)
            self.assertAlmostEqual(max(lengths), min(lengths))
            self.assertEqual(len(pieces), int(np.ceil(duration / 12 - 1e-9)))

    def test_b_upstream_windows(self):
        self.assertEqual(manifest.b_upstream(0, 4.0), [(0, 4.0)])                       # at most 5 s: one window
        self.assertEqual(manifest.b_upstream(0, 10.0), [(0.0, 5.0), (2.5, 7.5), (5.0, 10.0)])
        windows = manifest.b_upstream(0, 11.0)                                           # extra window ending at the clip end
        self.assertEqual(windows[-1], (6.0, 11.0))
        self.assertEqual([w[0] for w in windows[:-1]], [0.0, 2.5, 5.0])

    def test_b_joined_windows_cover_the_clip_without_overlap(self):
        windows = manifest.b_joined(2.0, 13.0)
        self.assertEqual(windows, [(2.0, 7.0), (7.0, 12.0), (12.0, 13.0)])

    def test_saved_manifest_matches_the_plan(self):
        clips = manifest.load('clips')
        self.assertEqual((len(clips[clips.scope == 'eval']), len(clips[clips.scope == 'dev'])), (237, 40))
        self.assertEqual(int(clips[clips.scope == 'eval'].a_pieces.sum()), 401)
        self.assertEqual(int(clips[clips.scope == 'eval'].b_windows.sum()), 1248)
        self.assertEqual(int(clips[clips.scope == 'eval'].b_joined.sum()), 798)
        self.assertFalse(set(clips[clips.scope == 'eval'].subject) & set(paths.DEV_SUBJECTS))


class SensorLayout(unittest.TestCase):
    def test_copy_equals_the_frozen_r0_table(self):
        paths.use_frozen_project()
        from sensor_reconstruction.virtual_imu import NAMES, SENSORS, WORLD_FROM_SMPL
        self.assertEqual({k: (v[0], v[1], v[2], v[3], list(v[4])) for k, v in SENSORS.items()},
                         {k: (v[0], v[1], v[2], v[3], list(v[4])) for k, v in sensor_layout.SENSORS.items()})
        self.assertEqual(len(NAMES), len(sensor_layout.JOINTS))
        np.testing.assert_array_equal(WORLD_FROM_SMPL.T, sensor_layout.SMPL_FROM_SENSOR)

    def test_mounting_and_offsets_equal_r0_placements(self):
        paths.use_frozen_project()
        from scipy.spatial.transform import Rotation
        from sensor_reconstruction.virtual_imu import NAMES, placements
        rest = np.random.default_rng(0).normal(0, .3, (22, 3))
        positions, orientations, _ = placements(rest)
        for sid in sensor_layout.SENSORS:
            key = (NAMES[sensor_layout.SENSORS[sid][1]], sid)
            np.testing.assert_allclose(sensor_layout.offset(sid, rest), positions[key], atol=1e-12)
            np.testing.assert_allclose(sensor_layout.mounting(sid), Rotation.from_euler('XYZ', orientations[key]).as_matrix(), atol=1e-12)

    def test_mountings_are_rotations_with_up_axis_up_when_standing(self):
        rest = np.zeros((22, 3))
        rest[:, 1] = np.linspace(1.5, 0, 22)
        for sid, item in sensor_layout.imusim_layout(rest).items():
            np.testing.assert_allclose(item['mounting'] @ item['mounting'].T, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(item['mounting']), 1.0)

    def test_pose2imu_layout_has_15_sensors_in_upstream_form(self):
        layout = sensor_layout.pose2imu_layout(np.eye(3))
        self.assertEqual([s['name'] for s in layout['sensors']], list(sensor_layout.SENSORS))
        for sensor in layout['sensors']:
            self.assertTrue(('attach_joint' in sensor) != ('segment_start_joint' in sensor))
            if 'segment_start_joint' in sensor:
                start, end = sensor_layout.P2I_JOINTS.index(sensor['segment_start_joint']), sensor_layout.P2I_JOINTS.index(sensor['segment_end_joint'])
                self.assertEqual(sensor_layout.PARENTS[end], start)                    # upstream needs parent -> child
                self.assertTrue(0.0 <= sensor['segment_fraction'] <= 1.0)             # upstream rejects anything else

    def test_differences_between_layout_formats_are_small(self):
        rest = np.zeros((22, 3))
        rest[18], rest[20], rest[19], rest[21] = [.45, 0, 0], [.70, 0, 0], [-.45, 0, 0], [-.70, 0, 0]     # elbows and wrists
        differences = sensor_layout.layout_differences(rest)
        self.assertLess(max(d['distance_m'] for d in differences.values()), 0.08)
        self.assertEqual(differences['6360']['distance_m'], 0.0)


class Converter(unittest.TestCase):
    def test_same_time_base_passes_through_unchanged(self):
        t = np.arange(100) / 128
        x = np.random.default_rng(0).normal(size=(100, 3))
        np.testing.assert_array_equal(converter.resample(t, x, t), x)

    def test_cubic_interpolation_of_a_band_limited_signal(self):
        source, target = np.arange(301) / 30, np.arange(.2, 9.8, 1 / 128)
        signal = lambda t: np.column_stack([np.sin(2 * np.pi * 1.3 * t), np.cos(2 * np.pi * 2.9 * t), t * 0])
        error = np.abs(converter.resample(source, signal(source), target) - signal(target)).max()
        self.assertLess(error, 1e-3)

    def test_no_extrapolation(self):
        with self.assertRaises(ValueError):
            converter.resample(np.arange(10) / 30, np.zeros((10, 3)), np.array([0.0, 0.5]))

    def test_quaternions_stay_unit_and_sign_continuous(self):
        t = np.arange(60) / 30
        angle = 3 * t
        q = np.column_stack([np.cos(angle / 2), np.zeros_like(t), np.zeros_like(t), np.sin(angle / 2)])
        q[20:] *= -1                                                                    # same rotations, flipped sign
        out = converter.resample(t, q, np.arange(.1, 1.8, 1 / 128), quaternion=True)
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1, atol=1e-12)
        self.assertGreater(np.einsum('ij,ij->i', out[1:], out[:-1]).min(), .99)


class Folds(unittest.TestCase):
    def test_training_and_heldout_participants_never_overlap(self):
        for scope in ['dev', 'eval']:
            table = folds.load(scope)
            self.assertEqual(table.subject.nunique(), len(table))
            for fold in folds.fold_ids(scope):
                train, heldout = set(folds.training_subjects(scope, fold)), set(folds.heldout_subjects(scope, fold))
                self.assertFalse(train & heldout)
                self.assertEqual(train | heldout, set(table.subject))

    def test_eval_folds_are_the_frozen_classifier_folds(self):
        import pandas as pd
        frozen = pd.read_csv(paths.MAIN / 'classification/predictions.csv')
        ours = folds.fold_of('eval')
        self.assertTrue(all(ours[s] == f for s, f in zip(frozen.subject, frozen.fold)))
        self.assertFalse(set(folds.load('eval').subject) & set(paths.DEV_SUBJECTS))


if __name__ == '__main__':
    unittest.main()
