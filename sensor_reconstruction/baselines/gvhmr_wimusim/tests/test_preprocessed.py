"""Checks for using existing aligned pairs and restricting APDM to their coverage."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.preprocessed import check_timestamps, dataset_path, freeze_pairs, vendor_cycles, window_vendor


class PreprocessedTests(unittest.TestCase):
    def test_freeze_selects_latest_aligned_run_without_raw_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'preprocessed'
            subject = root / 'Sub032'
            clean = subject / 'imu/cleanData/20260303-115520_MLK_Walk.h5'
            clean.parent.mkdir(parents=True)
            clean.write_bytes(b'clean metadata fixture')
            (subject / 'subject_info.json').write_text('{}')
            labels = root / 'Demographic_files/Data sheet_summary final-2026-Apr-2.csv'
            labels.parent.mkdir()
            labels.write_text('subject.num,num.falls,1-year f/u\n32,0,0\n')
            for run, trial in [('run_01', 'old'), ('run_02', 'current')]:
                aligned = subject / f'imu/alignedData/{run}/{trial}/imu_aligned_estimated.h5'
                aligned.parent.mkdir(parents=True)
                with h5py.File(aligned, 'w') as handle:
                    handle.create_group('Native/Sensors')
                    handle.attrs['imu_source'] = str(clean)
                    handle.attrs['shared_camera_timeline'] = True
                    handle.attrs['alignment_metadata'] = json.dumps(dict(subject='Sub032', session='20260303', task='walk', reference_camera='ch2', synchronized_cameras=['ch1', 'ch2']))
            video = subject / 'ch2/Walking.mp4'
            video.parent.mkdir()
            video.write_bytes(b'trimmed video fixture')
            pose = subject / 'video_pose/ch2/walking/pose_clean.h5'
            pose.parent.mkdir(parents=True)
            pose.write_bytes(b'pose fixture')
            (pose.parent / 'metadata.json').write_text('{}')
            raw = subject / 'imu/rawData/never_open.h5'
            raw.parent.mkdir()
            raw.write_bytes(b'not an hdf5 file')
            output = Path(folder) / 'snapshot'
            manifest = freeze_pairs(root, output, ['Sub032'], ['reference'])
            self.assertEqual(len(manifest['trials']), 1)
            self.assertEqual(manifest['trials'][0]['alignment_run'], 'run_02')
            self.assertEqual(manifest['trials'][0]['cameras'], ['ch2'])
            self.assertFalse(any('rawData' in r['path'] or 'N882A6' in r['path'] for r in manifest['files']))
            self.assertEqual({r['task'] for r in manifest['exclusions']}, {'turn_360', 'sit_to_stand'})

    def test_mount_alias_preserves_trimmed_video_identity_and_rejects_raw(self):
        root = Path('/tmp/preprocessed')
        expected = root / 'Sub032/ch2/Walking.mp4'
        self.assertEqual(dataset_path('/Volumes/McKeownLab/study/preprocessed/Sub032/ch2/Walking.mp4', root), expected)
        for path in ['/tmp/N882A6/Sub032/Video/ch2.avi', str(root / 'Sub032/imu/rawData/walk.h5')]:
            with self.assertRaisesRegex(ValueError, 'preprocessed input'):
                dataset_path(path, root)

    def test_stored_irregular_frame_times_are_used_without_assuming_thirty_fps(self):
        pose = np.array([0, .03, .10, .13, .20])
        frames = pose[[1, 2, 4]]
        mapping = dict(offset_s=-2, rate=1.0001)
        elapsed = np.array([2, 2.01, 2.02, 2.03])
        native = mapping['offset_s'] + mapping['rate'] * elapsed
        query = (frames - mapping['offset_s']) / mapping['rate']
        result = check_timestamps(native, elapsed, frames, query, np.array([1, 2, 4]), pose, mapping)
        self.assertLess(result['frame_map_error_s'], 1e-6)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            check_timestamps(native, elapsed, frames + .1, query, np.array([1, 2, 4]), pose, mapping)

    def test_vendor_uses_cycle_values_and_omits_cycles_outside_aligned_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'walk.csv'
            rows = [('Gait Cycle Duration L (s)', [2, 2, 2]), ('Initial Contact Next L (s)', [10, 12, 14]), ('Gait Speed L (m/s)', [.4, .8, 1.2]), ('Stride Length L (m)', [.8, 1.6, 2.4]), ('Cadence L (steps/min)', [60, 60, 60])]
            with path.open('w', newline='') as handle:
                writer = csv.writer(handle)
                for name, values in rows:
                    writer.writerow(['Gait - Lower Limb - ' + name, 99, 99, 77, 77, *values])
            cycles = vendor_cycles(path, 'walk')
        elapsed = np.linspace(10, 12, 257)
        vendor, selected = window_vendor(dict(status='valid'), cycles, elapsed, np.ones(257, bool), 'walk')
        self.assertEqual([r['cycle'] for r in selected], [2])
        self.assertEqual(vendor['lower_limb_gait_speed_l_mean'], .8)
        self.assertIsNone(vendor['lower_limb_gait_cycle_duration_l_std'])
        valid = np.ones(257, bool)
        valid[128] = False
        self.assertEqual(window_vendor(dict(status='valid'), cycles, elapsed, valid, 'walk')[1], [])


if __name__ == '__main__':
    unittest.main()
