"""Clock-direction and physical-invariance checks, independent of participant outcomes."""

from pathlib import Path
import tempfile
import unittest
import warnings

import numpy as np

from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.clock_conversion import clock_mapping, shift_timing
from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.common import HERE, sha256, write_json
from .test_virtual_imu import fixture
from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.virtual_imu import simulate


class ClockTests(unittest.TestCase):
    def test_reference_camera_needs_no_new_clock_fit(self):
        clip = dict(reference_camera='ch1', camera='ch1')
        result = clock_mapping(clip, Path('/no-clock-files-required'))
        self.assertEqual(result['offset_s'], 0)
        self.assertFalse(result['imu_signals_used'])

    def test_clock_direction_and_uncertainty_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clip = dict(subject='Synthetic', task='walk', condition='test', reference_camera='ch1', camera='ch5', source_video='camera5.mp4', input_sha256={'camera5.mp4': 'test-video-hash'})
            for camera, origin in [('ch1', 1000.), ('ch5', 1000.2)]:
                folder = root / ('Synthetic_walk_test_' + camera)
                folder.mkdir()
                write_json(folder / 'clock.json', dict(status='accepted', code_sha256=sha256(HERE / 'Code/GVHMR_WIMUSim/pipeline/clock_overlay.py'), video_sha256='test-video-hash', clock_origin_epoch_s=origin, uncertainty_bound_s=.02))
            result = clock_mapping(clip, root)
            self.assertAlmostEqual(result['offset_s'], .2)
            self.assertAlmostEqual(10 + result['offset_s'], 10.2)
            path = root / 'Synthetic_walk_test_ch5/clock.json'
            write_json(path, dict(status='accepted', code_sha256=sha256(HERE / 'Code/GVHMR_WIMUSim/pipeline/clock_overlay.py'), video_sha256='test-video-hash', clock_origin_epoch_s=999.8, uncertainty_bound_s=.02))
            self.assertAlmostEqual(clock_mapping(clip, root)['offset_s'], -.2)
            write_json(path, dict(status='accepted', code_sha256=sha256(HERE / 'Code/GVHMR_WIMUSim/pipeline/clock_overlay.py'), video_sha256='test-video-hash', clock_origin_epoch_s=1000., uncertainty_bound_s=.09))
            with self.assertRaisesRegex(ValueError, 'uncertainty'):
                clock_mapping(clip, root)

    def test_time_origin_does_not_change_simulated_physics(self):
        warnings.filterwarnings('ignore', message='Gimbal lock detected.*')
        motion = fixture()
        elapsed = motion['times'] - motion['times'][0]
        motion['translation'][:, 2] = .4 * elapsed ** 2
        motion['rotations'][:, 0, 1] = .2 * elapsed ** 2
        target = motion['times'][0] + .013 + np.arange(480) / 128
        original_times = motion['times'].copy()
        timing = dict(model_timestamps=motion['times'], source_timestamps=motion['times'].copy(), source_pose_indices=np.arange(len(motion['times'])))
        shifted = shift_timing(timing, -.23333334922790527)
        np.testing.assert_array_equal(timing['model_timestamps'], original_times)
        np.testing.assert_array_equal(shifted['source_timestamps'], timing['source_timestamps'])
        np.testing.assert_array_equal(shifted['source_pose_indices'], timing['source_pose_indices'])
        _, first, _, _ = simulate(motion, target_times=target)
        _, second, _, _ = simulate(motion | dict(times=shifted['model_timestamps']), target_times=target - .23333334922790527)
        for sid in first:
            for signal in ['acceleration', 'gyroscope', 'orientation', 'position']:
                np.testing.assert_allclose(first[sid][signal], second[sid][signal], atol=1e-7, rtol=0)


if __name__ == '__main__':
    unittest.main()
