"""Physical and timing checks independent of participant motion and licensed assets."""

import json
from pathlib import Path
import tempfile
import unittest
import warnings

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.virtual_imu import SENSORS, WORLD_FROM_SMPL, export_hdf5, sample_motion, simulate, stabilize_feet, validate_motion
from extract_imu_features import load_trial
from imu_feature_math import world_acceleration


def fixture():
    times = 7.3 + np.arange(121) / 30
    parents = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])
    rest = np.array([[0,.95,0], [.1,.9,0], [-.1,.9,0], [0,1.1,0], [.1,.5,0], [-.1,.5,0], [0,1.25,0], [.1,.1,0], [-.1,.1,0], [0,1.4,0], [.1,.05,.15], [-.1,.05,.15], [0,1.5,0], [.1,1.45,0], [-.1,1.45,0], [0,1.7,0], [.25,1.45,0], [-.25,1.45,0], [.55,1.45,0], [-.55,1.45,0], [.8,1.45,0], [-.8,1.45,0]])
    return dict(times=times, translation=np.zeros((len(times), 3)), rotations=np.zeros((len(times), 22, 3)), rest=rest, parents=parents)


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        warnings.filterwarnings('ignore', message='Gimbal lock detected.*')

    def test_coordinate_handedness(self):
        np.testing.assert_allclose(WORLD_FROM_SMPL @ [0, 1, 0], [0, 0, 1])
        np.testing.assert_allclose(WORLD_FROM_SMPL @ [0, 0, 1], [1, 0, 0])
        self.assertAlmostEqual(np.linalg.det(WORLD_FROM_SMPL), 1)

    def test_stationary_gravity_and_quaternion_convention(self):
        times, sensors, _, _ = simulate(fixture(), cutoff=None)
        self.assertEqual(set(sensors), set(SENSORS))
        for sensor in sensors.values():
            np.testing.assert_allclose(world_acceleration(sensor['acceleration'], sensor['orientation']), 0, atol=1e-9)
            np.testing.assert_allclose(sensor['gyroscope'], 0, atol=1e-10)
            np.testing.assert_allclose(np.linalg.norm(sensor['orientation'], axis=1), 1, atol=1e-12)

    def test_constant_world_acceleration(self):
        motion = fixture()
        elapsed = motion['times'] - motion['times'][0]
        motion['translation'][:, 2] = .5 * 1.7 * elapsed ** 2
        _, sensors, _, _ = simulate(motion, cutoff=None)
        sensor = sensors['6360']
        acceleration = world_acceleration(sensor['acceleration'], sensor['orientation'])
        np.testing.assert_allclose(acceleration[4:-4], np.tile([1.7, 0, 0], (len(acceleration) - 8, 1)), atol=1e-8)

    def test_rotation_and_centripetal_acceleration(self):
        motion = fixture()
        motion['rotations'][:, 0, 1] = .8 * (motion['times'] - motion['times'][0])
        _, sensors, _, joints = simulate(motion, cutoff=None)
        sensor = sensors['6360']
        gyro_world = Rotation.from_quat(sensor['orientation'][:, [1,2,3,0]]).apply(sensor['gyroscope'])
        np.testing.assert_allclose(gyro_world[4:-4], np.tile([0,0,.8], (len(gyro_world) - 8,1)), atol=1e-9)
        expected = -.8 ** 2 * (sensor['position'] - joints[:, 0])
        expected[:, 2] = 0
        actual = world_acceleration(sensor['acceleration'], sensor['orientation'])
        np.testing.assert_allclose(actual[4:-4], expected[4:-4], atol=2e-5)

    def test_irregular_source_timestamps_preserve_acceleration(self):
        motion = fixture()
        motion['times'][1:-1] += .003 * np.sin(np.arange(119))
        elapsed = motion['times'] - motion['times'][0]
        motion['translation'][:, 2] = .5 * elapsed ** 2
        _, sensors, _, _ = simulate(motion, cutoff=None)
        values = sensors['6360']
        acceleration = world_acceleration(values['acceleration'], values['orientation'])
        np.testing.assert_allclose(acceleration[4:-4, 0], 1, atol=1e-8)
        with self.assertRaisesRegex(ValueError, 'regular'):
            sample_motion(motion, cutoff=6)

    def test_angular_acceleration_has_no_frame_boundary_impulses(self):
        motion = fixture()
        elapsed = motion['times'] - motion['times'][0]
        motion['rotations'][:, 0, 1] = .5 * .4 * elapsed ** 2
        times, sensors, _, joints = simulate(motion, cutoff=None)
        sensor = sensors['6360']
        radius = sensor['position'] - joints[:, 0]
        radius[:, 2] = 0
        omega = .4 * (times - times[0])
        expected = -(omega ** 2)[:, None] * radius + np.cross(np.tile([0, 0, .4], (len(times), 1)), radius)
        actual = world_acceleration(sensor['acceleration'], sensor['orientation'])
        np.testing.assert_allclose(actual[64:-64], expected[64:-64], atol=3e-5)

    def test_rejects_millimetres_and_time_gaps(self):
        motion = fixture()
        motion['rest'] *= 1000
        with self.assertRaisesRegex(ValueError, 'metres'):
            validate_motion(**motion)
        motion = fixture()
        motion['times'][60:] += .3
        with self.assertRaisesRegex(ValueError, 'gaps'):
            validate_motion(**motion)

    def test_exact_target_clock_and_no_extrapolation(self):
        motion = fixture()
        target = 7.303 + np.arange(400) / 128
        actual, _, _, _ = sample_motion(motion, cutoff=None, target_times=target)
        np.testing.assert_array_equal(actual, target)
        with self.assertRaisesRegex(ValueError, 'inside'):
            sample_motion(motion, cutoff=None, target_times=target - 2)

    def test_stationary_correction_preserves_unselected_motion(self):
        motion = fixture()
        motion['rotations'][:, 7, 1] = .03 * np.sin(np.arange(len(motion['times'])))
        probability = np.zeros((len(motion['times']), 6))
        probability[30:70, :2] = 1
        corrected, counts = stabilize_feet(motion, probability)
        np.testing.assert_array_equal(corrected['rotations'][:30], motion['rotations'][:30])
        np.testing.assert_allclose(corrected['rotations'][33:67, 7], np.tile(corrected['rotations'][40, 7], (34, 1)), atol=1e-10)
        np.testing.assert_array_equal(corrected['rotations'][:, 8], motion['rotations'][:, 8])
        np.testing.assert_array_equal(corrected['translation'], motion['translation'])
        self.assertEqual(counts[8], 0)

    def test_native_hdf5_roundtrip(self):
        times, sensors, _, _ = simulate(fixture(), cutoff=None)
        with tempfile.TemporaryDirectory() as folder:
            reference, output = Path(folder) / 'reference.h5', Path(folder) / 'simulated.h5'
            with h5py.File(reference, 'w') as handle:
                handle.attrs.update(imu_source=str(reference), subject='fixture', task='walk', condition='6min', status='valid', cut_elapsed_s=3., alignment_metadata=json.dumps(dict(id='fixture_walk', subject='fixture', task='walk', condition='6min')))
                for name, data in dict(Time=10 ** 12 + np.rint((times-times[0])*1e6).astype(np.int64), u=times-times[0]+3, timestamps=times, source_sample_index=np.arange(len(times)), valid=np.ones(len(times),bool)).items():
                    handle.create_dataset('Native/' + name, data=data)
                sensor = handle.create_group('Native/Sensors/6360')
                sensor.attrs['position'] = 'Lumbar'
                sensor.create_dataset('Accelerometer', data=np.tile([0.,0,9.80665], (len(times),1)))
                sensor.create_dataset('Gyroscope', data=np.zeros((len(times),3)))
            export_hdf5(output, times, sensors, reference, dict(test_fixture=True))
            loaded = load_trial(output)
            np.testing.assert_array_equal(loaded['video_t'], times)
            self.assertEqual(loaded['status'], 'simulated_unvalidated')
            self.assertEqual(len(loaded['sensors']), 15)
            self.assertTrue(loaded['valid'][len(times)//2])
            self.assertFalse(loaded['valid'][0])
            np.testing.assert_allclose(loaded['sensors']['6360']['values']['Accelerometer'], sensors['6360']['acceleration'])


if __name__ == '__main__':
    unittest.main()
