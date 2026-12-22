import unittest

import numpy as np
import torch
from scipy.spatial.transform import Rotation

import kinematics as k


def walk():
    t = np.arange(100) / 32
    joints = np.zeros((len(t), 12, 3))
    for index, sign in [(1, 1), (2, -1)]:
        joints[:, index] = [0, sign * 0.12, 0]
        joints[:, index + 3] = [0, sign * 0.12, -0.4]
        joints[:, index + 6] = [0, sign * 0.12, -0.8]
        joints[:, index + 9] = [0.1, sign * 0.12, -0.85]
        joints[:, [index + 6, index + 9], 0] += sign * np.sin(t[:, None] * 5) * 0.2
    joints[:, :, 0] += t[:, None]
    return t, joints, np.ones((len(t), 2))


class TestKinematics(unittest.TestCase):
    def test_world_heading_and_origin(self):
        t, joints, norms = walk()
        rotation = Rotation.from_euler("z", 1.35).as_matrix()
        moved = joints @ rotation.T + [31, 17, 12]
        a = k.observations(t, joints, False, norms)
        b = k.observations(t, moved, False, norms)
        self.assertEqual(a.shape, (len(t), k.CHANNELS["kinematics"]))
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_mirrored_feet(self):
        t, joints, norms = walk()
        mirror = joints[:, [0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10]] * [1, -1, 1]
        np.testing.assert_allclose(
            k.observations(t, joints, False, norms),
            k.observations(t, mirror, True, norms),
        )

    def test_global_motion_is_separate(self):
        t, joints, norms = walk()
        base = k.observations(t, joints, False, norms)
        joints[:, :, 0] += t[:, None] ** 2
        moved = k.observations(t, joints, False, norms)
        np.testing.assert_allclose(moved[:, 8:], base[:, 8:], atol=1e-6)
        np.testing.assert_allclose(moved[2:-2, 5] - base[2:-2, 5], 2, atol=1e-6)

    def test_bad_time(self):
        t, joints, norms = walk()
        t[8] = t[7]
        with self.assertRaises(ValueError):
            k.observations(t, joints, False, norms)

    def test_labels_no_wrap_or_overwrite(self):
        mask = np.array([1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1], bool)
        labels = k.phases(mask, radius=2)
        np.testing.assert_array_equal(labels, [2, 3, 3, 0, 1, 1, 2, 2, 3, 1, 2])
        np.testing.assert_array_equal(mask, labels == k.STILL)

    def test_transition_mask(self):
        matrix = k.transitions([np.array([0, 1, 2, 2, 3, 0])])
        np.testing.assert_allclose(matrix.sum(axis=1), 1)
        self.assertEqual(matrix[k.OFF, k.STILL], 0)
        emit = np.array(
            [[1.0, 0, 0, 0], [0.01, 0.01, 0.97, 0.01], [0.01, 0.01, 0.97, 0.01]]
        )
        prob = k.forward(emit, matrix)
        np.testing.assert_allclose(prob.sum(axis=1), 1)
        self.assertEqual(prob[1, k.STILL], 0)
        self.assertGreater(prob[2, k.STILL], 0)

    def test_complete_window_coverage(self):
        for n in (64, 65, 96, 117, 128, 305):
            x = np.arange(n * 4).reshape(n, 4)
            np.testing.assert_array_equal(k.merge(n, x[k.windows(n)]), x)

    def test_foot_control_ignores_added_inputs(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(123)
        x = rng.normal(size=(90, k.CHANNELS["kinematics"]))
        changed = x.copy()
        changed[:, 2:] += rng.normal(size=changed[:, 2:].shape)
        y = [k.phases(x[:, 0] > 0)]
        a, b = k.fit_predict([x], y, [x, changed], "foot", 10, "cpu", epochs=1)
        np.testing.assert_allclose(a, b, atol=1e-6)
        np.testing.assert_allclose(a.sum(1), 1, atol=1e-6)

    def test_binary_control_excludes_transition_labels(self):
        torch.set_num_threads(1)
        t, joints, norms = walk()
        x = k.observations(t, joints, False, norms)
        y = k.phases(np.sin(t * 6) > 0)
        (p,) = k.fit_predict([x], [y], [x], "binary", 1, "cpu", epochs=1)
        np.testing.assert_array_equal(p[:, [k.BEFORE, k.AFTER]], 0)
        np.testing.assert_allclose(p[:, [k.OFF, k.STILL]].sum(1), 1, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
