"""Run on CPU without the study archive or tracker checkpoint."""

import unittest

import numpy as np
import torch

from moving import complete, support
from repair import PatchCorrector, initialize, objective, synthetic
from replay import alternatives, median_step


class PatchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_initialize_has_no_access_to_missing_values(self):
        keep = torch.tensor([[[True, False, False, False, True, False, False]]])
        x = torch.tensor([0, 9, 9, 9, 4, 9, 9.0]).reshape(1, 1, 7, 1)
        x[~keep] = torch.nan
        filled, distance = initialize(x, keep)
        np.testing.assert_allclose(filled.flatten(), [0, 1, 2, 3, 4, 4, 4])
        np.testing.assert_array_equal(distance.flatten(), [0, 1, 2, 1, 0, 1, 2])
        with self.assertRaises(ValueError):
            initialize(x, ~keep)

    def test_channel_choice_and_minimum_pairs(self):
        flow = np.zeros((5, 4, 2), np.float32)
        flow[:, :, 0] = np.arange(5)[:, None]
        scores = np.ones_like(flow)
        scores[2, 0, 0] = 0.5  # occluded, yet confident
        methods, info = alternatives(flow, scores, np.zeros((4, 2)), PatchCorrector().eval())
        self.assertEqual(info["passed_confidence_only"], 1)
        self.assertTrue(np.isnan(methods["visibility"][1:3]).all())
        np.testing.assert_array_equal(methods["current"], methods["linear"])
        np.testing.assert_array_equal(methods["linear"], methods["repair"])
        self.assertTrue(np.isnan(median_step(flow[:, :3])).all())

    def test_zero_head_gradients_and_point_order(self):
        model = PatchCorrector()
        flow, keep, xy, target = synthetic(2, 6)
        x, gap = initialize(flow, keep)
        y = model(x, keep, gap, xy)
        torch.testing.assert_close(x, y)
        objective(y, target, keep).backward()
        self.assertGreater(model.head.weight.grad.norm().item(), 0)
        with torch.no_grad():
            model.head.weight.normal_(0, 0.1)
            model.eval()
            args = (x[:, :, :11], keep[:, :, :11], gap[:, :, :11], xy)
            order = torch.randperm(6)
            estimate = model(*args)
            torch.testing.assert_close(model(*(a[:, order] for a in args)), estimate[:, order])
            self.assertEqual(estimate.shape, (2, 6, 11, 2))

    def test_masked_outlier_cannot_change_network_input(self):
        flow, visible, _, _ = synthetic(2, 8)
        original, _ = initialize(flow, visible)
        flow[~visible] = 1e8
        torch.testing.assert_close(initialize(flow, visible)[0], original)


class ResidualTests(unittest.TestCase):
    def test_3d_interpolation_and_hold(self):
        x = np.arange(8.0)[:, None] * np.array([1, 2, -1])
        seen = np.array([0, 1, 1, 0, 0, 1, 1, 0], bool)[:, None]
        y = complete(x * seen, seen)
        np.testing.assert_allclose(y, x[[1, 1, 2, 3, 4, 5, 6, 6]])

    def test_camera_handover(self):
        x = np.tile(np.arange(20.0)[:, None], (1, 3))
        perturbed = x.copy()
        perturbed[7:13] += 20
        cameras = np.eye(2, dtype=bool)[np.arange(20) // 10]
        np.testing.assert_array_equal(complete(perturbed, cameras), perturbed)
        np.testing.assert_allclose(complete(perturbed, cameras, margin=3), x)
        np.testing.assert_array_equal(complete(x, cameras[:, :0], margin=3), x)

    def test_joint_support_precedes_duration_test(self):
        mask = np.zeros((20, 2), bool)
        mask[:10, 0] = True
        mask[6:, 1] = True
        view = {"packs": {"alltracker": (None, mask)}}
        own, pair = support([view], np.arange(20), ["a", "b"], {"a": "b", "b": "a"})
        np.testing.assert_array_equal(own[:, :, 0], mask)
        self.assertFalse(pair.any())


if __name__ == "__main__":
    unittest.main()
