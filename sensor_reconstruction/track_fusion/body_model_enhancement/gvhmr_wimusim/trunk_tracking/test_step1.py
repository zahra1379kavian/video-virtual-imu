"""Numerical checks for sub-pixel recovery, reseeding, units, gaps and participant pairing."""
import unittest

import cv2
import numpy as np
import pandas as pd

from . import step1
from . import trunk_tracking as tracking


class TrunkTrackingTests(unittest.TestCase):
    def test_subpixel_motion_survives_reseeding(self):
        rng = np.random.default_rng(12)
        texture = cv2.GaussianBlur(rng.integers(0, 256, (180, 140), np.uint8), (3, 3), .6)
        times = np.arange(240) / 30
        shifts = .6 * np.sin(2 * np.pi * .5 * times)
        frames = np.stack([cv2.warpAffine(texture, np.array([[1, 0, shift], [0, 1, 0]], np.float32), (140, 180), flags=cv2.INTER_CUBIC) for shift in shifts])
        xy = np.zeros((len(times), 133, 2), np.float32)
        xy[:, tracking.TORSO] = np.array([[15, 20], [125, 20], [125, 160], [15, 160]])
        xy[:, :, 0] += shifts[:, None]
        usable = np.ones((len(times), 133), bool)
        tracks = tracking.lk_tracks(frames, times, xy, usable, step1.SETTINGS)
        recovered = tracks['displacement_px'][:, :, 0]
        self.assertLess(np.max(abs(recovered - shifts[:, None])), .12)
        self.assertEqual(int(tracks['reseeded'].sum()), 4)
        self.assertGreater(np.min(tracks['band_points'][1:]), 5)
        self.assertLess(np.nanmax(abs(tracks['displacement_px'][:, :, 1])), .04)

    def test_sinusoid_rms_power_and_acceleration_units(self):
        times = np.arange(1800) / 30
        lean = .3 * np.sin(2 * np.pi * .5 * times)
        displacement = np.zeros((len(times), 2, 2))
        displacement[:, 0, 0] = 200 * np.tan(np.radians(lean))
        xy = np.zeros((len(times), 133, 2))
        xy[:, [5, 6], 1] = 100
        xy[:, [11, 12], 1] = 300
        xy[:, [15, 16], 1] = 800
        metrics, signals = step1.summarize_signals(times, displacement, xy, np.ones((len(times), 133), bool))
        self.assertAlmostEqual(metrics['lean_rms_deg'], .3 / np.sqrt(2), delta=.012)
        self.assertAlmostEqual(metrics['lean_power_deg2'], .3 ** 2 / 2, delta=.002)
        self.assertAlmostEqual(metrics['lean_acceleration_rms_m_s2'], metrics['lean_rms_deg'] * np.pi / 180 * 9.80665)
        self.assertLess(abs(np.corrcoef(signals['lean_deg'][150:-150], lean[150:-150])[0, 1] - 1), .002)

    def test_gaps_cannot_be_hidden(self):
        times = np.arange(600) / 30
        signal = np.sin(times)
        signal[100:102] = np.nan
        self.assertTrue(np.isfinite(step1.fill_short_gaps(signal, times)).all())
        signal[100:107] = np.nan
        with self.assertRaisesRegex(ValueError, 'gap exceeds'):
            step1.fill_short_gaps(signal, times)
        signal[:100] = np.nan
        with self.assertRaisesRegex(ValueError, '90%'):
            step1.fill_short_gaps(signal, times)

    def test_missing_feet_do_not_discard_valid_lean(self):
        times = np.arange(900) / 30
        displacement = np.zeros((len(times), 2, 2))
        displacement[:, 0, 0] = np.sin(2 * np.pi * .5 * times)
        xy = np.zeros((len(times), 133, 2))
        xy[:, [5, 6], 1] = 100
        xy[:, [11, 12], 1] = 300
        xy[:, [15, 16]] = np.nan
        metrics, signals = step1.summarize_signals(times, displacement, xy, np.ones((len(times), 133), bool))
        self.assertGreater(metrics['lean_rms_deg'], .1)
        self.assertIsNone(metrics['pelvis_rms_mm'])
        self.assertTrue(np.isfinite(signals['lean_deg']).all())
        self.assertTrue(np.isnan(signals['pelvis_mm']).all())

    def test_bands_follow_the_torso_axis(self):
        polygon = np.array([[10, 10], [30, 10], [30, 110], [10, 110]])
        labels = tracking.band_labels(np.array([[20, 15], [20, 60], [20, 105]]), polygon)
        np.testing.assert_array_equal(labels, [0, -1, 1])

    def test_correlations_count_participants_once(self):
        records, real = [], []
        for index in range(4):
            for duplicate in range(2):
                records.append(dict(scope='eval', tracker='lk', condition='eyes_closed', camera='ch3', subject=f'Sub{index:03d}', **{name: index + duplicate * .1 for name in step1.PREDICTORS}))
            real.append(dict(task='sway', condition='eyes_closed', feature='sway_acceleration_rms_AP', subject=f'Sub{index:03d}', real=index))
        correlations = step1.correlations(pd.DataFrame(records), pd.DataFrame(real))
        selected = correlations[(correlations.scope == 'eval') & (correlations.feature == 'sway_acceleration_rms_AP')]
        self.assertTrue((selected.n == 4).all())
        np.testing.assert_allclose(selected.spearman, 1)

    def test_offline_chunks_keep_point_identity_and_boundary_displacement(self):
        import torch

        class Predictor:
            interp_shape = (180, 140)

            def __call__(self, video, queries):
                shift = video[0, :, 0, 0, 0] - video[0, 0, 0, 0, 0]
                tracks = queries[:, None, :, 1:].repeat(1, video.shape[1], 1, 1)
                tracks[:, :, :, 0] += shift[None, :, None] * .01
                return tracks, torch.ones(tracks.shape[:-1], dtype=torch.bool)

        frames = np.broadcast_to(np.arange(245, dtype=np.uint8)[:, None, None, None], (245, 180, 140, 3)).copy()
        xy = np.zeros((245, 133, 2), np.float32)
        xy[:, tracking.TORSO] = np.array([[15, 20], [125, 20], [125, 160], [15, 160]])
        tracks = tracking.cotracker_tracks(frames, xy, np.ones((245, 133), bool), Predictor(), 'cpu', step1.SETTINGS)
        np.testing.assert_allclose(tracks['displacement_px'][:, :, 0], np.broadcast_to(np.arange(245)[:, None] * .01, (245, 2)), atol=1e-5)
        np.testing.assert_array_equal(tracks['chunk_starts'], [0, 119, 238])

    def test_complex_pyramid_flow_recovers_subpixel_translation(self):
        from .phase_tracking import coefficients, phase_flow

        rng = np.random.default_rng(31)
        image = cv2.GaussianBlur(rng.uniform(0, 255, (128, 128)), (3, 3), .7)
        shifted = cv2.warpAffine(image, np.array([[1, 0, .15], [0, 1, -.1]], np.float32), (128, 128), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        flow = phase_flow(coefficients(image, step1.SETTINGS), coefficients(shifted, step1.SETTINGS), image.shape)
        measured = np.nanmedian(flow[20:-20, 20:-20], axis=(0, 1))
        np.testing.assert_allclose(measured, [.15, -.1], atol=.04)


if __name__ == '__main__':
    unittest.main()
