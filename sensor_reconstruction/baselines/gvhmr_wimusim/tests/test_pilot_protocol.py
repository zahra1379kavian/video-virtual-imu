"""Checks for cohort separation, pooled event definitions and numerical agreement."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.common import write_csv, write_json
from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.pilot import person_boxes
from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.report_pilot import agreement, primary_features, report
from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.classify_reconstruction import fit_predictions


class ProtocolTests(unittest.TestCase):
    def test_classifier_test_values_do_not_fit_preprocessing(self):
        train = np.array([[0., 1], [1., np.nan], [2., 1], [3., 2], [4., 2], [5., np.nan]])
        labels = np.array([0, 0, 0, 1, 1, 1])
        original, changed = fit_predictions(train, labels, train, train + 1000)
        repeated = fit_predictions(train, labels, train)[0]
        np.testing.assert_allclose(original, repeated, atol=1e-12)
        same_a, same_b = fit_predictions(train, labels, train, train.copy())
        np.testing.assert_array_equal(same_a, same_b)

    def test_absolute_agreement_penalizes_systematic_bias(self):
        actual = np.arange(1, 6)
        self.assertAlmostEqual(agreement(actual, actual)['icc_a1'], 1)
        shifted = agreement(actual, actual + 1)
        self.assertAlmostEqual(shifted['icc_a1'], 5 / 6)
        self.assertAlmostEqual(shifted['pearson_r'], 1)
        self.assertAlmostEqual(shifted['bias'], 1)
        self.assertAlmostEqual(shifted['loa_lower'], 1)

    def test_optional_missing_face_keeps_head_in_crop(self):
        xy = np.zeros((1, 23, 2)) + [100, 200]
        xy[0, :5] = np.nan
        xy[0, [5, 6]] = [100, 150]
        xy[0, [11, 12]] = [100, 250]
        box = person_boxes(xy)[0]
        self.assertEqual(box[1], 90)
        self.assertTrue(np.isfinite(box).all())

    def test_main_report_rejects_pilot_participant(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / 'clip'
            folder.mkdir()
            write_json(folder / 'clip.json', dict(subject='Sub029'))
            with self.assertRaisesRegex(ValueError, 'stay separate'):
                report([folder], Path(temporary) / 'report', 'main')

    def test_pooled_variability_uses_only_complete_existing_cycles(self):
        with tempfile.TemporaryDirectory() as temporary:
            folders = []
            for index in range(2):
                folder = Path(temporary) / str(index)
                (folder / 'comparison').mkdir(parents=True)
                write_json(folder / 'clip.json', dict(subject='Sub029', task='walk'))
                write_json(folder / 'comparison/report.json', {})
                observations = [dict(feature='stride_time', side=side, value=value, start_s=index * 100 + j, end_s=index * 100 + j + value) for side in ['left', 'right'] for j, value in enumerate([1., 1.1, 1.2])]
                for source in ['real', 'simulated']:
                    write_csv(folder / f'comparison/{source}_temporal.csv', observations)
                    write_csv(folder / f'comparison/{source}_strides.csv', [], ['status'])
                folders.append(folder)
            expected = 100 * np.std([1, 1.1, 1.2] * 2, ddof=1) / 1.1
            rows = primary_features(folders)
            row = next(row for row in rows if row['feature'] == 'stride_time_cv')
            self.assertAlmostEqual(row['real'], expected)
            self.assertEqual(row['real_n'], 12)
            short = next(row for row in primary_features(folders[:1]) if row['feature'] == 'stride_time_cv')
            self.assertIsNone(short['real'])


if __name__ == '__main__':
    unittest.main()
