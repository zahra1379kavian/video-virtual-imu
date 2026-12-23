"""Check site placement, window boundaries and equivalence of the repeated fits to the original FPF code."""

import unittest

import numpy as np
import pandas as pd

from .. import evaluate as ev, signals
from . import evaluate, inputs, prepare, resample


class RunIdentity(unittest.TestCase):
    def test_reject_other_source(self):
        other = 'GVHMR + WIMUSim' if inputs.SOURCE == 'paper_alltracker' else 'AllTracker four-candidate waveform-loss router'
        inputs.check_source(dict(root='/replay', reconstruction=inputs.METHOD))
        with self.assertRaises(ValueError):
            inputs.check_source(dict(root='/replay', reconstruction=other))
        with self.assertRaises(ValueError):
            inputs.check_source(dict(root='/unknown'))

    def test_evaluator_hashes(self):
        hashes = evaluate.code_hashes()
        self.assertEqual(hashes['evaluate.py'], ev.sha256(ev.__file__))
        self.assertEqual(hashes['virtual_IMU/evaluate.py'], ev.sha256(evaluate.__file__))


class VirtualSignals(unittest.TestCase):
    def test_all_sites(self):
        self.assertEqual(len(set(prepare.SITES)), 15)
        values = np.arange(1., 16.)
        data = np.broadcast_to(values[None, :, None], (1280, 15, 3))
        frames = prepare.windows(data, 128, False)
        self.assertEqual(frames.shape, (1, 4, 3, 200, 22, 1))
        for i, sites in enumerate(prepare.GROUPS):
            nodes = [prepare.JOINTS[site] for site in sites]
            self.assertEqual(len(set(nodes)), signals.MAXIMUM_SITES)
            for site, node in zip(sites, nodes):
                expected = values[prepare.SITES.index(site)]
                np.testing.assert_allclose(frames[0, i, :, :, node], expected, atol=.02)
            self.assertFalse(np.delete(frames[0, i], nodes, axis=2).any())
        self.assertFalse(np.delete(frames[0, 3], prepare.JOINTS['Lumbar'], axis=2).any())

    def test_original_lumbar_and_tail_rule(self):
        rng = np.random.default_rng(12)
        data = rng.normal(size=(2750, 15, 3))
        result = prepare.windows(data, 128, False)
        lumbar = {'Lumbar': data[:, prepare.SITES.index('Lumbar')]}
        expected, _ = signals.recording_windows(np.arange(len(data)) / 128, lumbar, np.ones(len(data)), ['Lumbar'], 128)
        np.testing.assert_array_equal(result[:, 3], expected)
        self.assertEqual(len(result), 3)

    def test_short_clip(self):
        data = np.random.default_rng(13).normal(size=(275, 15, 3))
        self.assertEqual(len(prepare.windows(data, 128, False)), 0)
        frames = prepare.windows(data, 128, True)
        self.assertEqual(len(frames), 1)
        period = len(signals.to_model_rate(data))
        np.testing.assert_array_equal(frames[:, :, :, :-period], frames[:, :, :, period:])


class RepeatedFits(unittest.TestCase):
    def test_against_original(self):
        rng = np.random.default_rng(17)
        cohort = [f'P{i}' for i in range(12)]
        task = 'walking'
        state = dict(embedding={}, embedding_subjects={}, features={})
        for source in ['imu', 'video']:
            key = source, task
            state['embedding'][key] = rng.normal(size=(12, 512))
            state['embedding_subjects'][key] = cohort
            frame = pd.DataFrame(rng.normal(size=(12, 48)), index=cohort)
            frame.iloc[:4, ::5] = np.nan
            catalog = pd.DataFrame('', index=frame.columns, columns=ev.legacy.CONSTRUCT_KEYS)
            catalog['feature'] = np.arange(48) % (35 if source == 'video' else 48)
            catalog['channel'] = ['ch1'] * 35 + ['ch2'] * 13
            state['features'][key] = frame, catalog
        old = ev.STATE.copy()
        ev.STATE.clear()
        ev.STATE.update(state)
        try:
            strengths = [1., .01, 100.]
            labels = np.stack([rng.permutation([1] * 4 + [0] * 8) for _ in strengths])
            wins, total = resample.evaluate_pairs(task, cohort, labels, strengths, [20])
            for i, (y, strength) in enumerate(zip(labels, strengths)):
                pairs, _ = ev.evaluate_task('test', 'paired', task, y, cohort, ev.ARMS, strength, people=False)
                reference = ev.pair_auc(pd.DataFrame(pairs)).unstack('arm').droplevel(['label', 'analysis', 'task'])
                np.testing.assert_array_equal(wins[i, :, :, 0] / total[i], reference.loc[['imu', 'video', 'combined'], ev.ARMS])
        finally:
            ev.STATE.clear()
            ev.STATE.update(old)


if __name__ == '__main__':
    unittest.main()
