"""Leakage tests (PLAN.md Phase 1, step 6): fold-fitted steps never read the held-out participant's recorded IMU.

Every recorded-IMU read goes through `real_bank.load`. The tests record which participants are read while a
fold is fitted and compare them with the held-out list. Uses the development folds (fast, files are local).

Run:  cd VSMP_IMU && $PY -m unittest tests.test_leakage -v
"""
import unittest
from unittest import mock

import numpy as np

from sensor_reconstruction.evaluation.route_comparison import folds, manifest, real_bank


class Recorder:
    """Wraps real_bank.load and remembers the participant of every clip that is read."""

    def __init__(self, scope):
        self.subject_of = dict(zip(manifest.load('clips', scope).clip_id, manifest.load('clips', scope).subject))
        self.seen = set()
        self.original = real_bank.load

    def __call__(self, scope, clip_id):
        self.seen.add(self.subject_of[clip_id])
        return self.original(scope, clip_id)


class FoldFittedSteps(unittest.TestCase):
    scope, fold = 'dev', 2

    def setUp(self):
        self.heldout = set(folds.heldout_subjects(self.scope, self.fold))
        self.train = set(folds.training_subjects(self.scope, self.fold))
        self.assertTrue(self.heldout and not (self.heldout & self.train))

    def recorded(self, function):
        recorder = Recorder(self.scope)
        with mock.patch.object(real_bank, 'load', recorder):
            result = function()
        return recorder.seen, result

    def test_method_a_targets_use_training_participants_only(self):
        from method_a import run_grounding
        seen, fit = self.recorded(lambda: run_grounding.fit_targets(self.scope, self.fold))
        self.assertTrue(seen)
        self.assertFalse(seen & self.heldout)
        self.assertEqual(set(fit['train']), self.train)
        windows = sum(v[0] + v[1] for v in fit['windows_used'].values())
        self.assertGreater(windows, 0)

    def test_method_a_stat_and_rank_sets_are_disjoint(self):
        from method_a import grounding
        windows = np.arange(40 * 256 * 6, dtype=float).reshape(40, 256, 6)
        stat, rank = grounding.split_windows(windows, seed=5)
        self.assertFalse(set(stat[:, 0, 0]) & set(rank[:, 0, 0]))

    def test_method_a_filter_uses_training_participants_only(self):
        from method_a import quality_filter
        seen, fit = self.recorded(lambda: quality_filter.fit_fold(self.scope, self.fold))
        self.assertFalse(seen & self.heldout)
        self.assertEqual(set(fit['train']), self.train)

    def test_training_list_is_the_only_gate(self):
        """`real_bank.training_windows` returns nothing for a participant who is not in the list it is given."""
        windows, owners = real_bank.training_windows(self.scope, sorted(self.train), 'walk', 2)
        self.assertFalse(set(owners) & self.heldout)
        self.assertEqual(len(windows), len(owners))

    def test_classifier_folds_hold_each_participant_out_once(self):
        table = folds.load('eval')
        frozen = table[table.in_frozen_classifier]
        for fold in folds.fold_ids('eval'):
            train, test = set(frozen[frozen.fold != fold].subject), set(frozen[frozen.fold == fold].subject)
            self.assertFalse(train & test)
        self.assertEqual(frozen.subject.nunique(), len(frozen))


if __name__ == '__main__':
    unittest.main()
