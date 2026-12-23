"""Checks that use invented numbers only. No participant recording and no fall label is read."""

import os
import unittest

for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(name, '1')

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import evaluate, pose, signals


def invented_state(rng, people=40, signal=0., tasks=('walking', 'tug')):
    names = [f'P{index:02d}' for index in range(people)]
    y = np.zeros(people, dtype=int)
    y[rng.choice(people, 8, replace=False)] = 1
    state = dict(embedding={}, embedding_subjects={}, features={})
    for source in ['imu', 'video']:
        for task in tasks:
            values = rng.standard_normal((people, 512))
            values[:, :40] += signal * y[:, None]
            state['embedding'][source, task] = values
            state['embedding_subjects'][source, task] = list(names)
    return state, names, y


def run(state, names, y, task='walking', analysis='paired'):
    evaluate.STATE.clear()
    evaluate.STATE.update(state)
    pairs, persons = evaluate.evaluate_task('invented', analysis, task, y, names, ['embedding'])
    return pd.DataFrame(pairs), pd.DataFrame(persons)


def scores(persons, modality):
    rows = persons.loc[persons.modality.eq(modality)]
    return dict(zip(rows.subject, rows.probability))


def pair_auc(pairs, modality):
    return float(evaluate.pair_auc(pairs).xs(modality, level='modality').iloc[0])


class Signals(unittest.TestCase):
    def test_sites_and_joints(self):
        self.assertEqual(len(set(signals.SITE_TO_JOINT.values())), len(signals.SITE_TO_JOINT))
        self.assertEqual([signals.SITE_TO_JOINT[site] for site in signals.CORE], [9, 11, 3, 7])
        self.assertLessEqual(len(signals.CORE), signals.MAXIMUM_SITES)
        for site in ['Left Hand', 'Right Lower Leg']:   # would share a joint with another sensor
            self.assertNotIn(site, signals.SITE_TO_JOINT)
        with self.assertRaises(ValueError):
            signals.recording_windows(np.arange(10.), {}, np.ones(10, dtype=bool), list(signals.SITE_TO_JOINT)[:6], 128.)

    def test_window_rule(self):
        block = np.arange(430 * 2, dtype=float).reshape(430, 2)
        pieces = signals.cut_windows(block)                             # 43 s: two windows and one from the end
        self.assertEqual([len(piece) for piece in pieces], [200, 200, 200])
        np.testing.assert_array_equal(pieces[2], block[230:430])
        self.assertEqual(len(signals.cut_windows(block[:400])), 2)     # exact multiple: no extra window
        short = signals.cut_windows(block[:150])                        # under 10 s: repeated to 10 s
        self.assertEqual(len(short), 1)
        np.testing.assert_array_equal(short[0][150:], block[:50])
        self.assertEqual(len(signals.cut_windows(block[:50])), 0)      # under 3 s: not used

    def test_resampling_keeps_the_ends(self):
        steady = np.tile([0., 0., 9.8], (128 * 12, 1))
        np.testing.assert_allclose(signals.to_model_rate(steady, 128.), np.tile([0., 0., 9.8], (240, 1)), atol=.01)   # the old zero padding gave errors of 4 m/s^2

    def test_blocks_stop_at_gaps_and_bad_samples(self):
        times = np.r_[np.arange(10), 20 + np.arange(10)] / 128
        valid = np.ones(20, dtype=bool)
        valid[3] = False
        self.assertEqual(signals.valid_blocks(times, valid), [(0, 3), (4, 10), (10, 20)])

    def test_signal_goes_to_the_named_joint_only(self):
        samples = 128 * 12
        times = np.arange(samples) / 128
        lumbar = np.tile([0., 0., 9.8], (samples, 1))
        windows, seconds = signals.recording_windows(times, {'Lumbar': lumbar}, np.ones(samples, dtype=bool), ['Lumbar'], 128.)
        self.assertEqual(windows.shape, (2, 3, 200, 22, 1))
        self.assertAlmostEqual(seconds, 12.)
        self.assertAlmostEqual(float(windows[0, 2, 0, 9, 0]), 9.8, places=2)   # first sample is not bent
        self.assertAlmostEqual(float(windows[1, 2, 199, 9, 0]), 9.8, places=2)
        others = np.delete(windows, 9, axis=3)
        self.assertEqual(float(np.abs(others).max()), 0.)


class Pose(unittest.TestCase):
    @staticmethod
    def person(frames, hidden=()):
        rng = np.random.default_rng(5)
        body = np.concatenate([rng.uniform(100, 900, (frames, 17, 2)), np.ones((frames, 17, 1))], axis=-1)
        for start, stop in hidden:
            body[start:stop] = 0
        return body

    def test_visible_stretches(self):
        body = self.person(500, hidden=[(120, 130), (400, 440)])   # 10 hidden frames are bridged, 40 are not
        self.assertEqual(pose.visible_runs(body), [(0, 400)])      # the last 60 frames are under 3 s
        body[:, :3, 2] = 0                                         # 14 of 17 joints: person not counted as seen
        self.assertEqual(pose.visible_runs(body), [])

    def test_video_window_rule(self):
        pieces = pose.windows(self.person(600))                    # 20 s: two windows and one from the end
        self.assertEqual([len(piece) for piece in pieces], [243, 243, 243])
        self.assertEqual([len(piece) for piece in pose.windows(self.person(150))], [150])   # short stretch: kept as it is
        self.assertEqual(pose.windows(self.person(80)), [])
        pieces = pose.windows(self.person(500, hidden=[(120, 130)]))
        self.assertTrue(all(piece[..., 2].mean() >= pose.MINIMUM_USABLE for piece in pieces))
        self.assertEqual(float(np.abs(pieces[0][120:130]).max()), 0.)   # hidden frames stay zero
        self.assertLessEqual(float(np.abs(pieces[0][..., :2]).max()), 1.)

    def test_joint_layout(self):
        coco = np.zeros((1, 17, 2))
        coco[0, 11], coco[0, 12] = [0, 10], [4, 10]      # left hip, right hip
        coco[0, 5], coco[0, 6] = [0, 2], [4, 2]          # shoulders
        coco[0, 16] = [5, 20]                            # right ankle
        body = pose.coco_to_h36m(coco)
        np.testing.assert_array_equal(body[0, 0], [2, 10])   # pelvis is the middle of the hips
        np.testing.assert_array_equal(body[0, 8], [2, 2])    # neck base is the middle of the shoulders
        np.testing.assert_array_equal(body[0, 7], [2, 6])    # spine is half way
        np.testing.assert_array_equal(body[0, 3], [5, 20])   # right ankle


def invented_features(rng, people=40, count=60):
    names = [f'P{index:02d}' for index in range(people)]
    frame = pd.DataFrame(rng.standard_normal((people, count)), index=names, columns=[f'f{index:02d}' for index in range(count)])
    catalog = pd.DataFrame({key: '' for key in evaluate.legacy.CONSTRUCT_KEYS}, index=frame.columns)
    catalog['feature'], catalog['channel'] = frame.columns, pd.Series(np.nan, index=frame.columns, dtype=object)
    return frame, catalog, names


class Features(unittest.TestCase):
    def test_features_are_picked_from_the_training_people_only(self):
        rng = np.random.default_rng(6)
        frame, catalog, names = invented_features(rng)
        y = np.r_[np.ones(6), np.zeros(32)].astype(int)
        train, test = names[:38], names[38:]
        frame.loc[train, 'f07'] += 3. * y                      # a real difference in one feature
        build = evaluate.feature_block(frame, catalog)
        picked = build.names(train, y)
        self.assertEqual(len(picked), evaluate.FEATURE_COUNT)
        self.assertEqual(picked[0], 'f07')
        other = frame.copy()
        other.loc[test] = 1000.                                 # the held-out people change completely
        again = evaluate.feature_block(other, catalog)
        self.assertEqual(again.names(train, y), picked)
        np.testing.assert_array_equal(again(train, test, y)[0], build(train, test, y)[0])
        self.assertNotEqual(build.names(train, rng.permutation(y)), picked)   # other labels, other features

    def test_a_perfect_separator_is_first(self):
        rng = np.random.default_rng(7)
        frame, catalog, names = invented_features(rng)
        y = np.r_[np.ones(6), np.zeros(34)].astype(int)
        frame['f11'] = y.astype(float)                          # two values, no spread inside a group
        self.assertEqual(evaluate.feature_block(frame, catalog).names(names, y)[0], 'f11')

    def test_the_camera_copy_most_training_people_have_is_kept(self):
        rng = np.random.default_rng(8)
        frame, catalog, names = invented_features(rng, count=30)
        catalog.loc[['f00', 'f01'], 'feature'] = 'same measure'  # one measure seen by two cameras
        catalog.loc['f00', 'channel'], catalog.loc['f01', 'channel'] = 'ch1', 'ch2'
        frame.loc[names[:5], 'f00'] = np.nan                    # camera 1 misses five people
        y = np.r_[np.ones(6), np.zeros(34)].astype(int)
        picked = evaluate.feature_block(frame, catalog).names(names, y, count=30)
        self.assertIn('f01', picked)
        self.assertNotIn('f00', picked)
        self.assertEqual(len(picked), 29)


class Classifier(unittest.TestCase):
    def test_auc_matches_reference(self):
        rng = np.random.default_rng(0)
        truth = rng.integers(0, 2, 60)
        score = np.round(rng.standard_normal(60), 1)  # rounded, so ties occur
        self.assertAlmostEqual(evaluate.auc(truth, score), roc_auc_score(truth, score), places=12)
        self.assertTrue(np.isnan(evaluate.auc(np.zeros(5), np.arange(5))))

    def test_rotation_loses_nothing(self):
        rng = np.random.default_rng(1)
        train, test = rng.standard_normal((27, 512)), rng.standard_normal((13, 512))
        y = np.r_[np.ones(5), np.zeros(22)].astype(int)
        mean, scale = train.mean(0), train.std(0)
        plain = [(part - mean) / scale / np.sqrt(512) for part in (train, test)]
        for strength in [.01, 1., 100.]:
            direct = evaluate.ridge(plain[0], y, plain[1], strength)[1]
            rotated = evaluate.ridge(*[evaluate.rotate(train, test)[0], y, evaluate.rotate(train, test)[1]], strength)[1]
            np.testing.assert_allclose(direct, rotated, atol=2e-4)

    def test_a_held_out_label_is_never_read(self):
        rng = np.random.default_rng(2)
        state, names, y = invented_state(rng, signal=.5)
        before = scores(run(state, names, y, analysis='imu_all')[1], 'imu')
        flipped = y.copy()
        flipped[0] = 1 - flipped[0]
        after = scores(run(state, names, flipped, analysis='imu_all')[1], 'imu')
        self.assertAlmostEqual(before[names[0]], after[names[0]], places=12)   # own label unused when held out
        self.assertNotAlmostEqual(before[names[1]], after[names[1]], places=6)  # but it trains the other models

    def test_one_task_and_one_source_per_model(self):
        rng = np.random.default_rng(3)
        state, names, y = invented_state(rng, signal=.5)
        pairs, persons = run(state, names, y)
        other = {key: value.copy() for key, value in state['embedding'].items()}
        other['imu', 'tug'] = rng.standard_normal((40, 512))       # another task changes
        other['video', 'walking'] = rng.standard_normal((40, 512))  # the other source changes
        pairs_again, again = run(state | dict(embedding=other), names, y)
        self.assertEqual(scores(persons, 'imu'), scores(again, 'imu'))
        self.assertEqual(pair_auc(pairs, 'imu'), pair_auc(pairs_again, 'imu'))
        self.assertNotEqual(scores(persons, 'video'), scores(again, 'video'))
        both, worn, camera = scores(again, 'combined'), scores(again, 'imu'), scores(again, 'video')
        for name in names:
            self.assertAlmostEqual(both[name], (worn[name] + camera[name]) / 2, places=12)

    def test_signal_is_found_and_noise_is_not(self):
        rng = np.random.default_rng(4)
        state, names, y = invented_state(rng, signal=1.)
        self.assertGreater(pair_auc(run(state, names, y, analysis='imu_all')[0], 'imu'), .9)
        held_out, in_sample = [], []
        for _ in range(12):
            state, names, y = invented_state(rng, signal=0.)
            pairs, persons = run(state, names, y, analysis='imu_all')
            held_out.append(pair_auc(pairs, 'imu'))
            in_sample.append(persons.apparent_auc.mean())
        self.assertTrue(.4 < np.mean(held_out) < .6, np.mean(held_out))
        # Pure noise still looks perfect on the people the model was fitted to.
        self.assertGreater(np.mean(in_sample), .95)
        print('\ninvented noise, 12 data sets: leave-pair-out AUC', round(float(np.mean(held_out)), 3), '| in-sample AUC', round(float(np.mean(in_sample)), 3))

    def test_pair_auc_counts_ties_as_half(self):
        pairs = pd.DataFrame(dict(label='x', analysis='a', task='t', modality='imu', arm='embedding', case=['a', 'a', 'b', 'b'], control=['c', 'd', 'c', 'd'], p_case=[.9, .5, .2, .7], p_control=[.1, .5, .6, .3]))
        self.assertAlmostEqual(pair_auc(pairs, 'imu'), (1 + .5 + 0 + 1) / 4)


if __name__ == '__main__':
    unittest.main()
