"""Smoke run: does the pipeline over-fit or under-fit? The real fall labels are never used.

It runs the real evaluation code on the real recordings with labels that were made here:

  null     six random people are called "cases"            -> every result must sit at 0.50
  planted  the six cases are chosen by one real movement   -> the result must come close to the
           measure of the test, plus noise of known size      strength that was planted
  coverage how well each frozen encoder reproduces the hand-made movement measures of the test
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
import warnings

for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[name] = '1'

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev
from classification_predictio_task.algorithms.Claude_suggestion_FPF.paths import RESULTS

CASES = 6
NOISE = [0., .75, 1.5]          # noise added to the planted measure, in standard deviations
# One standard clinical measure per test, from the worn sensors. sign +1: larger is worse.
TRAITS = {
    'walking': ('gait_speed', -1),
    'turn_360': ('turn_duration', 1),
    'sit_to_stand': ('rising_duration', 1),
    'tug': ('tug_outward_walk_duration', 1),
    'sway_eyes_open': ('sway_acceleration_rms_horizontal', 1),
    'sway_eyes_closed': ('sway_acceleration_rms_horizontal', 1),
}
SHARED = {}


def prepare():
    """Embeddings and features of everyone; the fall counts are dropped before anything else happens."""
    state = ev.load_state()
    state['labels'] = None
    ev.STATE.clear()
    ev.STATE.update(state)
    for task in ev.TASKS:
        worn, camera = state['embedding_subjects']['imu', task], set(state['embedding_subjects']['video', task])
        cohort = [subject for subject in worn if subject in camera]
        frame, catalog = state['features']['imu', task]
        name, sign = TRAITS[task]
        columns = catalog.index[catalog.feature.eq(name)]
        assert len(columns), (task, name)
        measure = frame.loc[cohort, columns].mean(axis=1) * sign
        have = measure.notna().to_numpy()
        scores = norm.ppf((rankdata(measure[have]) - .5) / have.sum())
        SHARED[task] = dict(cohort=cohort, planted_cohort=[s for s, ok in zip(cohort, have) if ok], scores=scores)


def one(spec):
    kind, task, repeat, noise, strength, people = spec
    rng = np.random.default_rng([repeat, ev.TASKS.index(task), int(noise * 100), 17 if kind == 'random' else 23])
    if kind == 'random':
        cohort = SHARED[task]['cohort']
        y = np.zeros(len(cohort), dtype=int)
        y[rng.choice(len(cohort), CASES, replace=False)] = 1
        best = np.nan
    else:
        cohort, scores = SHARED[task]['planted_cohort'], SHARED[task]['scores']
        latent = scores + noise * rng.standard_normal(len(scores))
        y = np.zeros(len(cohort), dtype=int)
        y[np.argsort(-latent, kind='stable')[:CASES]] = 1
        best = ev.auc(y, scores)
    pairs, persons = ev.evaluate_task(kind, 'paired', task, y, cohort, ev.ARMS, strength=strength, people=people)
    table = ev.pair_auc(pd.DataFrame(pairs)).reset_index()
    if people:
        inside = pd.DataFrame(persons).groupby(ev.KEYS).apparent_auc.mean().rename('in_sample_auc').reset_index()
        table = table.merge(inside, on=ev.KEYS)
    return table.assign(kind=kind, repeat=repeat, noise=noise, C=strength, planted_auc=best, n=len(cohort))


def classification(output, null_repeats, planted_repeats, workers):
    jobs = [('random', task, repeat, 0., ev.STRENGTH, repeat < 10) for repeat in range(null_repeats) for task in ev.TASKS]
    for task in ev.TASKS:
        for noise in NOISE:
            for repeat in range(1 if noise == 0 else planted_repeats):
                jobs.append(('planted', task, repeat, noise, ev.STRENGTH, repeat < 4))
                if noise == NOISE[1]:
                    jobs.extend(('planted', task, repeat, noise, strength, False) for strength in ev.SENSITIVITY)
    with ProcessPoolExecutor(max_workers=workers, initializer=prepare) as pool:
        table = pd.concat(list(pool.map(one, jobs, chunksize=2)), ignore_index=True)
    table.to_csv(output / 'smoke_classification.csv', index=False)
    return table


def coverage(output, repeats=5):
    """Held-out rank agreement between a ridge read-out of the frozen embedding and each hand-made measure."""
    prepare()
    state, rows = ev.STATE, []
    for task in ev.TASKS:
        cohort = SHARED[task]['cohort']
        for target in ['imu', 'video']:
            frame, catalog = state['features'][target, task]
            frame = frame.loc[cohort]
            everything, kept = ev.legacy.dedup_cameras(frame, catalog)
            everything = everything.loc[:, everything.notna().sum() >= len(cohort) - 4]
            everything = everything.loc[:, everything.nunique() > 5]
            values = everything.fillna(everything.median()).rank().to_numpy()
            for source in ['imu', 'video']:
                where = {subject: index for index, subject in enumerate(state['embedding_subjects'][source, task])}
                X = state['embedding'][source, task][[where[s] for s in cohort]]
                found = np.zeros((repeats, values.shape[1]))
                for repeat in range(repeats):
                    held = np.zeros_like(values, dtype=float)
                    for train, test in KFold(5, shuffle=True, random_state=repeat).split(X):
                        mean, scale = X[train].mean(0), X[train].std(0) + 1e-9
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            model = RidgeCV(alphas=np.logspace(0, 5, 11), alpha_per_target=True).fit((X[train] - mean) / scale, values[train])
                        held[test] = model.predict((X[test] - mean) / scale)
                    found[repeat] = [spearmanr(held[:, column], values[:, column])[0] for column in range(values.shape[1])]
                agreement = np.nan_to_num(found.mean(0))
                for column, value in zip(everything.columns, agreement):
                    rows.append(dict(task=task, measures_from=target, embedding=source, feature_id=column, feature=catalog.loc[column, 'feature'], agreement=value))
    table = pd.DataFrame(rows)
    table.to_csv(output / 'smoke_coverage.csv', index=False)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RESULTS / 'smoke')
    parser.add_argument('--null', type=int, default=200)
    parser.add_argument('--planted', type=int, default=30)
    parser.add_argument('--workers', type=int, default=28)
    parser.add_argument('--steps', nargs='+', default=['classification', 'coverage'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    pd.set_option('display.width', 250)
    if 'classification' in args.steps:
        table = classification(args.output, args.null, args.planted, args.workers)
        main_rows = table.loc[table.C.eq(ev.STRENGTH)]
        null = main_rows.loc[main_rows.kind.eq('random')]
        print('\nRANDOM LABELS (no signal): held-out AUC, mean over', args.null, 'runs')
        print(null.pivot_table(index='task', columns=['modality', 'arm'], values='auc').reindex(ev.TASKS).round(3).to_string())
        print('in-sample AUC with random labels:', null.in_sample_auc.mean().round(3), '| held-out:', null.auc.mean().round(3))
        planted = main_rows.loc[main_rows.kind.eq('planted')]
        print('\nPLANTED SIGNAL: held-out AUC by noise level')
        print(planted.pivot_table(index=['noise', 'task'], columns=['modality', 'arm'], values='auc').round(2).to_string())
        print(planted.groupby('noise').planted_auc.mean().round(3).to_string())
        print('classification finished after', round(time.monotonic() - started), 's', flush=True)
    if 'coverage' in args.steps:
        table = coverage(args.output)
        summary = table.groupby(['task', 'measures_from', 'embedding']).agreement.agg(measures='size', median='median', share_above_half=lambda v: (v >= .5).mean()).round(2)
        print('\nCOVERAGE: hand-made measures read out of the frozen embedding (held-out rank agreement)')
        print(summary.to_string())
    (args.output / 'smoke.json').write_text(json.dumps(dict(fall_labels_used=False, cases=CASES, noise=NOISE, traits=TRAITS, null_repeats=args.null, planted_repeats=args.planted, ridge_C=ev.STRENGTH, elapsed_s=time.monotonic() - started), indent=2) + '\n')


if __name__ == '__main__':
    main()
