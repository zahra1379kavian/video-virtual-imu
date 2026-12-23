"""Smoke run for the feature step: how many features should the pipeline pick? No real fall label is used.

The real recordings and the real feature tables are used with labels that were made here:

  random  six random people are "cases"
  single  cases chosen by one clinical measure of the test (worn sensors)
  five    cases chosen by the sum of five random measures of the test and source
  dense   cases chosen by the main direction (first principal component) of all measures of the source

Every run is scored for several feature counts at once, with the routines of evaluate.py.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[name] = '1'

import numpy as np
import pandas as pd
from scipy.stats import norm

from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev
from classification_predictio_task.algorithms.Claude_suggestion_FPF.paths import RESULTS
from . import smoke

COUNTS = [12, 15, 20, 30, 50, 0]   # 0 = every feature of the test, no picking
NOISE = .75
BLOCKS = {}


def prepare():
    """Embeddings, features and the label-free material the planted labels are made from."""
    smoke.prepare()
    ev.FEATURE_COUNT = 10 ** 9     # the feature routine then returns every feature, strongest first
    for task in ev.TASKS:
        cohort = smoke.SHARED[task]['cohort']
        for source in ['imu', 'video']:
            frame, catalog = ev.STATE['features'][source, task]
            block, _ = ev.legacy.dedup_cameras(frame.loc[cohort], catalog)
            block = block.loc[:, block.notna().sum() >= len(cohort) - 2]
            block = block.loc[:, block.nunique() > 5]
            scores = norm.ppf((block.fillna(block.median()).rank().to_numpy() - .5) / len(cohort))
            BLOCKS[source, task] = scores - scores.mean(0)


def composite(kind, source, task, rng):
    if kind == 'single':
        return smoke.SHARED[task]['scores'], smoke.SHARED[task]['planted_cohort']
    block, cohort = BLOCKS[source, task], smoke.SHARED[task]['cohort']
    if kind == 'five':
        columns = rng.choice(block.shape[1], 5, replace=False)
        value = block[:, columns] @ rng.choice([-1., 1.], 5)
    else:
        value = np.linalg.svd(block / block.std(0), full_matrices=False)[0][:, 0]
    return value / value.std(), cohort


def curve(task, y, cohort, strength=ev.STRENGTH):
    """Leave-pair-out AUC of every use and model for each feature count (one pass over the pairs)."""
    names, sources, state = np.asarray(cohort), ['imu', 'video'], ev.STATE
    rows_of, builds = {}, {}
    for source in sources:
        where = {subject: index for index, subject in enumerate(state['embedding_subjects'][source, task])}
        rows_of[source] = np.array([where[subject] for subject in cohort])
        builds[source] = ev.feature_block(*state['features'][source, task])
    everyone, correct = np.arange(len(cohort)), {}
    for case in np.flatnonzero(y == 1):
        for control in np.flatnonzero(y == 0):
            train, test = everyone[(everyone != case) & (everyone != control)], np.array([case, control])
            labels = y[train]
            scores = {}
            for source in sources:
                matrix = state['embedding'][source, task]
                a, b = ev.rotate(matrix[rows_of[source][train]], matrix[rows_of[source][test]])
                encoder = ev.ridge(a, labels, b, strength)[1]
                left, right = builds[source](names[train].tolist(), names[test].tolist(), labels)
                for count in COUNTS:
                    a, b = ev.rotate(left[:, :count or None], right[:, :count or None])
                    features = ev.ridge(a, labels, b, strength)[1]
                    scores[source, 'features', count] = features
                    scores[source, 'embedding+features', count] = (encoder + features) / 2
            for arm in ['features', 'embedding+features']:
                for count in COUNTS:
                    scores['combined', arm, count] = (scores['imu', arm, count] + scores['video', arm, count]) / 2
            for key, value in scores.items():
                correct.setdefault(key, []).append(1. if value[0] > value[1] else .5 if value[0] == value[1] else 0.)
    return [dict(task=task, modality=modality, arm=arm, count=count, auc=float(np.mean(values))) for (modality, arm, count), values in correct.items()]


def one(spec):
    kind, source, task, repeat = spec
    rng = np.random.default_rng([repeat, ev.TASKS.index(task), ['random', 'single', 'five', 'dense'].index(kind), ['imu', 'video'].index(source)])
    if kind == 'random':
        cohort = smoke.SHARED[task]['cohort']
        y = np.zeros(len(cohort), dtype=int)
        y[rng.choice(len(cohort), smoke.CASES, replace=False)] = 1
        planted = np.nan
    else:
        value, cohort = composite(kind, source, task, rng)
        latent = value + NOISE * rng.standard_normal(len(value))
        y = np.zeros(len(cohort), dtype=int)
        y[np.argsort(-latent, kind='stable')[:smoke.CASES]] = 1
        planted = ev.auc(y, value)
    return pd.DataFrame(curve(task, y, cohort)).assign(kind=kind, planted_in=source, repeat=repeat, planted_auc=planted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RESULTS / 'smoke')
    parser.add_argument('--random', type=int, default=120)
    parser.add_argument('--planted', type=int, default=40)
    parser.add_argument('--workers', type=int, default=28)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    jobs = [('random', 'imu', task, repeat) for task in ev.TASKS for repeat in range(args.random)]
    jobs += [('single', 'imu', task, repeat) for task in ev.TASKS for repeat in range(args.planted)]
    jobs += [(kind, source, task, repeat) for kind in ['five', 'dense'] for source in ['imu', 'video'] for task in ev.TASKS for repeat in range(args.planted)]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=prepare) as pool:
        table = pd.concat(list(pool.map(one, jobs, chunksize=2)), ignore_index=True)
    table.to_csv(args.output / 'smoke_feature_count.csv', index=False)
    (args.output / 'smoke_feature_count.json').write_text(json.dumps(dict(fall_labels_used=False, counts=COUNTS, noise=NOISE, cases=smoke.CASES, random_repeats=args.random, planted_repeats=args.planted, elapsed_s=time.monotonic() - started), indent=2) + '\n')
    print('finished after', round(time.monotonic() - started), 's')


if __name__ == '__main__':
    main()
