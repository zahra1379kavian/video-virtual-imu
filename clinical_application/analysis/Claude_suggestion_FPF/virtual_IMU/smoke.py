"""Random and planted fall labels, feature-count checks and held-out encoder coverage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time
import warnings

for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev
from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU import inputs, resample
from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU.paths import LOCAL, OUTPUT
from .. import smoke, smoke_features as sizes


OUT = OUTPUT / 'smoke'
SOURCES = ['imu', 'video']
NULL, PLANTED, COUNTS_NULL = 300, 40, 120


def prepare():
    state = inputs.load(labels=False)
    for task, cohort in state['paired'].items():
        frame, catalog = state['features']['imu', task]
        name, sign = smoke.TRAITS[task]
        measure = frame.loc[cohort, catalog.index[catalog.feature.eq(name)]].mean(axis=1).dropna() * sign
        scores = norm.ppf((rankdata(measure) - .5) / len(measure))
        smoke.SHARED[task] = dict(cohort=cohort, planted_cohort=measure.index.tolist(), scores=scores)
        for source in SOURCES:
            frame, catalog = state['features'][source, task]
            block, _ = ev.legacy.dedup_cameras(frame.loc[cohort], catalog)
            block = block.loc[:, (block.notna().sum() >= len(cohort) - 2) & (block.nunique() > 5)]
            scores = norm.ppf((block.fillna(block.median()).rank().to_numpy() - .5) / len(cohort))
            sizes.BLOCKS[source, task] = scores - scores.mean(0)


def trials(task, kind, source, noise, repeats, curve):
    specs, labels = [], []
    cohort = smoke.SHARED[task]['cohort']
    if kind in ['single', 'planted']:
        cohort = smoke.SHARED[task]['planted_cohort']
    for repeat in range(repeats):
        seed = [repeat, ev.TASKS.index(task)]
        if curve:
            seed.extend([['random', 'single', 'five', 'dense'].index(kind), SOURCES.index(source)])
        else:
            seed.extend([int(noise * 100), 17 if kind == 'random' else 23])
        rng = np.random.default_rng(seed)
        y = np.zeros(len(cohort), dtype=int)
        score = np.nan
        if kind == 'random':
            y[rng.choice(len(cohort), smoke.CASES, replace=False)] = 1
        else:
            values, names = sizes.composite('single' if kind == 'planted' else kind, source, task, rng)
            assert cohort == names
            latent = values + noise * rng.standard_normal(len(cohort))
            y[np.argsort(-latent, kind='stable')[:smoke.CASES]] = 1
            score = ev.auc(y, values)
        strengths = [ev.STRENGTH]
        if kind == 'planted' and noise == smoke.NOISE[1]:
            strengths.extend(ev.SENSITIVITY)
        for strength in strengths:
            specs.append(dict(task=task, kind=kind, planted_in=source, repeat=repeat, noise=noise, C=strength, planted_auc=score, n=len(y)))
            labels.append(y)
    return cohort, specs, labels


def batches(curve):
    if curve:
        return [('random', 'imu', 0., COUNTS_NULL), ('single', 'imu', sizes.NOISE, PLANTED)] + [(kind, src, sizes.NOISE, PLANTED) for kind in ['five', 'dense'] for src in SOURCES]
    return [('random', 'imu', 0., NULL)] + [('planted', 'imu', noise, PLANTED if noise else 1) for noise in smoke.NOISE]


def simulate(pool, task, curve, workers):
    counts = sizes.COUNTS if curve else [ev.FEATURE_COUNT]
    cohorts = {}
    for args in batches(curve):
        people, specs, labels = trials(task, *args, curve)
        rows, y = cohorts.setdefault(tuple(people), ([], []))
        rows.extend(specs)
        y.extend(labels)
    frames = []
    for people, (specs, labels) in cohorts.items():
        metadata, y = pd.DataFrame(specs), np.array(labels)
        jobs = [pool.submit(resample.evaluate_pairs, task, list(people), y, metadata.C.to_numpy(), counts, i, workers * 2) for i in range(workers * 2)]
        wins, total = zip(*(job.result() for job in jobs))
        comparisons = np.sum(total, axis=0)
        np.testing.assert_array_equal(comparisons, y.sum(1) * (len(people) - y.sum(1)))
        auc = np.sum(wins, axis=0) / comparisons[:, None, None, None]
        for m, source in enumerate(SOURCES + ['combined']):
            for a, arm in enumerate(ev.ARMS):
                if curve and arm == 'embedding':
                    continue
                for j, count in enumerate(counts):
                    frames.append(metadata.assign(modality=source, arm=arm, count=count, auc=auc[:, m, a, j]))
    table = pd.concat(frames, ignore_index=True)
    if not curve:
        specs = [('random', task, i, 0., ev.STRENGTH, True) for i in range(10)]
        specs += [('planted', task, i, noise, ev.STRENGTH, True) for noise in smoke.NOISE for i in range(4 if noise else 1)]
        original = pd.concat(pool.map(smoke.one, specs), ignore_index=True)
        keys = ['task', 'kind', 'repeat', 'noise', 'C', 'modality', 'arm']
        test = original.merge(table, on=keys, validate='one_to_one')
        assert len(test) == len(original)
        np.testing.assert_allclose(test.auc_x, test.auc_y, atol=1e-12)
        table = table.merge(original[keys + ['in_sample_auc']], on=keys, how='left', validate='one_to_one')
        table = table.assign(label=table.kind, analysis='paired').drop(columns=['count', 'planted_in'])
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=20)
    parser.add_argument('--steps', nargs='+', default=['classification', 'feature_count', 'coverage'], choices=['classification', 'feature_count', 'coverage'])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    prepare()
    sources = [Path(__file__), Path(resample.__file__), Path(inputs.__file__), Path(ev.__file__), Path(smoke.__file__), Path(sizes.__file__), LOCAL / 'manifest.json']
    fingerprint = hashlib.sha256(''.join(ev.sha256(p) for p in sources).encode()).hexdigest()
    cache = LOCAL / 'smoke' / fingerprint
    cache.mkdir(parents=True, exist_ok=True)
    for step in args.steps:
        started = time.monotonic()
        if step == 'coverage':
            coverage(OUT)
            continue
        tables = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for task in ev.TASKS:
                saved = cache / f'{step}_{task}.csv'
                if saved.exists():
                    table = pd.read_csv(saved, float_precision='round_trip')
                else:
                    table = simulate(pool, task, step == 'feature_count', args.workers)
                    table.to_csv(saved.with_suffix('.tmp'), index=False)
                    saved.with_suffix('.tmp').replace(saved)
                tables.append(table)
                print(step, task, len(table), round(time.monotonic() - started), 's', flush=True)
        pd.concat(tables, ignore_index=True).to_csv(OUT / f'smoke_{step}.csv', index=False)
        config = dict(fall_labels_used=False, cases=smoke.CASES, planted_repeats=PLANTED, elapsed_s=time.monotonic() - started)
        if step == 'classification':
            config.update(null_repeats=NULL, noise=smoke.NOISE, traits=smoke.TRAITS, ridge_C=ev.STRENGTH)
        else:
            config.update(random_repeats=COUNTS_NULL, noise=sizes.NOISE, counts=sizes.COUNTS)
        name = 'smoke.json' if step == 'classification' else 'smoke_feature_count.json'
        (OUT / name).write_text(json.dumps(config, indent=2) + '\n')


def coverage(output, repeats=5):
    """Held-out rank agreement between a ridge read-out of the frozen embedding and each hand-made measure."""
    state, rows = ev.STATE, []
    for task in ev.TASKS:
        cohort = smoke.SHARED[task]['cohort']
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


if __name__ == '__main__':
    main()
