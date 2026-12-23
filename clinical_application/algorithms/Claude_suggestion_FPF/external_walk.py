"""Walking only: a classifier trained on another cohort (LTMM) and applied unchanged here.

LTMM (PhysioNet) holds laboratory walks of 35 older adults with two or more falls in the past
year and 38 without, recorded with one lower-back sensor. The same frozen UniMTS encoder turns
each walk into an embedding, a ridge model learns faller versus non-faller there, and that
finished model scores the local walking embeddings. Nothing is fitted on the local people.
"""

import argparse
import json
import os
from pathlib import Path
import re

for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(name, '1')

import numpy as np
import pandas as pd

from classification_predictio_task.algorithms.ssl_tug_transfer import evaluate as legacy
from . import evaluate, signals
from .embed import COLUMNS
from .paths import DATA_ROOT, LOCAL, LTMM


G = 9.80665


def read_ltmm(header):
    """One LabWalks record -> time (s) and lower-back acceleration (m/s^2) as forward, left, up."""
    lines = header.read_text().splitlines()
    name, channels, rate, count = lines[0].split()[:4]
    if int(channels) != 6 or float(rate) != 100:
        raise ValueError(f'{header.name}: unexpected record layout.')
    specs = [line.split() for line in lines[1:7]]
    labels = [spec[-1] for spec in specs]
    if labels[:3] != ['v-acceleration', 'ml-acceleration', 'ap-acceleration'] or any(spec[1] != '16' for spec in specs):
        raise ValueError(f'{header.name}: unexpected channels {labels}.')
    digital = np.fromfile(header.with_suffix('.dat'), dtype='<i2').reshape(-1, 6)
    if len(digital) != int(count) or (digital == -32768).any():
        raise ValueError(f'{header.name}: missing samples.')
    gains = [re.fullmatch(r'([^()]+)\(([^()]+)\)/(.*)', spec[2]).groups() for spec in specs[:3]]
    if any(unit != 'g' for _, _, unit in gains):
        raise ValueError(f'{header.name}: acceleration is not in g.')
    physical = (digital[:, :3] - np.array([float(base) for _, base, _ in gains])) / np.array([float(gain) for gain, _, _ in gains]) * G
    vertical, sideways, forward = physical.T
    if vertical.mean() < 0:   # gravity reads positive on the up axis, as in the local recordings
        vertical = -vertical
    return np.arange(len(digital)) / 100., np.column_stack([forward, sideways, vertical]), name


def prepare(args):
    from .encoder import embed, load_encoder
    model = load_encoder()
    rows = []
    for header in sorted((LTMM / 'LabWalks').glob('*_base.hea')):
        times, acceleration, name = read_ltmm(header)
        windows, seconds = signals.recording_windows(times, {'Lumbar': acceleration}, np.ones(len(times), dtype=bool), ['Lumbar'], 100.)
        vectors = embed(model, windows)
        rows.append(dict(subject=name.split('_')[0], faller=int(name.startswith('fl')), windows=len(vectors), seconds=seconds, up_mean=float(acceleration[:, 2].mean())) | dict(zip(COLUMNS, vectors.mean(0).astype(float))))
    table = pd.DataFrame(rows)
    assert table.subject.is_unique and table.windows.gt(0).all()
    table.to_csv(LTMM / 'embeddings_lumbar.csv', index=False)
    print(table.groupby('faller').agg(people=('subject', 'size'), windows=('windows', 'sum'), seconds=('seconds', 'median'), up=('up_mean', 'mean')).round(2).to_string())


def source(args):
    """How well the model separates fallers inside LTMM itself (leave-pair-out)."""
    table = pd.read_csv(LTMM / 'embeddings_lumbar.csv')
    X, y = table[COLUMNS].to_numpy(), table.faller.to_numpy()
    everyone, correct = np.arange(len(y)), []
    for case in np.flatnonzero(y == 1):
        for control in np.flatnonzero(y == 0):
            train = everyone[(everyone != case) & (everyone != control)]
            a, b = evaluate.rotate(X[train], X[[case, control]])
            scores = evaluate.ridge(a, y[train], b, evaluate.STRENGTH)[1]
            correct.append(1. if scores[0] > scores[1] else .5 if scores[0] == scores[1] else 0.)
    result = dict(cohort='LTMM laboratory walks', people=int(len(y)), fallers=int(y.sum()), pairs=len(correct), leave_pair_out_auc=float(np.mean(correct)))
    (LTMM / 'source_performance.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


def pair_auc(X, y):
    """Leave-pair-out AUC of the embedding model (the routine of evaluate.py)."""
    everyone, correct = np.arange(len(y)), []
    for case in np.flatnonzero(y == 1):
        for control in np.flatnonzero(y == 0):
            train = everyone[(everyone != case) & (everyone != control)]
            a, b = evaluate.rotate(X[train], X[[case, control]])
            scores = evaluate.ridge(a, y[train], b, evaluate.STRENGTH)[1]
            correct.append(1. if scores[0] > scores[1] else .5 if scores[0] == scores[1] else 0.)
    return float(np.mean(correct))


def one_draw(job):
    kind, index = job
    table = pd.read_csv(LTMM / 'embeddings_lumbar.csv')
    X, y = table[COLUMNS].to_numpy(), table.faller.to_numpy()
    rng = np.random.default_rng([index, 5 if kind == 'shuffle' else 6])
    if kind == 'shuffle':                      # chance level of the full cohort
        return kind, index, pair_auc(X, rng.permutation(y))
    take = np.r_[rng.choice(np.flatnonzero(y == 1), SMALL[0], replace=False), rng.choice(np.flatnonzero(y == 0), SMALL[1], replace=False)]
    if kind == 'small_shuffle':                # chance level at the small size
        return kind, index, pair_auc(X[take], rng.permutation(y[take]))
    return kind, index, pair_auc(X[take], y[take])


SMALL = (6, 34)   # fallers and controls, the size of the local cohort


def small(args):
    """The same model inside LTMM, cut down to 6 fallers and 34 controls, and its chance level."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = [('shuffle', i) for i in range(200)] + [('small', i) for i in range(500)] + [('small_shuffle', i) for i in range(500)]
    with ProcessPoolExecutor(max_workers=28) as pool:
        table = pd.DataFrame(list(pool.map(one_draw, jobs, chunksize=4)), columns=['kind', 'draw', 'auc'])
    table.to_csv(LTMM / 'small_sample.csv', index=False)
    full = json.loads((LTMM / 'source_performance.json').read_text())['leave_pair_out_auc']
    chance, few, few_chance = [table.loc[table.kind.eq(kind), 'auc'].to_numpy() for kind in ['shuffle', 'small', 'small_shuffle']]
    limit = float(np.quantile(few_chance, .95))
    result = dict(full_cohort_auc=full, full_cohort_shuffled_mean=float(chance.mean()), full_cohort_p=(1 + int((chance >= full - 1e-12).sum())) / (1 + len(chance)), small_size=SMALL, small_auc_mean=float(few.mean()), small_auc_sd=float(few.std()), small_auc_5_to_95=[float(v) for v in np.quantile(few, [.05, .95])], small_shuffled_mean=float(few_chance.mean()), small_shuffled_sd=float(few_chance.std()), small_shuffled_95th=limit, small_share_above_chance_95th=float((few > limit).mean()))
    (LTMM / 'small_sample.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=1))


def standardise(values, reference):
    mean, scale = reference.mean(0), reference.std(0)
    keep = scale > 1e-9
    return np.where(keep, (values - mean) / np.where(keep, scale, 1.), 0.) / np.sqrt(keep.sum())


def apply(args):
    """Score the local walking embeddings with the finished LTMM model. No local fitting."""
    src = pd.read_csv(LTMM / 'embeddings_lumbar.csv')
    _, _, labels = legacy.load_inputs(DATA_ROOT)
    rng = np.random.default_rng(11)
    rows, scores_out = [], []
    for local_source in ['imu']:
        local = pd.read_csv(args.embeddings / f'embeddings_{local_source}_lumbar.csv')
        local = local.loc[local.task.eq('walking') & local.subject.isin(labels.index)].sort_values('subject')
        for scaling in ['source', 'each_cohort']:
            reference = src[COLUMNS].to_numpy() if scaling == 'source' else local[COLUMNS].to_numpy()
            train = standardise(src[COLUMNS].to_numpy(), src[COLUMNS].to_numpy())
            test = standardise(local[COLUMNS].to_numpy(), reference)
            score = evaluate.ridge(train, src.faller.to_numpy(), test, evaluate.STRENGTH)[1]
            scores_out.extend(dict(subject=subject, source=local_source, scaling=scaling, score=float(value)) for subject, value in zip(local.subject, score))
            for label in evaluate.LABELS:
                truth = legacy.make_label(labels, label).reindex(local.subject)
                known = truth.notna().to_numpy()
                y, s = truth[known].astype(int).to_numpy(), score[known]
                observed = evaluate.auc(y, s)
                null = np.array([evaluate.auc(rng.permutation(y), s) for _ in range(5000)])
                positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
                draws = []
                for _ in range(2000):
                    take = np.r_[rng.choice(positive, len(positive)), rng.choice(negative, len(negative))]
                    draws.append(evaluate.auc(y[take], s[take]))
                low, high = np.percentile(draws, [2.5, 97.5])
                rows.append(dict(label=label, local_source=local_source, scaling=scaling, n=int(len(y)), cases=int(y.sum()), auc=observed, auc_ci_low=low, auc_ci_high=high, permutation_p=(1 + int((null >= observed - 1e-12).sum())) / (1 + len(null))))
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.output / 'external_walking.csv', index=False)
    pd.DataFrame(scores_out).to_csv(args.output / 'external_walking_scores.csv', index=False)
    print(table.round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['prepare', 'source', 'small', 'apply'])
    parser.add_argument('--embeddings', type=Path, default=LOCAL)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.step == 'apply' and args.output is None:
        parser.error('apply needs --output')
    dict(prepare=prepare, source=source, small=small, apply=apply)[args.step](args)


if __name__ == '__main__':
    main()
