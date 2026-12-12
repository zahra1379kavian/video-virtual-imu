"""Phase 5, items 2 and 3: all extractor features, and how much of each value is the person rather than the seed.

All features   For every extractor feature (same exclusions and the same participant-mean-over-clips rule as
               supplement step 4): ICC(A,1) between recorded and virtual values across participants, virtual =
               mean over seeds. Per route: median ICC per task, number of features, share with ICC >= 0.75,
               also on the set of features that R0 has too.
Person share   For every feature: the share of the variance of the virtual value that lies between participants
               rather than between seeds of the same participant (one-way random effects, ICC(1)). Near zero means
               the value mostly reflects the random seed, not the person.

Output: results/routes/<scope>/<route>/all_features_icc.csv, person_share.csv
        results/routes/<scope>/all_features_by_task.csv, person_share_by_task.csv

Run:  $PY -m route_comparison.atlas --scope dev --routes A-camera A A-known B-camera B-folds B
"""
import argparse

import numpy as np
import pandas as pd

from . import paths, summarize

KEYS = ['task', 'condition', 'feature', 'measure', 'side', 'axis', 'unit']
ICC_OK = 0.75


def is_feature(name):
    name = str(name)
    return not ('_unavailable' in name or 'reviewed_trials' in name or name.startswith('sway_diagnostic_') or 'observed_continuous_standing_duration' in name)


def participant_values(path, column):
    """participant x feature-key matrix: mean over clips of one column of a features_by_clip table."""
    table = pd.read_csv(path, low_memory=False)
    table = table[table.feature.map(is_feature)].copy()
    for key in ['measure', 'side', 'axis', 'unit']:
        table[key] = table[key].fillna('').astype(str)
    table['key'] = table[KEYS].astype(str).agg('|'.join, axis=1)
    table['value'] = pd.to_numeric(table[column], errors='coerce')
    return table.dropna(subset=['value']).groupby(['subject', 'key']).value.mean().unstack('key')


def route_matrices(route, scope):
    """Recorded matrix, virtual seed-mean matrix, and the list of per-seed virtual matrices."""
    if route == 'R0':
        path = paths.scope_root(scope) / 'report/features_by_clip.csv'
        return participant_values(path, 'real'), participant_values(path, 'simulated'), []
    seeds, real = [], None
    for seed in paths.SEEDS:
        path = summarize.pooled_folder(route, scope, seed) / 'report/features_by_clip.csv'
        if path.is_file():
            seeds.append(participant_values(path, 'simulated'))
            real = participant_values(path, 'real') if real is None else real
    if not seeds:
        raise FileNotFoundError(f'No pooled features for {route} ({scope})')
    index = real.index
    columns = real.columns.union(pd.Index(sorted(set().union(*[s.columns for s in seeds]))))
    stack = np.stack([s.reindex(index=index, columns=columns).to_numpy(float) for s in seeds])
    count = np.isfinite(stack).sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(count >= summarize.MIN_SEEDS, np.nansum(stack, 0) / np.maximum(count, 1), np.nan)
    return real.reindex(index=index, columns=columns), pd.DataFrame(mean, index=index, columns=columns), [pd.DataFrame(s, index=index, columns=columns) for s in stack]


def icc_table(real, virtual, minimum):
    rows = []
    for key in real.columns.intersection(virtual.columns):
        pair = pd.concat([real[key], virtual[key]], axis=1).dropna()
        if len(pair) < minimum:
            continue
        a, b = pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy()
        sd = a.std(ddof=1)
        rows.append(dict(zip(KEYS, key.split('|'))) | dict(key=key, n=len(pair), icc=summarize.icc_a1(a, b), bias=float(np.mean(b - a)),
                                                           bias_in_between_person_sd=float(np.mean(b - a) / sd) if sd > 0 else np.nan))
    return pd.DataFrame(rows)


def person_share(seed_matrices, minimum):
    """ICC(1) of participants across seeds: between-participant variance / (between-participant + between-seed variance)."""
    if len(seed_matrices) < 2:
        return pd.DataFrame()
    stack = np.stack([m.to_numpy(float) for m in seed_matrices])                 # seeds x participants x features
    rows = []
    for j, key in enumerate(seed_matrices[0].columns):
        values = stack[:, :, j]
        complete = np.isfinite(values).all(0)
        if complete.sum() < minimum:
            continue
        values = values[:, complete]
        k, n = values.shape
        means = values.mean(0)
        msb = k * means.var(ddof=1)
        msw = ((values - means) ** 2).sum() / (n * (k - 1))
        between = max((msb - msw) / k, 0.0)
        total = between + msw
        rows.append(dict(zip(KEYS, key.split('|'))) | dict(key=key, n=int(n), person_share=float(between / total) if total > 0 else np.nan,
                                                           seed_sd=float(np.sqrt(msw)), between_person_sd=float(np.sqrt(between))))
    return pd.DataFrame(rows)


def by_task(table, value, route, extra=None):
    rows = []
    for (task, condition), part in table.groupby(['task', 'condition']):
        row = dict(route=route, task=task, condition=condition, features=len(part), median=float(part[value].median()),
                   q25=float(part[value].quantile(.25)), q75=float(part[value].quantile(.75)))
        if value == 'icc':
            row['share_icc_at_least_0.75'] = float((part.icc >= ICC_OK).mean())
        rows.append(row | (extra or {}))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--routes', nargs='+', required=True)
    args = parser.parse_args()
    minimum = 10 if args.scope == 'eval' else 4
    base = paths.RESULTS / 'routes' / args.scope
    real0, virtual0, _ = route_matrices('R0', args.scope)
    reference = icc_table(real0, virtual0, minimum)
    (base / 'R0').mkdir(parents=True, exist_ok=True)
    reference.to_csv(base / 'R0' / 'all_features_icc.csv', index=False)
    icc_rows, share_rows = by_task(reference, 'icc', 'R0', dict(feature_set='all of the route')), []
    for route in args.routes:
        real, virtual, seeds = route_matrices(route, args.scope)
        table = icc_table(real, virtual, minimum)
        output = base / route
        output.mkdir(parents=True, exist_ok=True)
        table.to_csv(output / 'all_features_icc.csv', index=False)
        icc_rows += by_task(table, 'icc', route, dict(feature_set='all of the route'))
        shared = table[table.key.isin(set(reference.key))]
        icc_rows += by_task(shared, 'icc', route, dict(feature_set='shared with R0'))
        icc_rows += by_task(reference[reference.key.isin(set(table.key))], 'icc', 'R0', dict(feature_set=f'shared with {route}'))
        share = person_share(seeds, minimum)
        share.to_csv(output / 'person_share.csv', index=False)
        if len(share):
            share_rows += by_task(share, 'person_share', route)
    icc = pd.DataFrame(icc_rows)
    icc.to_csv(base / 'all_features_by_task.csv', index=False)
    shares = pd.DataFrame(share_rows)
    shares.to_csv(base / 'person_share_by_task.csv', index=False)
    pd.set_option('display.width', 220)
    print(icc[icc.feature_set == 'all of the route'].pivot_table(index=['task', 'condition'], columns='route', values='median').round(2).to_string())
    print(icc[icc.feature_set == 'all of the route'].pivot_table(index=['task', 'condition'], columns='route', values='features').to_string())
    if len(shares):
        print(shares.pivot_table(index=['task', 'condition'], columns='route', values='median').round(2).to_string())


if __name__ == '__main__':
    main()
