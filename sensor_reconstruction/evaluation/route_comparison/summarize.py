"""Phase 5, tables: pool every route exactly as the main report did and put the routes next to R0.

Per route and seed the frozen pooling is run on the whole-clip units (`harness.pool`): the five primary
features per participant, the secondary features (chair rise, TUG, sway), same eligibility rules.
"The main value is the mean over seeds; the spread is reported" (PLAN.md section 2): a participant's
value is the mean over the seeds in which it is available (at least 3 of 5), and each agreement number is
also given per seed (minimum and maximum).

Routes whose real-IMU steps are fitted per fold (A, B, B-folds) are read in the held-out view: every
participant's units come from the fold in which that participant was held out.

Output: results/routes/<scope>/<route>/{primary_seedmean,secondary_seedmean,agreement}.csv
        results/routes/<scope>/agreement_all_routes.csv

Run:  $PY -m route_comparison.summarize --scope dev --routes A-text A-camera A      (extractor environment)
"""
import argparse

import numpy as np
import pandas as pd

from . import folds, harness, manifest, paths

PRIMARY = ['gait_speed', 'cadence', 'stride_time_cv', 'turn_duration', 'turn_peak_angular_speed']
SECONDARY = [('sit_to_stand', '5x', 'complete_rise_count'), ('sit_to_stand', '5x', 'five_rise_duration'), ('tug', '3m_walkway', 'tug_total_duration'),
             ('sway', 'eyes_open', 'sway_acceleration_rms_horizontal'), ('sway', 'eyes_closed', 'sway_acceleration_rms_horizontal')]
FOLD_FITTED = {'A', 'A-known', 'A-text-known', 'B', 'B-folds'}
MIN_SEEDS = 3


def clip_units(route, scope, seed, fold=None):
    """Whole-clip unit folders of one seed. fold=None: plain route or held-out view; fold=k: everything under fold k."""
    base = paths.ROUTES / route / scope / 'units'
    clips = manifest.load('clips', scope)
    if route not in FOLD_FITTED:
        candidates = [base / 'clips' / f'seed_{seed}' / c for c in clips.clip_id]
    elif fold is None:
        fold_of = folds.fold_of(scope)
        candidates = [base / f'fold_{fold_of[s]}' / 'clips' / f'seed_{seed}' / c for c, s in zip(clips.clip_id, clips.subject)]
    else:
        candidates = [base / f'fold_{fold}' / 'clips' / f'seed_{seed}' / c for c in clips.clip_id]
    return [f for f in candidates if (f / 'comparison/report.json').is_file()], len(candidates)


def pooled_folder(route, scope, seed, fold=None):
    return paths.ROUTES / route / scope / 'pooled' / ('heldout' if fold is None else f'fold_{fold}') / f'seed_{seed}'


def pool_route(route, scope, redo=False, all_folds=False):
    """Run the frozen pooling for every seed (and, for fold-fitted routes, optionally for every fold)."""
    status = []
    views = [None] + (folds.fold_ids(scope) if all_folds and route in FOLD_FITTED else [])
    for fold in views:
        for seed in paths.SEEDS:
            folders, expected = clip_units(route, scope, seed, fold)
            output = pooled_folder(route, scope, seed, fold)
            status.append(dict(route=route, scope=scope, fold=fold, seed=seed, clips_expected=expected, clips_extracted=len(folders)))
            if not folders or (output / 'pooled.json').is_file() and not redo and paths.read_json(output / 'pooled.json').get('clips') == len(folders):
                continue
            harness.pool(folders, output, scope, classify=False)
            paths.write_json(output / 'pooled.json', paths.read_json(output / 'pooled.json') | dict(clips=len(folders)))
    return pd.DataFrame(status)


# ----------------------------------------------------------------------------- R0 (existing results) in the same format

def r0_primary(scope):
    table = pd.read_csv(paths.scope_root(scope) / 'report/primary_by_participant.csv')
    return table[table.status == 'paired'][['subject', 'feature', 'real', 'simulated']].rename(columns=dict(simulated='r0'))


def r0_secondary(scope):
    features = pd.read_csv(paths.scope_root(scope) / 'report/features_by_clip.csv', low_memory=False)
    return secondary_rows(features).rename(columns=dict(simulated='r0'))


def secondary_rows(features):
    """One row per participant, task condition and secondary feature (the frozen `secondary` selection)."""
    parts = []
    for task, condition, feature in SECONDARY:
        part = features[(features.task == task) & (features.condition == condition) & (features.feature == feature)]
        parts.append(part[['subject', 'task', 'condition', 'feature', 'real', 'simulated']])
    table = pd.concat(parts)
    for column in ['real', 'simulated']:
        table[column] = pd.to_numeric(table[column], errors='coerce')
    return table


# ----------------------------------------------------------------------------- seed means

def seed_mean_primary(route, scope):
    rows = []
    for seed in paths.SEEDS:
        path = pooled_folder(route, scope, seed) / 'report/primary_by_participant.csv'
        if path.is_file():
            table = pd.read_csv(path)
            rows.append(table[table.status == 'paired'][['subject', 'feature', 'unit', 'real', 'simulated']].assign(seed=seed))
    if not rows:
        raise FileNotFoundError(f'No pooled results for route {route} ({scope}); run the extraction first')
    table = pd.concat(rows)
    grouped = table.groupby(['subject', 'feature', 'unit'])
    out = grouped.agg(real=('real', 'mean'), simulated=('simulated', 'mean'), seed_sd=('simulated', 'std'), seeds=('seed', 'nunique')).reset_index()
    return out[out.seeds >= MIN_SEEDS], table


def seed_mean_secondary(route, scope):
    rows = []
    for seed in paths.SEEDS:
        path = pooled_folder(route, scope, seed) / 'report/features_by_clip.csv'
        if path.is_file():
            rows.append(secondary_rows(pd.read_csv(path, low_memory=False)).assign(seed=seed))
    table = pd.concat(rows)
    paired = table.dropna(subset=['real', 'simulated'])
    grouped = paired.groupby(['subject', 'task', 'condition', 'feature'])
    out = grouped.agg(real=('real', 'mean'), simulated=('simulated', 'mean'), seed_sd=('simulated', 'std'), seeds=('seed', 'nunique')).reset_index()
    return out[out.seeds >= MIN_SEEDS], table


# ----------------------------------------------------------------------------- agreement statistics

def icc_a1(a, b):
    """ICC(A,1), the formula of the frozen `report_pilot.agreement`."""
    values = np.column_stack([a, b]).astype(float)
    n = len(values)
    if n < 3:
        return np.nan
    mean, rows, columns = values.mean(), values.mean(1), values.mean(0)
    msr = 2 * np.sum((rows - mean) ** 2) / (n - 1)
    msc = n * np.sum((columns - mean) ** 2)
    mse = np.sum((values - rows[:, None] - columns + mean) ** 2) / (n - 1)
    denominator = msr + mse + 2 * (msc - mse) / n
    return float((msr - mse) / denominator) if abs(denominator) > 1e-14 else np.nan


def bootstrap(real, estimate, other=None, draws=2000, seed=20261110):
    """Participant bootstrap: 95 % CI of the ICC, and of the ICC difference to a second estimate on the same participants."""
    real, estimate = np.asarray(real, float), np.asarray(estimate, float)
    if len(real) < 5:
        return (np.nan, np.nan), (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(real), (draws, len(real)))
    values = np.array([icc_a1(real[i], estimate[i]) for i in index])
    ci = tuple(np.nanpercentile(values, [2.5, 97.5]))
    if other is None:
        return ci, (np.nan, np.nan, np.nan)
    other = np.asarray(other, float)
    delta = values - np.array([icc_a1(real[i], other[i]) for i in index])
    return ci, (icc_a1(real, estimate) - icc_a1(real, other), *np.nanpercentile(delta, [2.5, 97.5]))


def describe(real, estimate):
    real, estimate = np.asarray(real, float), np.asarray(estimate, float)
    if not len(real):
        return dict(n=0, bias=np.nan, mae=np.nan, icc=np.nan, pearson_r=np.nan)
    difference = estimate - real
    r = float(np.corrcoef(real, estimate)[0, 1]) if len(real) >= 3 and real.std() > 1e-12 and estimate.std() > 1e-12 else np.nan
    return dict(n=len(real), bias=float(difference.mean()), mae=float(np.abs(difference).mean()), icc=icc_a1(real, estimate), pearson_r=r)


def agreement_rows(route, mean_table, seed_table, reference, keys):
    """Agreement of the seed mean, its spread over seeds, and the comparison with R0 on shared participants."""
    rows = []
    for key, part in mean_table.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(route=route, **dict(zip(keys, key)), **describe(part.real, part.simulated))
        ci, _ = bootstrap(part.real, part.simulated)
        row.update(icc_ci_low=ci[0], icc_ci_high=ci[1], mean_seed_sd=float(part.seed_sd.mean()))
        per_seed = [icc_a1(s.real, s.simulated) for _, s in seed_table[np.logical_and.reduce([seed_table[k] == v for k, v in zip(keys, key)])].groupby('seed')]
        row.update(icc_seed_min=float(np.nanmin(per_seed)) if per_seed else np.nan, icc_seed_max=float(np.nanmax(per_seed)) if per_seed else np.nan)
        ref = reference[np.logical_and.reduce([reference[k] == v for k, v in zip(keys, key)])]
        both = part.merge(ref[['subject', 'r0']], on='subject').dropna(subset=['r0'])
        r0 = describe(both.real, both.r0)
        _, delta = bootstrap(both.real, both.simulated, both.r0)
        row.update(n_shared_with_r0=len(both), icc_on_shared=icc_a1(both.real, both.simulated), r0_icc_on_shared=r0['icc'], r0_mae_on_shared=r0['mae'],
                   mae_on_shared=float(np.abs(both.simulated - both.real).mean()) if len(both) else np.nan,
                   icc_minus_r0=delta[0], icc_minus_r0_ci_low=delta[1], icc_minus_r0_ci_high=delta[2])
        rows.append(row)
    return rows


def r0_rows(scope):
    rows = []
    primary = r0_primary(scope)
    for feature, part in primary.groupby('feature'):
        ci, _ = bootstrap(part.real, part.r0)
        rows.append(dict(route='R0', task='', condition='', feature=feature, **describe(part.real, part.r0), icc_ci_low=ci[0], icc_ci_high=ci[1]))
    secondary = r0_secondary(scope).dropna(subset=['real', 'r0'])
    for (task, condition, feature), part in secondary.groupby(['task', 'condition', 'feature']):
        ci, _ = bootstrap(part.real, part.r0)
        rows.append(dict(route='R0', task=task, condition=condition, feature=feature, **describe(part.real, part.r0), icc_ci_low=ci[0], icc_ci_high=ci[1]))
    return rows


def summarize(route, scope):
    output = paths.RESULTS / 'routes' / scope / route
    output.mkdir(parents=True, exist_ok=True)
    status = pool_route(route, scope)
    status.to_csv(output / 'pooling_status.csv', index=False)
    primary, primary_seeds = seed_mean_primary(route, scope)
    secondary, secondary_seeds = seed_mean_secondary(route, scope)
    primary.to_csv(output / 'primary_seedmean.csv', index=False)
    secondary.to_csv(output / 'secondary_seedmean.csv', index=False)
    rows = [dict(task='', condition='', **r) for r in agreement_rows(route, primary, primary_seeds, r0_primary(scope), ['feature'])]
    rows += agreement_rows(route, secondary, secondary_seeds, r0_secondary(scope), ['task', 'condition', 'feature'])
    count = secondary_seeds[secondary_seeds.feature == 'complete_rise_count'].dropna(subset=['real', 'simulated'])
    table = pd.DataFrame(rows)
    table.attrs['rise_count_match'] = float((count.real == count.simulated).mean()) if len(count) else np.nan
    table.to_csv(output / 'agreement.csv', index=False)
    paths.write_json(output / 'summary.json', dict(route=route, scope=scope, seeds=paths.SEEDS, min_seeds=MIN_SEEDS,
                     clips_extracted_per_seed=status[status.fold.isna()].clips_extracted.tolist(), clips_expected=int(status.clips_expected.max()),
                     rise_count_match_share=table.attrs['rise_count_match'], rise_count_pairs=int(len(count))))
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--routes', nargs='+', required=True)
    args = parser.parse_args()
    tables = [pd.DataFrame(r0_rows(args.scope))] + [summarize(route, args.scope) for route in args.routes]
    everything = pd.concat(tables, ignore_index=True)
    output = paths.RESULTS / 'routes' / args.scope
    existing = output / 'agreement_all_routes.csv'
    if existing.is_file():
        old = pd.read_csv(existing, keep_default_na=False, na_values=[''])
        old = old[~old.route.isin(set(everything.route))]
        everything = pd.concat([old, everything], ignore_index=True)
    everything.to_csv(existing, index=False)
    pd.set_option('display.width', 250)
    show = everything[['route', 'task', 'condition', 'feature', 'n', 'bias', 'mae', 'icc', 'icc_ci_low', 'icc_ci_high', 'icc_seed_min', 'icc_seed_max']]
    print(show.sort_values(['feature', 'condition', 'route']).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
