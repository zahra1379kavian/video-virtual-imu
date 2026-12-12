"""Phase 5, item 1 (second half): agreement computed per piece (A) or per window (B), as PLAN.md section 3 asks.

"Features defined on any stretch of signal (RMS, power, cadence, gait speed) are computed per piece or window,
with the recorded values computed on the same stretch, then averaged per clip (weighted by length)."

Per unit (A piece of at most 12 s, or B upstream window of 5 s) the frozen comparison already holds the recorded
and the virtual value of every feature on that stretch. Here they are averaged per clip with the stretch length
as weight (only stretches where both values exist), then per participant, then over seeds, and compared across
participants. This is the published windowing of each method; no joining is involved.

Output: results/routes/<scope>/<route>/stretch_agreement.csv
        results/routes/<scope>/stretch_agreement_all_routes.csv

Run:  $PY -m route_comparison.stretch --scope dev --routes A-camera A-known A B-camera B-folds B
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import folds, manifest, paths, summarize

NAMED = ['cadence', 'gait_speed', 'sway_acceleration_rms_horizontal', 'turn_peak_angular_speed', 'complete_rise_count']
KEYS = ['task', 'condition', 'feature', 'measure', 'side', 'axis', 'unit']


def unit_list(route, scope, seed):
    """(unit folder, clip id, subject, length in seconds) for the held-out view of one seed."""
    kind = 'pieces' if route.startswith('A') else 'windows'
    table = manifest.load('a_pieces' if kind == 'pieces' else 'clips', scope)
    base = paths.ROUTES / route / scope / 'units'
    fold_of = folds.fold_of(scope)
    out = []
    if kind == 'pieces':
        for row in table.itertuples():
            root = base / f'fold_{fold_of[row.subject]}' if route in summarize.FOLD_FITTED else base
            out.append((root / kind / f'seed_{seed}' / row.part_id, row.clip_id, row.subject, row.duration_s))
    else:
        for row in table.itertuples():
            root = base / f'fold_{fold_of[row.subject]}' if route in summarize.FOLD_FITTED else base
            for folder in sorted((root / kind / f'seed_{seed}').glob(f'{row.clip_id}__w*')):
                out.append((folder, row.clip_id, row.subject, min(paths.B_WINDOW_S, row.duration_s)))
    return out


def read_unit(job):
    folder, clip_id, subject, length = job
    path = folder / 'comparison/feature_comparison.csv'
    if not path.is_file():
        return None
    table = pd.read_csv(path, low_memory=False)
    table = table[table.status == 'available_same_interval']
    for key in ['measure', 'side', 'axis', 'unit']:
        table[key] = table[key].fillna('').astype(str)
    table = table.assign(condition=folder.parent.parent.name if False else '')
    return table[['task', 'feature', 'measure', 'side', 'axis', 'unit', 'real', 'simulated']].assign(clip_id=clip_id, subject=subject, length=length)


def participant_table(route, scope, seed, workers):
    jobs = unit_list(route, scope, seed)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = [p for p in pool.map(read_unit, jobs, chunksize=16) if p is not None]
    if not parts:
        return None
    table = pd.concat(parts, ignore_index=True)
    conditions = manifest.load('clips', scope).set_index('clip_id').condition
    table['condition'] = table.clip_id.map(conditions)
    table['key'] = table[KEYS].astype(str).agg('|'.join, axis=1)
    table['w_real'], table['w_sim'] = table.real * table.length, table.simulated * table.length
    clip = table.groupby(['subject', 'clip_id', 'key'])[['w_real', 'w_sim', 'length']].sum()
    clip['real'], clip['simulated'] = clip.w_real / clip.length, clip.w_sim / clip.length
    return clip.groupby(['subject', 'key'])[['real', 'simulated']].mean()


def summarise(route, scope, workers):
    seeds = [participant_table(route, scope, seed, workers) for seed in paths.SEEDS]
    seeds = [s for s in seeds if s is not None]
    if not seeds:
        return pd.DataFrame()
    virtual = pd.concat([s.simulated.rename(i) for i, s in enumerate(seeds)], axis=1)
    real = pd.concat([s.real.rename(i) for i, s in enumerate(seeds)], axis=1).mean(1)
    count = virtual.notna().sum(1)
    mean = virtual.mean(1).where(count >= summarize.MIN_SEEDS)
    pairs = pd.DataFrame(dict(real=real, simulated=mean)).dropna().reset_index()
    minimum = 10 if scope == 'eval' else 4
    rows = []
    for key, part in pairs.groupby('key'):
        if len(part) < minimum:
            continue
        info = dict(zip(KEYS, key.split('|')))
        rows.append(dict(route=route, **info, **summarize.describe(part.real, part.simulated)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--routes', nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=20)
    args = parser.parse_args()
    tables = []
    for route in args.routes:
        table = summarise(route, args.scope, args.workers)
        if not len(table):
            print(route, 'no units')
            continue
        output = paths.RESULTS / 'routes' / args.scope / route
        output.mkdir(parents=True, exist_ok=True)
        table.to_csv(output / 'stretch_agreement.csv', index=False)
        tables.append(table)
    everything = pd.concat(tables, ignore_index=True)
    everything.to_csv(paths.RESULTS / 'routes' / args.scope / 'stretch_agreement_all_routes.csv', index=False)
    named = everything[everything.feature.isin(NAMED) & (everything.measure.isin(['', 'mean']))]
    pd.set_option('display.width', 220)
    print(named[['route', 'task', 'condition', 'feature', 'side', 'n', 'bias', 'mae', 'icc']].sort_values(['feature', 'condition', 'side', 'route']).round(3).to_string(index=False))
    median = everything.groupby(['route', 'task', 'condition']).icc.agg(['median', 'count']).reset_index()
    print(median.pivot_table(index=['task', 'condition'], columns='route', values='median').round(2).to_string())


if __name__ == '__main__':
    main()
