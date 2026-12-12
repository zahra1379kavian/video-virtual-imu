"""Development review at signal level (no feature extractor, no network share needed).

For every clip, sensor and route: how strong the movement signal is (SD of the accelerometer and gyroscope
vector norms over the clip) in the recorded IMU and in the virtual IMU, mean over seeds. Across participants
this shows whether a route keeps who moves more and who moves less, before any feature is extracted.

Sources (all on the data disk):
  recorded   outputs/real_bank/<scope>/<clip>.npz
  R0         the saved simulated_imu.h5 of the existing run
  routes     <route>/<scope>/imu/clips or the held-out fold of <route>/<scope>/grounded | fitted

Output: results/signal_review/<scope>_signal_strength.csv, <scope>_rank_agreement.csv,
        figures/dev_imu_signal_strength_by_route.png

Run:  $PY -m route_comparison.signal_review --scope dev --routes A-text A-camera A A-known B-camera B-folds B
"""
import argparse

import h5py
import numpy as np
import pandas as pd

from . import folds, manifest, paths, real_bank

SENSOR_IDS = list(paths.SENSOR_SITES)
SHOW = ['6360', '7469', '7467']                    # lumbar, left foot, right wrist
TASK_ORDER = ['walk', 'turn_360', 'sit_to_stand', 'tug', 'sway']
TASK_NAME = dict(walk='Walk', turn_360='360° turn', sit_to_stand='Chair rise', tug='TUG', sway='Sway')
FOLD_SOURCE = {'A': 'grounded', 'A-known': 'grounded', 'A-text-known': 'grounded', 'B': 'fitted', 'B-folds': 'fitted'}
PLAIN_SOURCE = {'A-camera': ('A', 'imu'), 'A-text': ('A-text', 'imu'), 'B-camera': ('B-camera', 'imu'), 'P1': ('P1', 'imu')}


def strength(acc, gyro):
    """(..., N, 3) -> SD of |acc| and SD of |gyro| over time."""
    return np.linalg.norm(acc, axis=-1).std(-1), np.linalg.norm(gyro, axis=-1).std(-1)


def route_stack(route, scope, clip_id, subject):
    if route in PLAIN_SOURCE:
        base, source = PLAIN_SOURCE[route]
        path = paths.ROUTES / base / scope / source / 'clips' / f'{clip_id}.npz'
    else:
        fold = folds.fold_of(scope)[subject]
        path = paths.ROUTES / route / scope / FOLD_SOURCE[route] / f'fold_{fold}' / 'clips' / f'{clip_id}.npz'
    if not path.is_file():
        return None
    data = np.load(path)
    return data['times'], data['acc'].astype(float), data['gyro'].astype(float)


def r0_signals(folder):
    with h5py.File(paths.Path(folder) / 'simulation/simulated_imu.h5', 'r') as handle:
        valid = handle['Native/valid'][:]
        acc = np.stack([handle[f'Native/Sensors/{sid}/Accelerometer'][:][valid] for sid in SENSOR_IDS])
        gyro = np.stack([handle[f'Native/Sensors/{sid}/Gyroscope'][:][valid] for sid in SENSOR_IDS])
    return acc, gyro


def collect(scope, routes):
    rows = []
    for clip in manifest.load('clips', scope).itertuples():
        real = real_bank.load(scope, clip.clip_id)
        base = dict(clip_id=clip.clip_id, subject=clip.subject, task=clip.task, condition=clip.condition)
        signals = {'recorded': (real['acc'], real['gyro']), 'R0': r0_signals(clip.r0_folder)}
        for route in routes:
            stack = route_stack(route, scope, clip.clip_id, clip.subject)
            if stack is not None:
                signals[route] = (stack[1], stack[2])
        for name, (acc, gyro) in signals.items():
            a, g = strength(acc, gyro)
            if a.ndim == 2:                                   # seeds x sensors -> mean over seeds, and the spread
                a_sd, g_sd, a, g = a.std(0), g.std(0), a.mean(0), g.mean(0)
            else:
                a_sd = g_sd = np.full(len(SENSOR_IDS), np.nan)
            for s, sid in enumerate(SENSOR_IDS):
                rows.append(base | dict(source=name, sensor=sid, site=paths.SENSOR_SITES[sid], acc_strength=a[s], gyro_strength=g[s],
                                        acc_seed_sd=a_sd[s], gyro_seed_sd=g_sd[s]))
    return pd.DataFrame(rows)


def rank_agreement(table):
    """Spearman correlation across clips of one task between recorded and virtual signal strength, per sensor."""
    from scipy.stats import spearmanr
    wide = table.pivot_table(index=['clip_id', 'task', 'sensor'], columns='source', values=['acc_strength', 'gyro_strength'])
    rows = []
    for (task, sensor), part in wide.groupby(level=['task', 'sensor']):
        for measure in ['acc_strength', 'gyro_strength']:
            for source in part[measure].columns:
                if source == 'recorded':
                    continue
                pair = part[measure][['recorded', source]].dropna()
                if len(pair) >= 4:
                    rows.append(dict(task=task, sensor=sensor, site=paths.SENSOR_SITES[sensor], measure=measure, source=source, clips=len(pair),
                                     spearman=float(spearmanr(pair['recorded'], pair[source]).statistic),
                                     median_ratio_to_recorded=float((pair[source] / pair['recorded']).median())))
    return pd.DataFrame(rows)


def figure(table, routes, scope):
    import sys
    sys.path.insert(0, str(paths.PROJECT / 'reconstruct_sensors_by_camera/Evaluation/supplement_results'))
    import common_supp as style
    plt = style.style()
    sources = ['R0'] + [r for r in routes if r in set(table.source)]
    from .report import colors as route_colors
    colors = route_colors(style) | {'P1': '#8a5cc2'}
    sources = [s for s in sources if s in ('R0', 'A-camera', 'A-text', 'B-camera', 'P1')]     # camera-only routes: readable, and none of them has seen recorded IMU
    fig, axes = plt.subplots(len(SHOW), len(TASK_ORDER), figsize=(13.5, 7.6), squeeze=False)
    for i, sensor in enumerate(SHOW):
        for j, task in enumerate(TASK_ORDER):
            axis = axes[i, j]
            part = table[(table.sensor == sensor) & (table.task == task)]
            real = part[part.source == 'recorded'].set_index('clip_id').gyro_strength
            top = 0
            for source in sources:
                virtual = part[part.source == source].set_index('clip_id').gyro_strength.reindex(real.index)
                axis.scatter(real, virtual, s=16, color=colors[source], label=source, alpha=.85, linewidths=0)
                top = max(top, np.nanmax(virtual.to_numpy()) if virtual.notna().any() else 0)
            top = max(top, real.max()) * 1.08
            axis.plot([0, top], [0, top], color=style.BASELINE, linewidth=.8, zorder=0)
            axis.set(xlim=(0, top), ylim=(0, top))
            if i == 0:
                axis.set_title(TASK_NAME[task])
            if j == 0:
                axis.set_ylabel(f'{paths.SENSOR_SITES[sensor]}\nvirtual (rad/s)')
            if i == len(SHOW) - 1:
                axis.set_xlabel('recorded (rad/s)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(sources), bbox_to_anchor=(.5, 1.035), columnspacing=1.2, handletextpad=.2)
    fig.suptitle(f'Angular-rate signal strength per clip, camera-only routes, {"development" if scope == "dev" else "evaluation"} participants (line = equal)', y=1.07, fontsize=13, fontweight='bold')
    fig.tight_layout(pad=.5)
    style.save(fig, paths.figure(scope, 'signal_strength'))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--routes', nargs='+', required=True)
    args = parser.parse_args()
    output = paths.RESULTS / 'signal_review'
    output.mkdir(parents=True, exist_ok=True)
    table = collect(args.scope, args.routes)
    table.to_csv(output / f'{args.scope}_signal_strength.csv', index=False)
    agreement = rank_agreement(table)
    agreement.to_csv(output / f'{args.scope}_rank_agreement.csv', index=False)
    figure(table, args.routes, args.scope)
    lumbar = agreement[(agreement.sensor == '6360') & (agreement.measure == 'gyro_strength')]
    print(lumbar.pivot_table(index='task', columns='source', values='spearman').round(2).to_string())
    print(lumbar.pivot_table(index='task', columns='source', values='median_ratio_to_recorded').round(2).to_string())


if __name__ == '__main__':
    main()
