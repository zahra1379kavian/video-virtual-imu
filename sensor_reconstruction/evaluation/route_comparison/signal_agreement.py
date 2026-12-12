"""Phase 5, item 4: signal agreement of the time-aligned routes with the recorded IMU.

Only routes whose virtual IMU shares the recorded time line are compared sample by sample: R0, P1, B-camera,
B-folds and B. (Method A generates new motion on its own clock; a sample-by-sample comparison has no meaning.)
B fits a time shift, a rotation and a scale per axis to each clip's own recorded IMU, so part of its agreement
is built in; the camera-only comparison is B-camera.

Per clip, sensor and axis, mean over seeds:
  correlation        Pearson r, raw and after a 6 Hz low-pass on both signals
  gain               SD of the virtual signal divided by the SD of the recorded signal
  coherence          magnitude-squared coherence (Welch, 4 s segments) averaged in 0.25-0.5, 0.5-1, 1-2, 2-4, 4-8 Hz
Participant means are averaged with equal weight, per task and body region.

Output: results/signal_agreement/<scope>_by_clip.csv, <scope>_by_task.csv; figures/<scope>_signal_agreement.png

Run:  $PY -m route_comparison.signal_agreement --scope dev --routes P1 B-camera B-folds B
"""
import argparse

import numpy as np
import pandas as pd
from scipy.signal import butter, coherence, sosfiltfilt

from . import manifest, paths, real_bank, signal_review

SENSOR_IDS = list(paths.SENSOR_SITES)
REGION = {'6360': 'trunk', '7490': 'trunk', '7507': 'trunk', '6306': 'legs', '6307': 'legs', '7450': 'legs', '7464': 'legs', '7469': 'legs',
          '7452': 'legs', '7457': 'arms', '7461': 'arms', '7467': 'arms', '7468': 'arms', '7445': 'arms', '7449': 'arms'}
BANDS = [(.25, .5), (.5, 1), (1, 2), (2, 4), (4, 8)]
RATE = paths.NATIVE_RATE_HZ


def compare(real, virtual):
    """real, virtual: (N, 3). Returns a list of per-axis dictionaries."""
    rows = []
    n = min(len(real), len(virtual))
    real, virtual = real[:n], virtual[:n]
    sos = butter(4, 6, fs=RATE, output='sos')
    smooth_real, smooth_virtual = sosfiltfilt(sos, real, axis=0), sosfiltfilt(sos, virtual, axis=0)
    for axis in range(3):
        x, y = real[:, axis], virtual[:, axis]
        row = dict(axis='XYZ'[axis])
        ok = x.std() > 1e-9 and y.std() > 1e-9
        row['correlation'] = float(np.corrcoef(x, y)[0, 1]) if ok else np.nan
        row['correlation_6hz'] = float(np.corrcoef(smooth_real[:, axis], smooth_virtual[:, axis])[0, 1]) if ok else np.nan
        row['gain'] = float(y.std() / x.std()) if x.std() > 1e-9 else np.nan
        if ok and n >= 1024:
            frequency, value = coherence(x, y, fs=RATE, nperseg=512, noverlap=256)
            for low, high in BANDS:
                band = (frequency > low) & (frequency <= high)
                row[f'coherence_{low}_{high}'] = float(value[band].mean())
        rows.append(row)
    return rows


def collect(scope, routes):
    rows = []
    for clip in manifest.load('clips', scope).itertuples():
        real = real_bank.load(scope, clip.clip_id)
        sources = {'R0': signal_review.r0_signals(clip.r0_folder)}
        for route in routes:
            stack = signal_review.route_stack(route, scope, clip.clip_id, clip.subject)
            if stack is not None:
                first = int(np.searchsorted(real['times'], stack[0][0] - 1e-6))
                sources[route] = (stack[1], stack[2], first)
        for name, source in sources.items():
            acc, gyro = source[0], source[1]
            first = source[2] if len(source) == 3 else 0
            if acc.ndim == 3:
                acc, gyro = acc[None], gyro[None]                      # one "seed"
            for s, sid in enumerate(SENSOR_IDS):
                for signal, virtual, recorded in [('acc', acc, real['acc']), ('gyro', gyro, real['gyro'])]:
                    per_seed = [compare(recorded[s, first:first + virtual.shape[2]], virtual[k, s]) for k in range(virtual.shape[0])]
                    for a in range(3):
                        keys = [k for k in per_seed[0][a] if k != 'axis']
                        rows.append(dict(route=name, clip_id=clip.clip_id, subject=clip.subject, task=clip.task, condition=clip.condition, sensor=sid,
                                         region=REGION[sid], signal=signal, axis='XYZ'[a],
                                         **{k: float(np.nanmean([seed[a].get(k, np.nan) for seed in per_seed])) for k in keys}))
    return pd.DataFrame(rows)


def by_task(table):
    values = [c for c in table.columns if c.startswith(('correlation', 'gain', 'coherence'))]
    person = table.groupby(['route', 'task', 'region', 'signal', 'subject'])[values].mean().reset_index()
    out = person.groupby(['route', 'task', 'region', 'signal'])[values].mean().reset_index()
    out['participants'] = person.groupby(['route', 'task', 'region', 'signal']).subject.nunique().to_numpy()
    return out


def figure(summary, scope, routes):
    import sys
    sys.path.insert(0, str(paths.PROJECT / 'reconstruct_sensors_by_camera/Evaluation/supplement_results'))
    import common_supp as c
    from .report import colors
    plt = c.style()
    palette = colors(c) | {'P1': '#8a5cc2'}
    tasks = ['walk', 'turn_360', 'sit_to_stand', 'tug', 'sway']
    names = dict(walk='Walk', turn_360='360° turn', sit_to_stand='Chair rise', tug='TUG', sway='Sway')
    present = [r for r in ['R0', 'P1', 'B-camera', 'B-folds', 'B'] if r in set(summary.route)]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.2), sharey=True)
    for i, signal in enumerate(['acc', 'gyro']):
        for j, region in enumerate(['trunk', 'legs', 'arms']):
            axis = axes[i, j]
            part = summary[(summary.signal == signal) & (summary.region == region)]
            width = .8 / len(present)
            for k, route in enumerate(present):
                heights = [float(part[(part.route == route) & (part.task == t)].correlation_6hz.mean()) for t in tasks]
                axis.bar(np.arange(len(tasks)) - .4 + (k + .5) * width, heights, width * .9, color=palette[route], label=route)
            axis.axhline(0, color=c.BASELINE, linewidth=.8)
            axis.set_xticks(range(len(tasks)))
            axis.set_xticklabels([names[t] for t in tasks], fontsize=9)
            axis.set_title(f'{"Accelerometer" if signal == "acc" else "Gyroscope"}, {region}')
            axis.set_ylim(-.25, 1)
    for axis in axes[:, 0]:
        axis.set_ylabel('Correlation with recorded (≤ 6 Hz)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(present), loc='upper center', bbox_to_anchor=(.5, 1.04), columnspacing=1.2, handlelength=1.0)
    fig.tight_layout(pad=.5)
    c.save(fig, paths.figure(scope, 'signal_agreement'))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--routes', nargs='+', required=True)
    args = parser.parse_args()
    output = paths.RESULTS / 'signal_agreement'
    output.mkdir(parents=True, exist_ok=True)
    table = collect(args.scope, args.routes)
    table.to_csv(output / f'{args.scope}_by_clip.csv', index=False)
    summary = by_task(table)
    summary.to_csv(output / f'{args.scope}_by_task.csv', index=False)
    figure(summary, args.scope, args.routes)
    show = summary[summary.region == 'trunk'].pivot_table(index=['signal', 'task'], columns='route', values='correlation_6hz')
    print(show.round(2).to_string())
    print(summary[summary.region == 'trunk'].pivot_table(index=['signal', 'task'], columns='route', values='gain').round(2).to_string())


if __name__ == '__main__':
    main()
