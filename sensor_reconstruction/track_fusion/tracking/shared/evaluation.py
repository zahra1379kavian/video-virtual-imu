"""Score native-clock virtual IMUs against the recorded channels and frozen features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import spearmanr

from .inputs import FROZEN, PARTS, RUN, catalog

from sensor_reconstruction.compare_pilot import crop_video, extract_features, load_trial

BANDS = {'size': (.1, 6.), 'slow': (.1, 1.), 'mid': (1., 3.), 'high': (3., 6.), 'sway_wave': (.5, 1.)}
FEATURE_KEYS = ['feature', 'measure', 'side', 'axis', 'unit', 'sensors', 'signal_source', 'sway_feature_id']
CLIP_KEYS = ['clip_id', 'subject', 'task', 'condition', 'cohort']
SIG_KEYS = CLIP_KEYS + ['sensor', 'signal', 'band']
GRAVITY = np.array([0., 0., 9.80665])


def rms(x):
    return np.sqrt(np.mean(np.sum(x * x, axis=-1)))


def band(x, fs, lo, hi):
    x = np.asarray(x, dtype=float)
    sos = butter(2, [lo, hi], btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, x - np.mean(x, axis=0), axis=0)


def longest(valid):
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    if not len(edges):
        return slice(0, 0)
    i = np.argmax(edges[1::2] - edges[::2])
    return slice(*edges[2 * i:2 * i + 2])


def held_half_share(x, y):
    # Each half is scored with a sensor-axis map fitted on the opposite half.
    if rms(y) < 1e-10:
        return np.nan
    midpoint = len(x) // 2
    sections = [slice(None, midpoint), slice(midpoint, None)]
    errors = []
    for train, test in [sections, sections[::-1]]:
        a, b = x[train], y[train]
        cov = a.T @ a
        penalty = .02 * np.trace(cov) / len(cov) + 1e-10
        coef = np.linalg.solve(cov + penalty * np.eye(len(cov)), a.T @ b)
        errors.append(np.sum((y[test] - x[test] @ coef) ** 2))
    return 1 - sum(errors) / np.sum(y ** 2)


def load_paired_clip(row, path):
    return crop_video(load_trial(path), row['paired_start_s'] - 1e-7, row['paired_end_s'] + 1e-7)


def check_paired_samples(reference, trial, path):
    np.testing.assert_array_equal(reference['time_us'], trial['time_us'], err_msg=str(path))
    np.testing.assert_allclose(reference['video_t'], trial['video_t'], atol=1e-7, rtol=0, err_msg=str(path))


def load_pair(row):
    trials = [load_paired_clip(row, row[key]) for key in ['real_aligned_imu', 'simulated_imu']]
    a, b = trials
    check_paired_samples(a, b, row['simulated_imu'])
    return trials


def signal_scores(meta, real, candidates):
    result = []
    fs = real['fs']
    for sensor in PARTS:
        if sensor not in real['sensors']:
            continue
        for signal in ['Accelerometer', 'Gyroscope']:
            names = list(candidates)
            trials = [real, *candidates.values()]
            values = [t['sensors'][sensor]['values'][signal] for t in trials]
            valid = np.logical_and.reduce([t['valid'] & t['sensors'][sensor]['valid'] & np.isfinite(v).all(1) for t, v in zip(trials, values)])
            sl = longest(valid)
            seconds = (sl.stop - sl.start) / fs
            if seconds < 2.5:
                continue
            for label, (lo, hi) in BANDS.items():
                if label == 'sway_wave' and meta['task'] != 'sway':
                    continue
                data = band(np.stack([x[sl] for x in values], axis=1), fs, lo, hi)
                y = data[:, 0]
                real_size = rms(y)
                for i, method in enumerate(names, 1):
                    x = data[:, i]
                    virtual_size = rms(x)
                    denom = real_size * virtual_size
                    corr = np.mean(np.sum(x * y, axis=1)) / denom if denom > 1e-12 else 0.
                    share = held_half_share(x, y)
                    result.append(meta | dict(sensor=sensor, signal=signal, band=label, method=method, seconds=seconds, real_rms=real_size, virtual_rms=virtual_size, size_ratio=virtual_size / real_size if real_size > 1e-10 else np.nan, waveform_share=share, aligned_correlation=corr))
    return result


def normalize_feature_ids(table):
    return table.assign(sway_feature_id=table.sway_feature_id.fillna('').astype(str).str.replace(r'^(\d+)\.0+$', r'\1', regex=True))


def feature_rows(rows, meta, method):
    table = pd.DataFrame(rows).reindex(columns=FEATURE_KEYS + ['value'])
    for col in FEATURE_KEYS:
        table[col] = table[col].fillna('').astype(str)
    table['value'] = pd.to_numeric(table.value, errors='coerce')
    table = normalize_feature_ids(table).dropna(subset=['value']).groupby(FEATURE_KEYS, as_index=False).value.mean()
    return table.assign(**meta, method=method)


def icc(a, b):
    values = np.column_stack([a, b])
    n = len(values)
    if n < 3:
        return np.nan
    row, col, mean = values.mean(1), values.mean(0), values.mean()
    between = 2 * np.sum((row - mean) ** 2) / (n - 1)
    source = n * np.sum((col - mean) ** 2)
    resid = np.sum((values - row[:, None] - col + mean) ** 2) / (n - 1)
    denom = between + resid + (2 / n) * (source - resid)
    return (between - resid) / denom if denom > 1e-15 else np.nan


def agreement(truth, estimate):
    ok = np.isfinite(truth) & np.isfinite(estimate)
    a, b = np.asarray(truth)[ok], np.asarray(estimate)[ok]
    if len(a) < 3:
        return dict(n=len(a), icc=np.nan, rho=np.nan, mae=np.nan)
    rho = spearmanr(a, b).statistic if min(np.std(a), np.std(b)) > 1e-12 else np.nan
    return dict(n=len(a), icc=icc(a, b), rho=rho, mae=np.mean(np.abs(a - b)))


def feature_agreement(table):
    keys = ['task', 'condition', 'cohort'] + FEATURE_KEYS
    people = normalize_feature_ids(table).groupby(keys + ['subject', 'method'], as_index=False).value.mean()
    pivot = people.pivot(index=keys + ['subject'], columns='method', values='value').reset_index()
    metrics = []
    value_cols = [k for k in pivot.columns if k not in keys + ['subject', 'real']]
    for key, group in pivot.groupby(keys, dropna=False):
        identifiers = dict(zip(keys, key))
        actual = group.real.to_numpy()
        if np.isfinite(actual).sum() < 3:
            continue
        for method in value_cols:
            keep = group.real.notna() & group[method].notna()
            if keep.sum() < 3:
                continue
            reference, estimate = group.loc[keep, ['real', method]].to_numpy().T
            # The control for each participant uses all other available recorded participants.
            others = (np.nansum(actual) - reference) / (np.isfinite(actual).sum() - 1)
            metrics.append(identifiers | dict(method=method, other_person_mae=np.mean(np.abs(reference - others))) | agreement(reference, estimate))
    return pd.DataFrame(metrics, columns=keys + ['method', 'other_person_mae', 'n', 'icc', 'rho', 'mae'])


def summarize_signals(scores):
    keys = ['task', 'condition', 'cohort', 'sensor', 'signal', 'band', 'method']
    values = ['size_ratio', 'waveform_share', 'aligned_correlation']
    people = scores.groupby(keys + ['subject'], as_index=False)[values].median()
    return people.groupby(keys, as_index=False).agg(size_ratio=('size_ratio', 'median'), waveform_share=('waveform_share', 'median'), aligned_correlation=('aligned_correlation', 'median'), participants=('subject', 'nunique'))


def baseline(row):
    meta = {k: row[k] for k in CLIP_KEYS}
    real, virtual = load_pair(row)
    scores = signal_scores(meta, real, {'baseline': virtual})
    features = [feature_rows(pd.read_csv(row[key]).to_dict('records'), meta, method) for key, method in [('real_features', 'real'), ('simulated_features', 'baseline')]]
    return scores, pd.concat(features, ignore_index=True)


def full_record(job):
    row, output = job
    meta = {k: row[k] for k in CLIP_KEYS}
    trial = load_trial(row['real_aligned_imu'])
    rows, _ = extract_features(trial, output / 'full_details' / row['clip_id'])
    return feature_rows(rows, meta, 'full_record').assign(recording=row['real_aligned_imu'])


def run_baseline(output, workers):
    output.mkdir(parents=True, exist_ok=True)
    clips = catalog()
    scores, features = [], []
    with ProcessPoolExecutor(workers) as pool:
        for i, (signal, feature) in enumerate(pool.map(baseline, clips.to_dict('records')), 1):
            scores.extend(signal)
            features.append(feature)
            if i % 40 == 0 or i == len(clips):
                print(f'Baseline {i}/{len(clips)} paired clips', flush=True)
        score_table = pd.DataFrame(scores)
        summarize_signals(score_table).to_csv(output / 'baseline_signal_summary.csv', index=False)
        score_table.to_csv(output / 'baseline_signal_clips.csv', index=False)
        feature_table = pd.concat(features, ignore_index=True)
        feature_table.to_csv(output / 'baseline_features.csv', index=False)
        feature_agreement(feature_table).to_csv(output / 'baseline_feature_agreement.csv', index=False)
        merged = clips.drop_duplicates('real_aligned_imu')
        jobs = [(row, output) for row in merged.to_dict('records')]
        full = pd.concat(pool.map(full_record, jobs), ignore_index=True)
    full = full.drop(columns='clip_id').merge(clips[['clip_id', 'real_aligned_imu']], left_on='recording', right_on='real_aligned_imu').drop(columns=['recording', 'real_aligned_imu'])
    full.to_csv(output / 'real_full_features.csv', index=False)
    feature_agreement(pd.concat([full, feature_table[feature_table.method.eq('real')]])).to_csv(output / 'feature_ceiling.csv', index=False)
    print(f'Full-record ceiling from {len(merged)} recordings', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, default=RUN)
    args = parser.parse_args()
    run_baseline(args.output, args.workers)
