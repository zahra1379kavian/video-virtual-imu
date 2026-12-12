"""Measure identical two-second windows of real and virtual lumbar IMU signals."""

from study_paths import FUSION_ARCHIVE, TRACKING_CACHE

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'validation/landmark_tracking/coverage_checks'))
from height_gait import COHORTS, OUTPUT as STRICT, virtual_imu

STANDING = FUSION_ARCHIVE / 'Evaluation/step/results/standing'
OUT = TRACKING_CACHE / 'activity'
FEATURES = [f'{signal}_{axis}_{stat}' for stat in ['rms', 'p95'] for signal in ['acc', 'gyro'] for axis in ['x', 'y', 'z']]


def window_features(signals, times, valid, fs):
    valid = valid & np.logical_and.reduce([np.isfinite(x).all(axis=1) for x in signals.values()])
    indices = np.flatnonzero(valid)
    gaps = (np.diff(indices) != 1) | (np.diff(times[indices]) > 1.5 / fs)
    width = round(2 * fs)
    windows = []
    for run in np.split(indices, np.flatnonzero(gaps) + 1):
        windows.extend(run[:len(run) // width * width].reshape(-1, width))
    if not windows:
        return [], 0
    sos = butter(4, 6, fs=fs, output='sos')
    output = []
    for source, values in signals.items():
        block = sosfiltfilt(sos, values[windows, :], axis=1)
        block[:, :, :3] -= block[:, :, :3].mean(axis=1, keepdims=True)
        rms = np.sqrt(np.mean(block ** 2, axis=1))
        p95 = np.percentile(np.abs(block), 95, axis=1)
        features = np.column_stack([rms, p95]).mean(axis=0)
        output.append(dict(method=source, **dict(zip(FEATURES, features))))
    return output, len(windows)


def lumbar(path, row):
    with h5py.File(path) as h:
        meta = json.loads(h.attrs['alignment_metadata'])
        assert (meta['subject'], meta['task']) == (row.subject, row.task)
        native = h['Native']
        times = native['timestamps'][:]
        a, b = np.searchsorted(times, [row.paired_start_s - 1e-7, row.paired_end_s + 1e-7])
        lumbar = native['Sensors/6360']
        values = np.column_stack([lumbar[k][a:b] for k in ['Accelerometer', 'Gyroscope']])
        valid = native['valid'][a:b] & lumbar['valid'][a:b]
        return times[a:b], native['Time'][a:b], values, valid, times, slice(a, b)


def motion_clip(row):
    real_t, epoch, real, valid, _, _ = lumbar(row.real_aligned_imu, row)
    t, syn_epoch, current, syn_valid, full_times, interval = lumbar(row.simulated_imu, row)
    np.testing.assert_allclose(real_t, t, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(epoch, syn_epoch)
    assert len(t) == row.paired_samples
    height = current
    fs = 1 / np.median(np.diff(full_times))
    if row.task == 'walk':
        with np.load(Path(row.clip) / 'simulation/motion.npz') as archive:
            motion = dict(archive)
        motion['rest'] *= row.height_scale
        motion['translation'] *= row.height_scale
        _, readings, _, _ = virtual_imu.simulate(motion, rate=fs, cutoff=6, target_times=full_times)
        height = np.column_stack([readings['6360'][k][interval] for k in ['acceleration', 'gyroscope']])
    values = dict(real=real, current=current, height=height, height_standing=height)
    return window_features(values, epoch * 1e-6, valid & syn_valid, fs)


def process(row):
    if row.task == 'walk' and not np.isfinite(row.height_scale):
        features, n, status = [], 0, 'missing recorded height'
    else:
        if row.task == 'sway':
            with np.load(STANDING / row.file) as data:
                values = dict(real=data['real'], current=data['current'], height=data['current'], height_standing=data['standing'])
                features, n = window_features(values, data['t'], data['valid'], float(data['fs']))
        else:
            features, n = motion_clip(row)
        status = 'included' if n else 'no shared two-second window'
    metadata = dict(subject=row.subject, task=row.task, condition=row.condition, clip=Path(row.clip).name, windows=n)
    return [metadata | f for f in features], metadata | dict(status=status)


def run(workers):
    catalog = pd.concat([pd.read_csv(path / 'dataset_catalog.csv') for path in COHORTS.values()])
    motion = catalog[catalog.task.isin(['walk', 'turn_360', 'sit_to_stand'])].copy()
    scales = pd.read_csv(STRICT / 'height_gait_by_participant.csv').set_index('subject').height_scale
    motion['height_scale'] = motion.subject.map(scales)
    standing = pd.read_csv(STANDING / 'clips.csv').assign(task='sway')
    data = pd.concat([motion, standing], ignore_index=True)
    assert data['clip'].map(lambda p: Path(p).name).is_unique
    jobs = [SimpleNamespace(**row) for row in data.to_dict('records')]
    samples, clips = [], []
    with ProcessPoolExecutor(workers) as pool:
        for features, clip in pool.map(process, jobs):
            samples.extend(features)
            clips.append(clip)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(samples).to_csv(OUT / 'clip_features.csv', index=False)
    table = pd.DataFrame(clips)
    table.to_csv(OUT / 'clips.csv', index=False)
    print(table.groupby(['task', 'status']).size().to_string(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    run(parser.parse_args().workers)
