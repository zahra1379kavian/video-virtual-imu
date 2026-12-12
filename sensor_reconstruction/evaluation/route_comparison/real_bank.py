"""Recorded IMU of every clip on its paired interval, as plain arrays (the "measuring stick" data).

The arrays are exactly what the frozen extractor reads for the recorded side of a comparison
(`load_trial` + `crop_video` on the paired interval): accelerometer in m/s^2 including gravity and
gyroscope in rad/s, both in the calibrated segment frame X forward, Y left, Z up, at 128 Hz.

Uses of the recorded IMU are restricted by PLAN.md section 2:
  A   other participants only, per fold (convention choice, simulator corrections, rank grounding, filter)
  B   the clip's own IMU for the published geometric alignment (labelled), other participants for calibration
Every function that fits something takes an explicit list of training participants; `tests/test_leakage.py`
checks that a held-out participant never enters.

Output:  outputs/real_bank/<scope>/<clip_id>.npz   times (N,), acc (15,N,3), gyro (15,N,3), sensors (15,)
Run:     $PY -m route_comparison.real_bank --scope dev        (extractor environment)
"""
import argparse

import numpy as np

from . import manifest, paths

SENSOR_IDS = list(paths.SENSOR_SITES)


def bank_folder(scope):
    return paths.ROUTES / 'real_bank' / scope


def build(scope):
    paths.use_frozen_project()
    from extract_imu_features import load_trial
    from sensor_reconstruction.compare_pilot import crop_video

    folder = bank_folder(scope)
    folder.mkdir(parents=True, exist_ok=True)
    clips = manifest.load('clips', scope)
    for row in clips.itertuples():
        target = folder / f'{row.clip_id}.npz'
        if target.is_file():
            continue
        trial = crop_video(load_trial(row.aligned), row.paired_start_s, row.paired_end_s)
        missing = [sid for sid in SENSOR_IDS if sid not in trial['sensors']]
        if missing:
            raise ValueError(f'{row.clip_id}: recorded file lacks sensors {missing}')
        valid = trial['valid'].copy()
        for sid in SENSOR_IDS:
            valid &= trial['sensors'][sid]['valid']
        np.savez_compressed(target, times=trial['video_t'], valid=valid, sensors=np.array(SENSOR_IDS),
                            acc=np.stack([trial['sensors'][sid]['values']['Accelerometer'] for sid in SENSOR_IDS]).astype(np.float32),
                            gyro=np.stack([trial['sensors'][sid]['values']['Gyroscope'] for sid in SENSOR_IDS]).astype(np.float32),
                            subject=row.subject, task=row.task, condition=row.condition, rate_hz=float(trial['fs']))
    print(f'{scope}: {len(clips)} clips in {folder}')


def load(scope, clip_id):
    data = np.load(bank_folder(scope) / f'{clip_id}.npz', allow_pickle=False)
    return dict(times=data['times'], valid=data['valid'], acc=data['acc'].astype(float), gyro=data['gyro'].astype(float),
                subject=str(data['subject']), task=str(data['task']), condition=str(data['condition']), rate_hz=float(data['rate_hz']))


def windows(signal, length):
    """Non-overlapping windows of `length` samples along the time axis of (..., N, C) -> (..., W, length, C)."""
    count = signal.shape[-2] // length
    trimmed = signal[..., :count * length, :]
    return trimmed.reshape(*signal.shape[:-2], count, length, signal.shape[-1])


def training_windows(scope, subjects, task, sensor_index, seconds=2.0, rate=paths.NATIVE_RATE_HZ):
    """All 2 s recorded windows (W, 256, 6) [acc xyz, gyro xyz] of one task and sensor from the given participants only."""
    clips = manifest.load('clips', scope)
    clips = clips[clips.subject.isin(list(subjects)) & (clips.task == task)]
    length, parts, owners = int(round(seconds * rate)), [], []
    for row in clips.itertuples():
        data = load(scope, row.clip_id)
        signal = np.concatenate([data['acc'][sensor_index], data['gyro'][sensor_index]], axis=1)
        if not data['valid'].all():
            continue
        part = windows(signal, length)
        parts.append(part)
        owners += [row.subject] * len(part)
    if not parts:
        return np.zeros((0, length, 6)), []
    return np.concatenate(parts), owners


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    build(parser.parse_args().scope)


if __name__ == '__main__':
    main()
