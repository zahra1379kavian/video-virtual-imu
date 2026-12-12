"""Relative 3D geometry; no global translation, floor, forces or subject-calibrated distances."""

import numpy as np
from scipy.signal import butter, sosfiltfilt

from feature_math import angle, segments


SIDES = ['left', 'right']
BONES = [('pelvis', 'spine'), ('spine', 'thorax')]
BONES += [(f'{side}_{a}', f'{side}_{b}') for side in SIDES for a, b in [('hip', 'knee'), ('knee', 'ankle'), ('shoulder', 'elbow'), ('elbow', 'wrist')]]


def unit_vector(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    result = np.full(vector.shape, np.nan)
    np.divide(vector, length, out=result, where=length > 1e-8)
    return result


def inference_window_breaks(times, metadata):
    breaks = np.zeros(len(times), dtype=bool)
    for record in metadata.get('segments', []):
        count = record.get('uniform_frames', 0)
        if count < 2:
            continue
        step = (record['uniform_stop'] - record['uniform_start']) / (count - 1)
        for window in record.get('windows', [])[1:]:
            boundary = record['uniform_start'] + window['retained_start'] * step
            index = int(np.searchsorted(times, boundary))
            if 0 < index < len(times):
                breaks[index] = True
    return breaks


def smooth_pose(xyz, times, identities, cutoff_hz=5):
    result = xyz.copy()
    filtered = np.zeros(len(times), dtype=bool)
    if cutoff_hz == 0:
        return result, filtered
    for start, stop in segments(np.isfinite(xyz).all(axis=(1, 2)), times, identities):
        if stop - start <= 15:
            continue
        local_times = times[start:stop]
        rate = (len(local_times) - 1) / (local_times[-1] - local_times[0])
        if cutoff_hz >= rate / 2:
            continue
        grid = np.linspace(local_times[0], local_times[-1], len(local_times))
        values = xyz[start:stop].reshape(stop - start, -1)
        uniform = np.stack([np.interp(grid, local_times, column) for column in values.T], axis=1)
        smoothed = sosfiltfilt(butter(4, cutoff_hz, fs=rate, output='sos'), uniform, axis=0)
        original = np.stack([np.interp(local_times, grid, column) for column in smoothed.T], axis=1)
        result[start:stop] = original.reshape(stop - start, xyz.shape[1], 3)
        filtered[start:stop] = True
    return result, filtered


def relative_geometry(xyz, names):
    point = {name: xyz[:, index] for index, name in enumerate(names)}
    pelvis = point['pelvis']
    up = unit_vector(point['thorax'] - pelvis)
    right = point['right_hip'] - point['left_hip']
    right = unit_vector(right - np.sum(right * up, axis=1)[:, None] * up)
    forward = unit_vector(np.cross(up, right))
    axes = np.stack([forward, right, up], axis=2)
    legs = [np.linalg.norm(point[f'{side}_hip'] - point[f'{side}_knee'], axis=1) + np.linalg.norm(point[f'{side}_knee'] - point[f'{side}_ankle'], axis=1) for side in SIDES]
    lengths = np.mean(legs, axis=0)
    usable = lengths[np.isfinite(lengths) & (lengths > 1e-8)]
    scale = float(np.median(usable)) if len(usable) else np.nan
    signals, wrists, ankles = {}, {}, {}
    for side in SIDES:
        hip, knee, ankle = [point[f'{side}_{name}'] for name in ['hip', 'knee', 'ankle']]
        shoulder, elbow, wrist = [point[f'{side}_{name}'] for name in ['shoulder', 'elbow', 'wrist']]
        signals[f'{side}_knee_flexion'] = 180 - angle(hip, knee, ankle)
        signals[f'{side}_elbow_flexion'] = 180 - angle(shoulder, elbow, wrist)
        thigh = np.einsum('fi,fij->fj', knee - hip, axes)
        signals[f'{side}_thigh_forward_proxy'] = np.degrees(np.arctan2(thigh[:, 0], -thigh[:, 2]))
        signals[f'{side}_thigh_outward_proxy'] = np.degrees(np.arctan2(thigh[:, 1] * (1 if side == 'right' else -1), np.hypot(thigh[:, 0], thigh[:, 2])))
        wrists[side] = np.einsum('fi,fij->fj', wrist - pelvis, axes) / scale
        ankles[side] = np.einsum('fi,fij->fj', ankle - pelvis, axes) / scale
    signals['local_trunk_bend'] = 180 - angle(pelvis, point['spine'], point['thorax'])
    shoulder_line = point['right_shoulder'] - point['left_shoulder']
    signals['shoulder_pelvis_twist_proxy'] = np.degrees(np.arctan2(np.sum(shoulder_line * forward, axis=1), np.sum(shoulder_line * right, axis=1)))
    return signals, wrists, ankles, scale


def angular_velocity(signal, times, identities, filtered):
    velocity = np.full(len(times), np.nan)
    for start, stop in segments(np.isfinite(signal) & filtered, times, identities):
        if stop - start < 4:
            continue
        unwrapped = np.degrees(np.unwrap(np.radians(signal[start:stop])))
        velocity[start + 1:stop - 1] = np.gradient(unwrapped, times[start:stop])[1:-1]
    return velocity


def bout_ranges(signal, times, identities, min_duration=1):
    values = []
    for start, stop in segments(np.isfinite(signal), times, identities):
        if stop - start >= 2 and times[stop - 1] - times[start] >= min_duration:
            unwrapped = np.degrees(np.unwrap(np.radians(signal[start:stop])))
            values.append(float(np.ptp(unwrapped)))
    return values


def check_windows(observations, times, identities, valid):
    cycles = []
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0
    for item in observations:
        start, end = item['start_s'], item['end_s']
        indices = np.flatnonzero((times >= start - 1e-6) & (times <= end + 1e-6))
        reason = ''
        if len(indices) < 4 or abs(times[indices[0]] - start) > dt / 2 + 1e-6 or abs(times[indices[-1]] - end) > dt / 2 + 1e-6:
            reason = 'incomplete timestamp coverage'
        elif not valid[indices].all() or len(segments(valid[indices], times[indices], identities[indices])) != 1 or identities[indices[0]] < 0:
            reason = 'missing prediction, identity/segment change or timestamp gap'
        row = dict(side=item.get('side', 'both'), start_s=start, end_s=end, duration_s=end - start, reviewed=bool(item.get('reviewed', False)), accepted=not reason, rejection_reason=reason)
        row.update(start_frame=int(indices[0]) if len(indices) else None, end_frame=int(indices[-1]) if len(indices) else None)
        cycles.append(row)
    return cycles


def check_cycles(observations, times, identities, valid):
    return check_windows([item for item in observations if item['measure'] == 'stride time'], times, identities, valid)


def cycle_values(signal, times, cycles, side=None, angular=False):
    phase = np.linspace(0, 100, 101)
    values, retained = [], []
    for cycle in cycles:
        if not cycle['accepted'] or side is not None and cycle['side'] != side:
            continue
        start, stop = cycle['start_frame'], cycle['end_frame'] + 1
        if not np.isfinite(signal[start:stop]).all():
            continue
        local_phase = 100 * (times[start:stop] - cycle['start_s']) / cycle['duration_s']
        local_signal = np.degrees(np.unwrap(np.radians(signal[start:stop]))) if angular else signal[start:stop]
        values.append(np.interp(phase, local_phase, local_signal))
        retained.append(cycle)
    return phase, np.asarray(values).reshape(-1, 101), retained


def paired_cycle_values(first, second, times, cycles):
    retained = [cycle for cycle in cycles if cycle['accepted'] and np.isfinite(first[cycle['start_frame']:cycle['end_frame'] + 1]).all() and np.isfinite(second[cycle['start_frame']:cycle['end_frame'] + 1]).all()]
    return cycle_values(first, times, retained)[1], cycle_values(second, times, retained)[1]


def relative_travel(points, times, identities, min_duration=1):
    path, duration = 0.0, 0.0
    for start, stop in segments(np.isfinite(points).all(axis=1), times, identities):
        if stop - start < 2 or times[stop - 1] - times[start] < min_duration:
            continue
        path += float(np.linalg.norm(np.diff(points[start:stop], axis=0), axis=1).sum())
        duration += float(times[stop - 1] - times[start])
    return path / duration if duration > 0 else None, duration


def symmetric_difference(left, right):
    denominator = .5 * (abs(left) + abs(right))
    return 100 * abs(left - right) / denominator if denominator > 1e-8 else np.nan


def waveform_correlation(first, second):
    if not np.isfinite(first).all() or not np.isfinite(second).all() or np.std(first) < 1e-8 or np.std(second) < 1e-8:
        return np.nan
    return float(np.corrcoef(first, second)[0, 1])
