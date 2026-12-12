"""Match projected body rotation to integrated world-vertical lumbar gyroscope."""

import json

import h5py
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from .reference import native_trial


def fit_turn_projection(video_times, widths, imu_times, yaw, min_coverage=.8, min_score=.7, min_margin=.05, step_s=.02):
    """Fit camera projection coefficients at each lag, retaining competing peaks."""
    video_times, widths = np.asarray(video_times), np.asarray(widths)
    if widths.ndim == 1:
        widths = widths[:, None]
    finite = np.isfinite(widths).all(axis=1)
    duration = min(np.ptp(video_times), np.ptp(imu_times))
    required = max(4, min_coverage * duration)
    offsets = np.arange(video_times[0] - imu_times[-1] + required, video_times[-1] - imu_times[0] - required + step_s / 2, step_s)
    scores, coverage = [], []
    for offset in offsets:
        angle = np.interp(video_times - offset, imu_times, yaw, left=np.nan, right=np.nan)
        valid = finite & np.isfinite(angle)
        indices = np.flatnonzero(valid)
        ratio = valid.sum() / max(1, np.isfinite(angle).sum())
        if len(indices) < 30 or ratio < min_coverage or video_times[indices[-1]] - video_times[indices[0]] < required or np.ptp(angle[valid]) < np.pi:
            scores.append(-1.)
            coverage.append(float(ratio))
            continue
        design = np.column_stack([np.cos(angle[valid]), np.sin(angle[valid]), np.ones(valid.sum())])
        values = widths[valid]
        variation = float(np.sum((values - values.mean(axis=0)) ** 2))
        fit, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
        residual = float(np.sum((values - design @ fit) ** 2))
        score = float(np.sqrt(max(0, 1 - residual / variation))) if rank == 3 and variation / values.size > .0025 else -1.
        scores.append(score)
        coverage.append(float(ratio))
    report = dict(status='unresolved', method='gyro_yaw_projected_body_width', rate=1.0, reasons=[])
    if not scores or max(scores) < 0:
        return report | dict(reasons=['Insufficient valid projected rotation or overlap.'])
    best = int(np.argmax(scores))
    peaks = list(find_peaks(scores)[0]) + [0, len(scores) - 1]
    competitors = [i for i in peaks if scores[i] >= 0 and abs(offsets[i] - offsets[best]) >= 1]
    second = max(competitors, key=lambda i: scores[i]) if competitors else None
    margin = scores[best] - scores[second] if second is not None else None
    report.update(offset_s=float(offsets[best]), correlation=scores[best], coverage=coverage[best], peak_margin=margin, competing_peak=dict(offset_s=float(offsets[second]), correlation=scores[second]) if second is not None else None)
    if scores[best] < min_score:
        report['reasons'].append('Projected-turn fit is below the motion score threshold.')
    if margin is not None and margin < min_margin:
        report['reasons'].append('Projected turn has an ambiguous competing timing peak.')
    if best in (0, len(scores) - 1) or any(value < 0 for value in scores[max(0, best - 1):best + 2]):
        report['reasons'].append('Projected-turn peak lies at the usable-overlap boundary.')
    report['status'] = 'estimated' if not report['reasons'] else 'unresolved'
    report['definition'] = 'Signed shoulder/hip widths divided by torso length; least-squares camera projection a*cos(yaw)+b*sin(yaw)+c. Yaw integrates calibrated lumbar gyro projected onto world vertical. Score is sqrt(explained variance), not angular agreement or independent timing accuracy.'
    return report


def turn_anchor(snapshot, record, pose_path):
    trial, _, _ = native_trial(snapshot, record)
    sensor = trial['sensors']['6360']
    values = sensor['values']
    valid = trial['valid'] & sensor['valid']
    valid &= np.isfinite(values['Gyroscope']).all(axis=1) & np.isfinite(values['Orientation']).all(axis=1)
    times = (trial['time_us'].astype(np.int64) - record['origin_us']) / 1e6
    if not valid.all() or np.any(np.diff(times) > .1):
        raise ValueError('Turn gyroscope has gaps; uninterrupted rotation is required for projection matching.')
    rotation = Rotation.from_quat(values['Orientation'][:, [1, 2, 3, 0]])
    yaw = cumulative_trapezoid(rotation.apply(values['Gyroscope'])[:, 2], times, initial=0)
    with h5py.File(pose_path, 'r') as handle:
        video_times = handle['timestamps'][:]
        if np.any(np.diff(video_times) <= 0) or not np.isfinite(video_times).all():
            raise ValueError('Turn pose timestamps are not finite and increasing.')
        names = json.loads(handle.attrs['keypoint_names'])
        joints = [names.index(name) for name in ('left_shoulder', 'right_shoulder', 'left_hip', 'right_hip')]
        points = handle['keypoints/clean_xy'][:][:, joints]
        valid = handle['flags/usable_raw'][:][:, joints].all(axis=1) & ~handle['flags/interpolated'][:][:, joints].any(axis=1)
        tracks = handle['track_id'][:]
        valid &= tracks >= 0
        ids, counts = np.unique(tracks[valid], return_counts=True)
        if len(ids):
            valid &= tracks == ids[np.argmax(counts)]
        valid &= np.r_[True, tracks[1:] == tracks[:-1]] & np.r_[tracks[1:] == tracks[:-1], True]
        height = np.linalg.norm(points[:, :2].mean(axis=1) - points[:, 2:].mean(axis=1), axis=1)
        valid &= np.isfinite(points).all(axis=(1, 2)) & (height > 0)
        widths = np.column_stack([points[:, 0, 0] - points[:, 1, 0], points[:, 2, 0] - points[:, 3, 0]]) / np.where(height > 0, height, np.nan)[:, None]
        widths[~valid] = np.nan
    return fit_turn_projection(video_times, widths, times, yaw)
