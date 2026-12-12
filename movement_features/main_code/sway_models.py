"""Landmark CoM approximations and conditional sway calculations."""

import numpy as np
from scipy.integrate import trapezoid

from sway_catalog import sway_row


COM_SOURCE = 'Dempster (1955), Space Requirements of the Seated Operator, WADC TR 55-159; landmark endpoint adaptations documented in sway_methods.rst; video segment-weighting precedent: Engel et al. (2025), https://doi.org/10.1186/s12984-025-01570-7'


def default_segments():
    segments = [dict(mass_fraction=.081, proximal={'nose': 1}, distal={'nose': 1}, com_fraction=0), dict(mass_fraction=.497, proximal={'left_hip': .5, 'right_hip': .5}, distal={'left_shoulder': .5, 'right_shoulder': .5}, com_fraction=.5)]
    for side in ('left', 'right'):
        for mass, proximal, distal, fraction in [(.028, 'shoulder', 'elbow', .436), (.016, 'elbow', 'wrist', .430), (.006, 'wrist', 'wrist', 0), (.100, 'hip', 'knee', .433), (.0465, 'knee', 'ankle', .433), (.0145, 'heel', 'big_toe', .5)]:
            segments.append(dict(mass_fraction=mass, proximal={f'{side}_{proximal}': 1}, distal={f'{side}_{distal}': 1}, com_fraction=fraction))
    return segments


def segment_center_of_mass(points, names, model=None):
    """Works in image coordinates or translated 3D; never renormalizes missing mass."""
    model = default_segments() if model is None else model
    masses = np.asarray([segment['mass_fraction'] for segment in model], float)
    if not len(model) or not np.isfinite(masses).all() or np.any(masses <= 0) or not np.isclose(masses.sum(), 1):
        raise ValueError('CoM segment mass fractions must be positive and sum to one')
    landmarks = sorted({name for segment in model for key in ('proximal', 'distal') for name, weight in segment[key].items() if weight > 0})
    result = np.zeros((len(points), points.shape[-1]))
    for segment in model:
        fraction = segment['com_fraction']
        if not np.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError('Segment CoM fraction must lie in [0,1] along its proximal-distal line')
        endpoints = []
        for key in ('proximal', 'distal'):
            weights = segment[key]
            if not weights or not all(np.isfinite(weight) and weight >= 0 for weight in weights.values()) or not np.isclose(sum(weights.values()), 1):
                raise ValueError('Endpoint landmark weights must be nonnegative and sum to one')
            endpoint = np.zeros_like(result)
            for name, weight in weights.items():
                if weight:
                    endpoint += weight * points[:, names.index(name)] if name in names else np.full_like(result, np.nan)
            endpoints.append(endpoint)
        result += segment['mass_fraction'] * ((1 - fraction) * endpoints[0] + fraction * endpoints[1])
    return result, landmarks


def pendulum_center_of_mass(angles_degree, config):
    height = config.get('sway_com_height_m')
    if height is None:
        return None, 'Supply sway_com_height_m for the declared rigid inverted-pendulum approximation; body height alone is not a measured pivot-to-CoM length.'
    if isinstance(height, bool) or not np.isfinite(height) or height <= 0:
        raise ValueError('sway_com_height_m must be a finite positive pivot-to-CoM length in metres')
    if not config.get('sway_pendulum_reviewed'):
        return None, 'Confirm sway_pendulum_reviewed for stationary feet and lumbar-angle/rigid-body approximation.'
    pitch, roll = np.radians(angles_degree).T
    position = height * np.column_stack([np.sin(pitch) * np.cos(roll), -np.sin(roll)])
    note = f'Rigid ankle-pivot model, h={height:g} m; x=h*sin(pitch)*cos(roll), y=-h*sin(roll). Lumbar tilt approximates whole-body tilt; ignores hip strategy and pivot translation. This is an estimated CoM trajectory, not force-platform data or uncorrected double integration.'
    return position, note


def angular_features(times, angles, axes, rates=None):
    rows = []
    for index, axis in enumerate(axes):
        signal = angles[:, index]
        centered = signal - signal.mean()
        rate = np.gradient(signal, times, edge_order=2) if rates is None else rates[:, index]
        metrics = [(4, 'rms_angular_sway', np.sqrt(np.mean(centered ** 2)), 'degree'), (5, 'rms_angular_velocity', np.sqrt(np.mean(rate ** 2)), 'degree/s'), (9, 'angular_sway_range', np.ptp(signal), 'degree'), (25, 'mean_absolute_angular_velocity', np.abs(np.diff(signal)).sum() / (times[-1] - times[0]), 'degree/s'), (26, 'mean_angular_orientation', signal.mean(), 'degree')]
        for number, label, value, unit in metrics:
            method = 'Continuous unwrapped angle; RMS about window mean; angular speed=total angular variation/time; RMS velocity uses measured gyro' if rates is not None else 'Continuous unwrapped angle; RMS about window mean; mean angular speed=total variation/time; RMS velocity from d(angle)/dt'
            rows.append(sway_row(number, f'{label}_{axis}', value, unit, method, signal_domain='angle', axis=axis))
    return rows


def angular_zone(times, angles, bounds):
    bounds = np.asarray(bounds, float)
    if bounds.shape != (angles.shape[1], 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError('Angular zone bounds need one [lower, upper] pair per angle axis in degrees')
    inside = ((angles >= bounds[:, 0]) & (angles <= bounds[:, 1])).all(axis=1)
    value = 100 * trapezoid(inside.astype(float), times) / (times[-1] - times[0])
    return sway_row(62, 'time_within_declared_angular_zone', value, '%', f'Trapezoidal time integral of all angles simultaneously inside fixed bounds {bounds.tolist()} degrees / elapsed time; saved angle reference retained', signal_domain='angle')


def joint_sway_features(ankle_angles, hip_angles, reciprocal_index=None):
    rows = []
    for number, label, values in [(22, 'ankle', ankle_angles), (23, 'hip', hip_angles)]:
        valid = values is not None and np.asarray(values).ndim == 2 and np.asarray(values).shape[1] == 2 and len(values) >= 2 and np.isfinite(values).all()
        area = np.prod(np.ptp(values, axis=0)) if valid else None
        rows.append(sway_row(number, f'{label}_angular_range_product_area', area, 'degree^2', 'Range(anatomical AP joint angle)*range(anatomical ML joint angle); requires calibrated synchronous joint angles', '' if valid else 'Calibrated two-axis joint angles are unavailable.', signal_domain='joint_angle'))
    rows.append(sway_row(56, 'ankle_hip_reciprocal_compensatory_index', reciprocal_index, 'ratio', 'Import only an independently verified Najafi reciprocal-compensation result; arbitrary angle correlation is not the published index', '' if reciprocal_index is not None else 'Published RCI convention and compatible calibrated ankle/hip model have not been established.', signal_domain='joint_angle'))
    return rows


def cop_features(com, cop, joint_angles=None):
    com, cop = np.asarray(com, float), np.asarray(cop, float)
    if com.ndim != 2 or com.shape != cop.shape or com.shape[1] != 2 or not np.isfinite(com).all() or not np.isfinite(cop).all():
        raise ValueError('CoM and measured CoP need synchronous finite AP/ML coordinates in the same metre-based reference frame')
    rows = [sway_row(57, 'mean_com_cop_distance', np.linalg.norm(com - cop, axis=1).mean(), 'm', 'Mean Euclidean distance of synchronous CoM and measured CoP in one ground frame', signal_domain='com_cop')]
    if joint_angles is not None:
        joint_angles = np.asarray(joint_angles, float)
        if joint_angles.shape != cop.shape or not np.isfinite(joint_angles).all():
            raise ValueError('Joint angles must share the CoP sample clock and AP/ML axes')
        for axis, angles, signal in zip(('AP', 'ML'), joint_angles.T, cop.T):
            value = np.corrcoef(angles, signal)[0, 1] if min(np.std(angles), np.std(signal)) > 1e-12 else None
            rows.append(sway_row(58, f'joint_angle_cop_correlation_{axis}', value, 'r', 'Pearson joint-angle/CoP correlation on synchronous per-axis samples', signal_domain='joint_angle_cop', axis=axis))
    return rows


def reviewed_trial_features(trials):
    reviewed = [trial for trial in trials if trial.get('reviewed')]
    successes = [trial.get('stepped_out') is False for trial in reviewed]
    complete = bool(reviewed) and len(reviewed) == len(trials) and all(isinstance(trial.get('stepped_out'), bool) for trial in reviewed)
    rows = [sway_row(64, 'reviewed_trials_without_stepping_out', sum(successes) if complete else None, 'trials', 'Count explicitly reviewed trials with stepped_out=false; all trial outcomes required', '' if complete else 'Complete reviewed step-out outcomes are unavailable.', signal_domain='trial_outcome')]
    single_leg = [trial['end_s'] - trial['start_s'] for trial in reviewed if trial.get('stance') == 'single_leg' and trial.get('complete') and trial['end_s'] > trial['start_s']]
    rows.append(sway_row(63, 'longest_reviewed_single_leg_standing_duration', max(single_leg) if single_leg else None, 's', 'Maximum end-start of complete reviewed single-leg trials; ordinary quiet stance is not a single-leg test', signal_domain='trial_outcome'))
    groups = {}
    for trial in reviewed:
        for feature, item in trial.get('features', {}).items():
            key = (trial.get('condition', ''), trial.get('stance', ''), feature, item['unit'])
            if not trial.get('trial_id') or not isinstance(trial.get('order'), (int, float)) or not np.isfinite(trial['order']) or not np.isfinite(item['value']):
                continue
            groups.setdefault(key, []).append((trial['order'], trial['trial_id'], item['value']))
    for (condition, stance, feature, unit), observations in groups.items():
        order, ids, values = zip(*observations)
        distinct = len(set(order)) == len(order) and len(set(ids)) == len(ids)
        if len(values) >= 2 and distinct:
            summaries = [(65, 'mean', np.mean(values)), (66, 'minimum', np.min(values)), (67, 'maximum', np.max(values)), (68, 'median', np.median(values))]
            summaries.extend((69, f'p{percentile}', np.percentile(values, percentile)) for percentile in (5, 25, 75, 95))
            for number, label, value in summaries:
                rows.append(sway_row(number, f'trial_{label}_{condition}_{stance}_{feature}', value, unit, 'Same-feature unweighted summary of explicitly reviewed distinct trial IDs in the same condition/stance', signal_domain='trial_outcome', n=len(values)))
        slope = float(np.polyfit(order, values, 1)[0]) if len(order) >= 3 and distinct else None
        rows.append(sway_row(70, f'trial_trend_{condition}_{stance}_{feature}', slope, unit + '/trial', 'OLS feature versus explicit trial order; >=3 distinct reviewed repetitions in the same condition/stance; cameras and missing-data windows are not repetitions', '' if slope is not None else 'At least three distinct reviewed ordered repetitions are required.', signal_domain='trial_outcome'))
    if not any(row['sway_feature_id'] == '70' for row in rows):
        rows.append(sway_row(70, 'trend_across_repeated_trials', reason='No three distinct reviewed ordered repetitions with comparable feature values.', signal_domain='trial_outcome'))
    return rows
