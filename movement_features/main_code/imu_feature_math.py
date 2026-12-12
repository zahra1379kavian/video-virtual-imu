"""Native-rate IMU measurements; definitions and adaptations are in imu_features.md."""

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import butter, correlate, periodogram, sosfiltfilt
from scipy.spatial.transform import Rotation

from feature_math import segments
from balance_math import sway_shape


GRAVITY = 9.80665
RISE_SIGNAL_METHOD = 'phase_endpoint_lumbar_vertical_v1'
RISE_PARAMETERS = dict(lowpass_hz=5, maximum_vertical_velocity_correction_m_s=0.5, minimum_height_gain_m=0.05, maximum_height_gain_m=1, boundary_sensitivity_s=0.1, endpoint_velocity='Assumed zero at complete detected rise endpoints; measured stationary anchors are not asserted')
SWAY_SIGNAL_METHOD = 'fixed_quiet_reference_sway_v1'
SWAY_ACCELERATION_NOTE = 'Fixed quiet-reference lumbar AP/ML acceleration; 3.5 Hz low-pass and window centering. Includes sway-related gravity components; no time-varying vendor orientation correction or pure translational-acceleration claim.'
SWAY_TILT_NOTE = 'Apparent accelerometer pitch/roll in the fixed quiet-reference frame; assumes gravity dominates during quiet standing. Translation can bias tilt; nominal mounting axes limit anatomical interpretation.'
FOOT_SENSORS = {'left': '7469', 'right': '7452'}
SPATIAL_PARAMETERS = dict(stationary_gyro_deg_s=20.0, stationary_acc_tolerance=1.5, stationary_min_s=0.06, min_stride_s=0.35, max_stride_s=4.0, min_stride_m=0.02, max_stride_m=3.0, max_velocity_correction_m_s=2.0, max_height_change_m=0.3)


def lowpass(values, fs, cutoff):
    return sosfiltfilt(butter(4, cutoff, fs=fs, output='sos'), values, axis=0)


def usable_segments(trial, sensor_ids, signals, selected=None, minimum_s=0.75):
    valid = trial['valid'].copy()
    if selected is not None:
        valid &= selected
    for sid in sensor_ids:
        if sid not in trial['sensors']:
            return []
        sensor = trial['sensors'][sid]
        valid &= sensor['valid']
        for name in signals:
            if name not in sensor['values']:
                return []
            values = sensor['values'][name]
            valid &= np.isfinite(values).all(axis=1)
            if name == 'Orientation':
                valid &= np.linalg.norm(values, axis=1) > 1e-8
    return [(a, b) for a, b in segments(valid, trial['t']) if b - a >= 32 and trial['t'][b - 1] - trial['t'][a] >= minimum_s]


def world_acceleration(acceleration, quaternion):
    rotation = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]])
    return rotation.apply(acceleration) - [0, 0, GRAVITY]


def heading_acceleration(acceleration, quaternion):
    """Use one horizontal AP direction per continuous window, preserving world vertical."""
    rotation = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]])
    forward = rotation.apply(np.tile([1., 0, 0], (len(quaternion), 1))).mean(axis=0)
    heading = np.arctan2(forward[1], forward[0])
    c, s = np.cos(heading), np.sin(heading)
    world = world_acceleration(acceleration, quaternion)
    return world @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def sway_signals(acceleration, fs):
    """Prepare a continuous corrected body-frame window without vendor orientation."""
    filtered = lowpass(np.asarray(acceleration, float), fs, 3.5)
    horizontal = filtered[:, :2]
    pitch = -np.arctan2(filtered[:, 0], np.hypot(filtered[:, 1], filtered[:, 2]))
    roll = -np.arctan2(filtered[:, 1], filtered[:, 2])
    angles = np.degrees(np.column_stack([pitch, roll]))
    return dict(acceleration=horizontal - horizontal.mean(axis=0), apparent_tilt=angles, uncentered_acceleration=horizontal)


def integrate_stride(times, acceleration):
    velocity = cumulative_trapezoid(acceleration, times, axis=0, initial=0)
    correction = velocity[-1].copy()
    fraction = (times - times[0]) / (times[-1] - times[0])
    velocity -= fraction[:, None] * correction
    position = cumulative_trapezoid(velocity, times, axis=0, initial=0)
    return position, velocity, correction


def stationary_runs(angular_speed, acceleration, times, fs, settings):
    stationary = (angular_speed <= settings['stationary_gyro_deg_s']) & (np.abs(np.linalg.norm(acceleration, axis=1) - GRAVITY) <= settings['stationary_acc_tolerance'])
    return [(a, b) for a, b in segments(stationary, times) if b - a >= max(2, round(settings['stationary_min_s'] * fs))]


def foot_stationary_mask(trial, sid, settings):
    stationary = np.zeros(len(trial['t']), bool)
    if sid not in trial.get('sensors', {}):
        return stationary
    for a, b in usable_segments(trial, [sid], ['Accelerometer', 'Gyroscope', 'Orientation']):
        values = trial['sensors'][sid]['values']
        gyro = lowpass(values['Gyroscope'][a:b], trial['fs'], 10)
        acceleration = lowpass(values['Accelerometer'][a:b], trial['fs'], 20)
        angular_speed = np.degrees(np.linalg.norm(gyro, axis=1))
        for first, last in stationary_runs(angular_speed, acceleration, trial['t'][a:b], trial['fs'], settings):
            stationary[a + first:a + last] = True
    return stationary


def foot_strides(trial, phase, parameters=None):
    settings = SPATIAL_PARAMETERS | (parameters or {})
    strides, rejected = [], []
    for side, sid in FOOT_SENSORS.items():
        for block, (a, b) in enumerate(usable_segments(trial, [sid], ['Accelerometer', 'Gyroscope', 'Orientation'])):
            values = trial['sensors'][sid]['values']
            times = trial['t'][a:b]
            gyro = lowpass(values['Gyroscope'][a:b], trial['fs'], 10)
            acceleration = lowpass(values['Accelerometer'][a:b], trial['fs'], 20)
            angular_speed = np.degrees(np.linalg.norm(gyro, axis=1))
            runs = stationary_runs(angular_speed, acceleration, times, trial['fs'], settings)
            anchors = [lo + int(np.argmin(angular_speed[lo:hi])) for lo, hi in runs]
            linear = world_acceleration(acceleration, values['Orientation'][a:b])
            for first, last in zip(anchors[:-1], anchors[1:]):
                start, end = a + first, a + last
                duration = float(times[last] - times[first])
                base = dict(side=side, sensor=sid, block=block, start_index=start, end_index=end, start_s=float(times[first]), end_s=float(times[last]), duration_s=duration)
                if not settings['min_stride_s'] <= duration <= settings['max_stride_s']:
                    rejected.append(base | dict(reason='stationary_anchor_interval_outside_stride_limits'))
                    continue
                position, velocity, correction = integrate_stride(times[first:last + 1], linear[first:last + 1])
                length = float(np.linalg.norm(position[-1, :2]))
                residual = float(np.linalg.norm(correction))
                height = float(position[-1, 2])
                reason = ''
                if not settings['min_stride_m'] <= length <= settings['max_stride_m']:
                    reason = 'horizontal_displacement_outside_configured_limits'
                elif residual > settings['max_velocity_correction_m_s']:
                    reason = 'excessive_velocity_drift_correction'
                elif abs(height) > settings['max_height_change_m']:
                    reason = 'excessive_height_change_for_level_walk'
                if reason:
                    rejected.append(base | dict(reason=reason, length_m=length, velocity_correction_m_s=residual, height_change_m=height))
                    continue
                labels = phase['lanes']['task'][start:end + 1]
                straight = bool(np.all(np.isin(labels, ['straight_walking', 'outward_walk', 'return_walk'])))
                strides.append(base | dict(length_m=length, speed_m_s=length / duration, velocity_correction_m_s=residual, height_change_m=height, straight=straight))
    return strides, rejected


def temporal_features(trial, phase):
    observations = []
    t = trial['t']
    straight = phase['lanes']['task'] == 'straight_walking'
    bouts = np.full(len(t), -1, dtype=int)
    for label, (a, b) in enumerate(segments(straight, t)):
        bouts[a:b] = label
    contacts = sorted([item for item in phase['events'] if item['event'] == 'IC' and item['index'] < len(t)], key=lambda item: item['index'])
    for previous, contact in zip(contacts[:-1], contacts[1:]):
        a, b = previous['index'], contact['index']
        if previous['side'] != contact['side'] and bouts[a] >= 0 and bouts[a] == bouts[b] and 0.2 <= t[b] - t[a] <= 2:
            observations.append(dict(feature='step_time', side=contact['side'], value=float(t[b] - t[a]), unit='s', start_s=float(t[a]), end_s=float(t[b])))
    dt = np.r_[np.diff(t), 1 / trial['fs']]
    for cycle in phase['cycles']:
        if not cycle['eligible']:
            continue
        a, b, c = [cycle[key] for key in ['ic', 'tc', 'next_ic']]
        if not a < b < c or np.any(np.diff(t[a:c + 1]) > 1.5 / trial['fs']):
            continue
        base = dict(side=cycle['side'], start_s=float(t[a]), end_s=float(t[c]))
        duration, stance, swing = float(t[c] - t[a]), float(t[b] - t[a]), float(t[c] - t[b])
        for feature, value, unit in [('stride_time', duration, 's'), ('stance_time', stance, 's'), ('swing_time', swing, 's'), ('stance_percent', 100 * stance / duration, '%'), ('swing_percent', 100 * swing / duration, '%')]:
            observations.append(base | dict(feature=feature, value=value, unit=unit))
        method = phase.get('gait_method', 'shank')
        left = phase['lanes'].get(f'left_{method}')
        right = phase['lanes'].get(f'right_{method}')
        if left is not None and right is not None and np.isin(left[a:c], ['stance', 'swing']).all() and np.isin(right[a:c], ['stance', 'swing']).all():
            overlap = (left[a:c] == 'stance') & (right[a:c] == 'stance')
            support = float(dt[a:c][overlap].sum())
            observations.append(base | dict(feature='double_support_time', value=support, unit='s'))
            observations.append(base | dict(feature='double_support_percent', value=100 * support / duration, unit='%'))
    return observations


def sway_features(times, acceleration, fs, prefiltered=False):
    values = np.asarray(acceleration[:, :2]) if prefiltered else lowpass(acceleration[:, :2], fs, 3.5)
    values = values - values.mean(axis=0)
    result = []
    for axis, signal in zip(['AP', 'ML'], values.T):
        result.extend([(f'sway_acceleration_rms_{axis}', float(np.sqrt(np.mean(signal ** 2))), 'm/s^2'), (f'sway_acceleration_range_{axis}', float(np.ptp(signal)), 'm/s^2')])
    radius = np.linalg.norm(values, axis=1)
    jerk = np.gradient(values, times, axis=0)
    path = float(np.linalg.norm(np.diff(values, axis=0), axis=1).sum())
    result.extend([('sway_acceleration_rms_horizontal', float(np.sqrt(np.mean(radius ** 2))), 'm/s^2'), ('sway_acceleration_mean_radius', float(radius.mean()), 'm/s^2'), ('sway_acceleration_path_length', path, 'm/s^2'), ('sway_jerk_cost', float(0.5 * trapezoid(np.sum(jerk ** 2, axis=1), times)), 'm^2/s^5')])
    result.extend([('sway_acceleration_' + feature, value, unit) for feature, value, unit in sway_shape(times, values, ['AP', 'ML'], 'm^2/s^4')])
    if radius.mean() > 1e-12:
        result.append(('sway_acceleration_loop_frequency', path / (2 * np.pi * radius.mean() * (times[-1] - times[0])), 'Hz'))
    if times[-1] - times[0] < 10:
        return result
    frequencies, density = periodogram(values, fs=fs, axis=0, window='hann', detrend='constant')
    selected = (frequencies >= 0.1) & (frequencies <= 3.5)
    frequency, density = frequencies[selected], density[selected]
    for axis, power in [('AP', density[:, 0]), ('ML', density[:, 1]), ('horizontal', density.sum(axis=1))]:
        total = float(power.sum())
        result.append((f'sway_power_{axis}', total * (frequencies[1] - frequencies[0]), 'm^2/s^4'))
        if total <= 1e-18:
            continue
        cumulative = np.cumsum(power) / total
        result.extend([(f'sway_median_frequency_{axis}', float(frequency[np.searchsorted(cumulative, 0.5)]), 'Hz'), (f'sway_95_percent_frequency_{axis}', float(frequency[min(len(frequency) - 1, np.searchsorted(cumulative, 0.95))]), 'Hz'), (f'sway_centroidal_frequency_{axis}', float(np.sqrt(np.sum(frequency ** 2 * power) / total)), 'Hz')])
    return result


def freezing_index(times, acceleration, fs, window_s=6, step_s=0.5):
    if fs <= 16:
        return []
    length, step = round(window_s * fs), max(1, round(step_s * fs))
    result = []
    for start in range(0, len(times) - length + 1, step):
        stop = start + length
        values = acceleration[start:stop]
        frequencies, density = periodogram(values, fs=fs, window='hann', detrend='constant')
        powers = []
        for low, high in [(0.5, 3), (3, 8)]:
            band = np.r_[low, frequencies[(frequencies > low) & (frequencies < high)], high]
            powers.append(float(trapezoid(np.interp(band, frequencies, density), band)))
        value = powers[1] / powers[0] if powers[0] > 1e-10 else None
        result.append(dict(start_s=float(times[start]), end_s=float(times[stop - 1] + 1 / fs), value=value, locomotor_power=powers[0], freezing_band_power=powers[1], n=length))
    return result


def rise_velocity(trial, transition, transitions=()):
    a, b = transition['start'], transition['end']
    if not transition['complete'] or 'boundary_truncated' in transition['flags']:
        return None, 'The rise is incomplete or truncated.'
    blocks = usable_segments(trial, ['6360'], ['Accelerometer', 'Orientation', 'Gyroscope'])
    block = next(((lo, hi) for lo, hi in blocks if lo <= a < b < hi), None)
    if block is None:
        return None, 'No continuous usable lumbar acceleration/orientation interval surrounds this rise.'
    lo, hi = block
    lo = max([lo] + [item['end'] for item in transitions if item['end'] <= a])
    hi = min([hi] + [item['start'] for item in transitions if item['start'] >= b])
    if hi - lo < 32:
        return None, 'Neighboring transfers leave no continuous stationary-anchor interval.'
    sensor = trial['sensors']['6360']['values']
    times = trial['t'][lo:hi]
    linear = lowpass(world_acceleration(sensor['Accelerometer'][lo:hi], sensor['Orientation'][lo:hi]), trial['fs'], 5)
    speed = np.degrees(np.linalg.norm(sensor['Gyroscope'][lo:hi], axis=1))
    stationary = (speed < 5) & (np.linalg.norm(linear, axis=1) < 0.35)
    indices = np.arange(lo, hi)
    before_mask = stationary & (indices < a) & (times >= trial['t'][a] - 2)
    after_mask = stationary & (indices >= b) & (times <= trial['t'][b] + 2)
    before = [(lo + start, lo + end) for start, end in segments(before_mask, times) if end - start >= round(0.15 * trial['fs'])]
    after = [(lo + start, lo + end) for start, end in segments(after_mask, times) if end - start >= round(0.15 * trial['fs'])]
    if not before or not after:
        return None, 'Stationary seated and standing anchors (>=0.15 s, gyro<5 deg/s, linear acceleration<0.35 m/s^2) were not found within 2 s of the rise.'
    first = max(before[-1][0], before[-1][1] - round(0.15 * trial['fs']))
    last = min(after[0][1] - 1, after[0][0] + round(0.15 * trial['fs']))
    t = trial['t'][first:last + 1]
    position, velocity, correction = integrate_stride(t, linear[first - lo:last - lo + 1])
    displacement = float(position[-1, 2])
    if np.linalg.norm(correction) > 0.5 or not 0.05 <= displacement <= 1:
        return None, 'Stationary-anchor integration failed the drift (<=0.5 m/s) or upward lumbar displacement (0.05-1 m) check.'
    corrected = linear[first - lo:last - lo + 1, 2] - correction[2] / (t[-1] - t[0])
    return dict(times=t, velocity=velocity[:, 2], acceleration=corrected, start_s=float(t[0]), end_s=float(t[-1]), displacement_m=displacement, velocity_correction_m_s=float(correction[2])), ''


def phase_rise_velocity(trial, transition, transitions=()):
    """Constrain complete rise endpoints, without asserting measured stillness."""
    a, b = transition['start'], transition['end']
    if not transition['complete'] or 'boundary_truncated' in transition['flags']:
        return None, 'The rise is incomplete or truncated; zero endpoint velocity cannot be assumed.'
    blocks = usable_segments(trial, ['6360'], ['Accelerometer', 'Orientation'])
    block = next(((lo, hi) for lo, hi in blocks if lo <= a < b <= hi), None)
    if block is None or b - a < 32:
        return None, 'No continuous usable lumbar acceleration/orientation interval covers the complete rise.'
    lo, hi = block
    sensor = trial['sensors']['6360']['values']
    linear = lowpass(world_acceleration(sensor['Accelerometer'][lo:hi], sensor['Orientation'][lo:hi]), trial['fs'], RISE_PARAMETERS['lowpass_hz'])[:, 2:3]
    times = trial['t'][a:b]
    acceleration = linear[a - lo:b - lo]
    position, velocity, correction = integrate_stride(times, acceleration)
    height, drift = float(position[-1, 0]), float(correction[0])
    if abs(drift) > RISE_PARAMETERS['maximum_vertical_velocity_correction_m_s'] or not RISE_PARAMETERS['minimum_height_gain_m'] <= height <= RISE_PARAMETERS['maximum_height_gain_m']:
        return None, 'Phase-endpoint integration failed the vertical drift (<=0.5 m/s) or upward displacement (0.05-1 m) check.'
    minimum = max([lo] + [item['end'] for item in transitions if item['end'] <= a])
    maximum = min([hi] + [item['start'] for item in transitions if item['start'] >= b])
    margin = round(RISE_PARAMETERS['boundary_sensitivity_s'] * trial['fs'])
    peaks = []
    for first in sorted({max(minimum, a + shift) for shift in [-margin, 0, margin]}):
        for last in sorted({min(maximum, b + shift) for shift in [-margin, 0, margin]}):
            if last - first >= 32:
                _, scenario, _ = integrate_stride(trial['t'][first:last], linear[first - lo:last - lo])
                peaks.append(float(scenario[:, 0].max()))
    corrected = acceleration[:, 0] - drift / (times[-1] - times[0])
    result = dict(times=times, velocity=velocity[:, 0], position=position[:, 0], acceleration=corrected, raw_vertical_acceleration=acceleration[:, 0], start_s=float(times[0]), end_s=float(times[-1]), displacement_m=height, velocity_correction_m_s=drift, sensitivity_lower=min(peaks), sensitivity_upper=max(peaks))
    return result, ''


def autocorrelation_regularities(values, fs, step_time, stride_time):
    centered = values - np.mean(values)
    ac = correlate(centered, centered, mode='full', method='fft')[len(values) - 1:]
    ac /= np.arange(len(values), 0, -1)
    if ac[0] <= 1e-12:
        return None
    ac /= ac[0]
    lags = [round(step_time * fs), round(stride_time * fs)]
    if min(lags) < 1 or max(lags) >= len(values) // 2:
        return None
    return float(ac[lags[0]]), float(ac[lags[1]])


def harmonic_ratio(times, values, start, end, axis):
    selected = (times >= start) & (times <= end)
    if selected.sum() < 42 or not np.isfinite(values[selected]).all():
        return None
    phase = (times[selected] - start) / (end - start)
    grid = np.arange(200) / 200
    if phase[0] > grid[0] or phase[-1] < grid[-1]:
        return None
    signal = np.interp(grid, phase, values[selected])
    amplitudes = np.abs(np.fft.rfft(signal - signal.mean()))[1:21]
    odd, even = amplitudes[::2].sum(), amplitudes[1::2].sum()
    numerator, denominator = (odd, even) if axis == 'ML' else (even, odd)
    return float(numerator / denominator) if denominator > 1e-10 else None


def distance_summary(trial, strides, phase, start, end, parameters=None):
    """Average the two feet; never add their totals or fill rejected/missing strides."""
    t = trial['t']
    window = (t >= start) & (t < end)
    dt = np.minimum(np.r_[np.diff(t), 1 / trial['fs']], 1 / trial['fs'])
    labels = phase['lanes']['task']
    valid = trial['valid'].copy()
    for sid in FOOT_SENSORS.values():
        sensor = trial.get('sensors', {}).get(sid)
        if sensor is not None:
            valid &= sensor['valid']
            for name in ['Accelerometer', 'Gyroscope', 'Orientation']:
                if name in sensor['values']:
                    valid &= np.isfinite(sensor['values'][name]).all(axis=1)
            if 'Orientation' in sensor['values']:
                valid &= np.linalg.norm(sensor['values']['Orientation'], axis=1) > 1e-8
    moving = window & np.isin(labels, ['straight_walking', 'gait_start', 'gait_stop', '180_turn', 'other_turn', 'outward_walk', 'return_walk'])
    settings = SPATIAL_PARAMETERS | (parameters or {})
    totals, coverages, task_coverages, counts = {}, {}, {}, {}
    for side, sid in FOOT_SENSORS.items():
        accepted = [item for item in strides if item['side'] == side and item['start_s'] >= start and item['end_s'] <= end]
        covered = np.zeros(len(t), bool)
        for item in accepted:
            covered[item['start_index']:item['end_index']] = True
        task_duration = float(dt[moving].sum())
        task_coverages[side] = float(dt[moving & covered].sum() / task_duration) if task_duration else 0.0
        active = moving & ~foot_stationary_mask(trial, sid, settings)
        active_duration = float(dt[active].sum())
        coverages[side] = float(dt[active & covered].sum() / active_duration) if active_duration else 0.0
        totals[side] = sum(item['length_m'] for item in accepted)
        counts[side] = len(accepted)
    observed = float(dt[window & valid].sum())
    full = t[0] <= start + 2 / trial['fs'] and t[-1] + 1 / trial['fs'] >= end - 2 / trial['fs']
    continuous = bool(np.any(window) and np.all(valid[window]) and np.all(np.diff(t[window]) <= 1.5 / trial['fs']) and np.all(labels[window] != 'unclassified'))
    complete = full and continuous and observed >= end - start - 2 / trial['fs'] and all(counts.values()) and min(coverages.values()) >= 0.95
    distance = float(np.mean(list(totals.values()))) if all(counts.values()) else None
    disagreement = 100 * abs(totals['left'] - totals['right']) / distance if distance is not None and distance > 0 else None
    return dict(distance_m=distance, left_distance_m=totals['left'], right_distance_m=totals['right'], bilateral_difference_percent=disagreement, left_motion_coverage=coverages['left'], right_motion_coverage=coverages['right'], left_task_motion_coverage=task_coverages['left'], right_task_motion_coverage=task_coverages['right'], coverage_method='nonstationary_foot_samples_v2', signal_coverage=min(1.0, observed / (end - start)), full_window=bool(complete), n=sum(counts.values()))
