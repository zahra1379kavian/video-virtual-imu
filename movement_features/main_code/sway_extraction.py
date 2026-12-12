"""Connect the 70-feature sway inventory to video and native IMU exports."""

from pathlib import Path
import hashlib

import numpy as np
from scipy.signal import butter, sosfiltfilt

from feature_math import segments
from sway_catalog import SWAY_CATALOG, sway_row
from sway_math import SWAY_SETTINGS, aggregate_sway, trajectory_features
from sway_models import COM_SOURCE, angular_features, angular_zone, cop_features, joint_sway_features, pendulum_center_of_mass, reviewed_trial_features, segment_center_of_mass


CONDITIONAL_REASONS = {3: 'Physical acceleration requires a usable IMU or a calibrated metre-based position trajectory.', 5: 'Angular velocity needs a continuous unwrapped angle trajectory or calibrated gyroscope.', 22: 'Calibrated ankle AP/ML joint angles are unavailable.', 23: 'Calibrated hip AP/ML joint angles are unavailable.', 41: 'No compatible trained spectrogram encoder is supplied; no random or generic image features are substituted.', 56: 'Published RCI convention and compatible calibrated ankle/hip model have not been established.', 57: 'Synchronous measured CoP and CoM in one ground frame are unavailable. CoM itself does not require a pressure plate.', 58: 'Synchronous measured CoP and calibrated joint angles are unavailable.', 62: 'No explicit angular-zone bounds and reference are supplied.', 63: 'No continuous usable standing interval; a verified maximal single-leg test is a separate conditional outcome.', 64: 'No complete reviewed trial step-out outcomes are supplied.', 65: 'At least two compatible windows or trials are required.', 66: 'At least two compatible windows or trials are required.', 67: 'At least two compatible windows or trials are required.', 68: 'At least two compatible windows or trials are required.', 69: 'At least two compatible windows or trials are required.', 70: 'At least three distinct reviewed ordered repetitions with compatible feature values are required.'}


def regular_sway(times, values, prefiltered=False):
    """Interpolate only inside a previously established continuous valid segment."""
    if len(times) < 32 or times[-1] - times[0] < 2:
        return None
    source_fs = 1 / np.median(np.diff(times))
    if source_fs <= 7:
        return None
    regular = np.linspace(times[0], times[-1], round((times[-1] - times[0]) * source_fs) + 1)
    source_fs = (len(regular) - 1) / (regular[-1] - regular[0])
    if source_fs <= 7:
        return None
    sampled = np.column_stack([np.interp(regular, times, signal) for signal in values.T])
    filtered = sampled if prefiltered else sosfiltfilt(butter(4, 3.5, fs=source_fs, output='sos'), sampled, axis=0)
    grid = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * 10)) + 1) / 10
    return grid, np.column_stack([np.interp(grid, regular, signal) for signal in filtered.T])


def inventory_placeholders(rows, existing_ids=()):
    present = {int(number) for row in rows for number in row['sway_feature_id'].split(';')} | set(existing_ids)
    for number in sorted(set(SWAY_CATALOG) - present):
        reason = CONDITIONAL_REASONS.get(number, 'Required continuous signal domain or sufficient usable duration is unavailable; see sway_methods.rst.')
        rows.append(sway_row(number, f'feature_{number}_unavailable', reason=reason, signal_domain='required_input_unavailable', signal_source='inventory'))


def finish_windows(rows, config, existing_ids=()):
    rows.extend(aggregate_sway(rows))
    rows.extend(reviewed_trial_features(config.get('sway_trials', [])))
    for row in rows:
        row.setdefault('signal_source', 'reviewed_trials' if row['signal_domain'] == 'trial_outcome' else 'window_summary')
    inventory_placeholders(rows, existing_ids)


def save_sway_details(output, stem, times, values, axes, spectrum, **extra):
    filename = Path('details') / f'{stem}.npz'
    target = output / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    details = dict(trajectory_times_s=times, trajectory_values=values, axes=np.asarray(axes), analysis_fs_hz=10, lowpass_hz=3.5)
    details.update(extra)
    if spectrum is not None:
        details.update(spectrum)
    np.savez_compressed(target, **details)
    return str(filename)


def external_sway_features(config, time_base, intervals):
    external = config.get('sway_external_signals', {})
    if not external:
        return []
    if external.get('reviewed') is not True or external.get('time_base') != time_base:
        raise ValueError('External sway signals require reviewed=true and the exact extractor time_base')
    source = Path(external['path'])
    data = np.atleast_1d(np.genfromtxt(source, delimiter=',', names=True))
    times = data['time_s']
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError('External sway time_s must be finite and strictly increasing')
    selected = np.zeros(len(times), bool)
    for start, end in intervals:
        selected |= (times >= start) & (times <= end)
    columns = set(data.dtype.names)
    signals = {}
    for key, names in [('ankle', ['ankle_AP_deg', 'ankle_ML_deg']), ('hip', ['hip_AP_deg', 'hip_ML_deg']), ('com', ['com_AP_m', 'com_ML_m']), ('cop', ['cop_AP_m', 'cop_ML_m'])]:
        if set(names) <= columns:
            signals[key] = np.column_stack([data[name] for name in names])
    rows = []
    if 'ankle' in signals or 'hip' in signals:
        if not external.get('anatomical_joint_axes') or not external.get('model_source'):
            raise ValueError('External joint sway needs anatomical_joint_axes=true and model_source')
        for key, number in [('ankle', 22), ('hip', 23)]:
            if key not in signals:
                continue
            valid = selected & np.isfinite(signals[key]).all(axis=1)
            for window, (a, b) in enumerate(segments(valid, times)):
                if b - a < 2:
                    continue
                arguments = (signals[key][a:b], None) if key == 'ankle' else (None, signals[key][a:b])
                row = next(item for item in joint_sway_features(*arguments) if item['sway_feature_id'] == str(number))
                row.update(window=window, start_s=float(times[a]), end_s=float(times[b - 1]), n=b - a)
                rows.append(row)
    if 'cop' in signals:
        if external.get('measured_cop') is not True or not external.get('coordinate_frame'):
            raise ValueError('CoM-CoP features need measured_cop=true and one declared shared metre-based coordinate_frame')
        if 'com' in signals:
            valid = selected & np.isfinite(signals['com']).all(axis=1) & np.isfinite(signals['cop']).all(axis=1)
            for window, (a, b) in enumerate(segments(valid, times)):
                if b - a < 2:
                    continue
                for row in cop_features(signals['com'][a:b], signals['cop'][a:b]):
                    row.update(window=window, start_s=float(times[a]), end_s=float(times[b - 1]), n=b - a)
                    rows.append(row)
        for joint in ('ankle', 'hip'):
            if joint not in signals:
                continue
            valid = selected & np.isfinite(signals[joint]).all(axis=1) & np.isfinite(signals['cop']).all(axis=1)
            for window, (a, b) in enumerate(segments(valid, times)):
                if b - a < 2:
                    continue
                zero_com = np.zeros_like(signals['cop'][a:b])
                for row in cop_features(zero_com, signals['cop'][a:b], signals[joint][a:b]):
                    if row['sway_feature_id'] == '58':
                        row.update(measure=joint + '_' + row['measure'], window=window, start_s=float(times[a]), end_s=float(times[b - 1]), n=b - a)
                        rows.append(row)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    for row in rows:
        row.update(signal_source='reviewed_external', source=str(source))
        row['notes'] += f' Source={source}; sha256={digest}; time_base={time_base}; metadata={external}.'
    return rows


def analyze_video_sway(results, clip, config):
    times = clip['times']
    selected = np.ones(len(times), bool)
    if config.get('scored_interval_s'):
        lower, upper = config['scored_interval_s']
        selected &= (times >= lower) & (times <= upper)
    source_ids = clip['ids']
    points, names = clip['points'], clip['names']
    hips = ['left_hip', 'right_hip']
    pelvis = np.mean(points[:, [names.index(name) for name in hips]], axis=1) if all(name in names for name in hips) else np.full((len(times), 2), np.nan)
    com_config = config.get('sway_com', {})
    if com_config.get('segments') is not None and not com_config.get('model_source'):
        raise ValueError('Custom sway CoM segments need model_source')
    com, landmarks = segment_center_of_mass(points, names, com_config.get('segments'))
    trajectories = [('pelvis_image', pelvis, hips, 'Hip-midpoint anatomical CoM proxy; perspective-dependent image coordinates.'), ('segment_com_image', com, landmarks, 'Mass-weighted landmark CoM approximation. ' + COM_SOURCE + '; nose=head/neck proxy, wrist=hand proxy, mid-foot and trunk midpoint approximations; no mass renormalization across missing landmarks.')]
    rows = []
    for source, trajectory, required, note in trajectories:
        valid = selected & np.isfinite(trajectory).all(axis=1)
        blocks = segments(valid, times, source_ids)
        for window, (a, b) in enumerate(blocks):
            regular = regular_sway(times[a:b], trajectory[a:b])
            if regular is None:
                continue
            grid, values = regular
            measurements, spectrum = trajectory_features(grid, values, ['image_u', 'image_v'], 'displacement')
            filename = save_sway_details(results.output, f'{clip["channel"]}_{clip["task"]}_{source}_{window}', grid, values, ['image_u', 'image_v'], spectrum)
            for item in measurements:
                # The established extractor already exports these exact ellipse/SampEn definitions.
                if source == 'pelvis_image' and item['sway_feature_id'] in ('17', '43'):
                    continue
                item.update(signal_source=source, window=window, details_file=filename, landmarks=required)
                for key, value in dict(start_s=float(grid[0]), end_s=float(grid[-1]), n=len(grid)).items():
                    item.setdefault(key, value)
                item['notes'] = (item['notes'] + ' ' + note + ' Image u/v are not ground AP/ML. ' + ('Supplied scoring interval.' if config.get('scored_interval_s') else 'Available clip; scoring boundaries unverified.')).strip()
                rows.append(item)
        if not any(item.get('signal_source') == source for item in rows):
            rows.append(sway_row(1, source + '_mean_radius_unavailable', reason=note + ' No >=2 s continuous valid model trajectory at >7 Hz; missing segments are not dropped.', signal_domain='displacement', signal_source=source, landmarks=required))
    shoulders = ['left_shoulder', 'right_shoulder']
    if all(name in names for name in hips + shoulders):
        torso = np.mean(points[:, [names.index(name) for name in shoulders]], axis=1) - pelvis
        up = np.asarray(config.get('image_vertical', [0, -1]), float)
        if up.shape != (2,) or not np.isfinite(up).all() or np.linalg.norm(up) <= 0:
            raise ValueError('image_vertical must be a finite nonzero image-up vector')
        up /= np.linalg.norm(up)
        right = np.array([-up[1], up[0]])
        valid = selected & np.isfinite(torso).all(axis=1) & (np.linalg.norm(torso, axis=1) > 1e-12)
        for window, (a, b) in enumerate(segments(valid, times, source_ids)):
            angle = np.degrees(np.unwrap(np.arctan2(torso[a:b] @ right, torso[a:b] @ up)))[:, None]
            regular = regular_sway(times[a:b], angle)
            if regular is None:
                continue
            grid, angles = regular
            measurements = angular_features(grid, angles, ['image_torso'])
            if config.get('sway_angular_zone_deg') is not None:
                measurements.append(angular_zone(grid, angles, config['sway_angular_zone_deg']))
            for item in measurements:
                item.update(signal_source='projected_torso_angle', window=window, start_s=float(grid[0]), end_s=float(grid[-1]), n=len(grid), landmarks=hips + shoulders)
                item['notes'] += ' One signed image-plane torso angle relative to image-up; camera geometry unresolved.'
                rows.append(item)
    bounds = [(float(times[0]), float(times[-1]))] if not config.get('scored_interval_s') else [config['scored_interval_s']]
    rows.extend(external_sway_features(config, 'source_video_presentation_seconds', bounds))
    clip_rows = [row for row in results.rows if row.get('task') == clip['task'] and row.get('channel') == clip['channel']]
    existing_ids = {int(number) for row in clip_rows for number in row.get('sway_feature_id', '').split(';') if number}
    finish_windows(rows, config, existing_ids)
    for item in rows:
        row = item.copy()
        landmarks = row.pop('landmarks', [])
        value, unit, measure = (row.pop(key) for key in ('value', 'unit', 'measure'))
        row.pop('aggregate', None)
        prefix = row['signal_source']
        status = 'reviewed_event_estimate' if prefix == 'reviewed_trials' else 'supplied_sway_signals' if prefix == 'reviewed_external' else 'proxy_2d'
        row['status'] = status if value is not None else 'unavailable'
        results.add(4, 'Additional sway descriptors', f'{prefix} {measure}', value, unit, clip, landmarks, **row)


def analyze_imu_sway(results, config, output):
    # Imports here avoid a cycle through the legacy IMU feature module.
    from imu_feature_math import SWAY_ACCELERATION_NOTE, SWAY_SIGNAL_METHOD, SWAY_TILT_NOTE, sway_signals, usable_segments
    trial, phase = results.trial, results.phase
    selected = np.char.startswith(phase['lanes']['task'], 'standing_')
    rows = []
    for window, (a, b) in enumerate(usable_segments(trial, ['6360'], ['Accelerometer'], selected, 2)):
        sensor = trial['sensors']['6360']['values']
        prepared = sway_signals(sensor['Accelerometer'][a:b], trial['fs'])
        sources = [('lumbar_acceleration', 'acceleration', ['AP', 'ML'], prepared['acceleration']), ('lumbar_apparent_tilt', 'angle', ['pitch', 'roll'], prepared['apparent_tilt'])]
        for source, domain, axes, values in sources:
            regular = regular_sway(trial['t'][a:b], values, prefiltered=True)
            if regular is None:
                continue
            grid, values = regular
            measurements, spectrum = trajectory_features(grid, values, axes, domain)
            details = dict(signal_method=SWAY_SIGNAL_METHOD)
            if domain == 'acceleration':
                _, uncentered = regular_sway(trial['t'][a:b], prepared['uncentered_acceleration'], prefiltered=True)
                details['uncentered_trajectory_values'] = uncentered
            filename = save_sway_details(output, f'{source}_{window}', grid, values, axes, spectrum, **details)
            for item in measurements:
                # Keep established native-rate identifiers for already exported definitions.
                duplicate = domain == 'acceleration' and item['sway_feature_id'] in ('3', '8', '1', '14', '17', '27', '29', '31', '32', '33', '37', '43')
                if duplicate:
                    continue
                item.update(signal_source=source, window=window, details_file=filename)
                for key, value in dict(start_s=float(grid[0]), end_s=float(grid[-1]), n=len(grid)).items():
                    item.setdefault(key, value)
                item['method'] = SWAY_SIGNAL_METHOD + '; ' + item['method']
                item['notes'] += ' ' + (SWAY_ACCELERATION_NOTE if domain == 'acceleration' else SWAY_TILT_NOTE)
                rows.append(item)
            if domain == 'acceleration':
                for axis, signal in zip(axes, uncentered.T):
                    results.add(f'sway_diagnostic_uncentered_mean_absolute_acceleration_{axis}', float(np.abs(signal).mean()), 'm/s^2', measure='uncentered mean absolute acceleration ' + axis, signal_source='lumbar_uncentered_acceleration', signal_domain='acceleration', sensors='6360', status='diagnostic_imu_offset', window=window, start_s=float(grid[0]), end_s=float(grid[-1]), n=len(grid), details_file=filename, method='Mean absolute filtered fixed-reference acceleration before centering', notes='Offset-sensitive diagnostic; excluded from the 70-feature sway inventory. Saved in uncentered_trajectory_values.')
            if domain == 'angle':
                if config.get('sway_angular_zone_deg') is not None:
                    item = angular_zone(grid, values, config['sway_angular_zone_deg'])
                    item.update(signal_source=source, window=window, start_s=float(grid[0]), end_s=float(grid[-1]), n=len(grid))
                    item['notes'] += ' ' + SWAY_TILT_NOTE
                    rows.append(item)
                position, note = pendulum_center_of_mass(values, config)
                reference = trial['sensors']['6360'].get('attrs', {})
                reference_ok = reference.get('quiet_ok', False) and reference.get('frame_ok', False)
                if position is not None and reference_ok:
                    model_rows, model_spectrum = trajectory_features(grid, position, ['AP_model', 'ML_model'], 'position_m')
                    model_file = save_sway_details(output, f'pendulum_com_{window}', grid, position, ['AP_model', 'ML_model'], model_spectrum)
                    for item in model_rows:
                        item.update(signal_source='pendulum_com', window=window, start_s=float(grid[0]), end_s=float(grid[-1]), n=len(grid), details_file=model_file)
                        item['notes'] += ' ' + note + ' ' + SWAY_TILT_NOTE
                        rows.append(item)
                else:
                    reason = note if position is None else 'Lumbar quiet_ok/frame_ok references are unusable for the declared pendulum estimate.'
                    rows.append(sway_row(2, 'pendulum_com_rms_unavailable', reason=reason, signal_domain='position_m', signal_source='pendulum_com', window=window))
    for window, (a, b) in enumerate(usable_segments(trial, ['6360'], ['Angles'], selected, 2)):
        angles = np.degrees(np.unwrap(np.radians(trial['sensors']['6360']['values']['Angles'][a:b, :2]), axis=0))
        regular = regular_sway(trial['t'][a:b], angles)
        if regular is None:
            continue
        grid, values = regular
        filename = save_sway_details(output, f'lumbar_vendor_orientation_{window}', grid, values, ['pitch', 'roll'], None, signal_method='vendor_orientation_diagnostic')
        for axis, signal in zip(['pitch', 'roll'], values.T):
            value = float(np.sqrt(np.mean((signal - signal.mean()) ** 2)))
            results.add(f'sway_diagnostic_vendor_orientation_rms_{axis}', value, 'degree', measure='vendor orientation RMS ' + axis, signal_source='lumbar_vendor_orientation', signal_domain='angle', sensors='6360', status='diagnostic_imu_orientation', window=window, start_s=float(grid[0]), end_s=float(grid[-1]), n=len(grid), details_file=filename, method='Window-centered RMS of saved vendor-derived angle; 3.5 Hz low-pass', notes='Comparison diagnostic; excluded from the 70-feature sway inventory and apparent-tilt descriptors.')
    intervals = [(float(trial['t'][a]), float(trial['t'][b - 1])) for a, b in segments(trial['valid'] & selected, trial['t'])]
    rows.extend(external_sway_features(config, 'imu_clean_task_seconds', intervals))
    existing_ids = {int(number) for row in results.rows for number in row.get('sway_feature_id', '').split(';') if number}
    finish_windows(rows, config, existing_ids)
    # Existing native-rate rows satisfy these IDs without adding duplicate measurements.
    legacy = {1, 3, 8, 14, 17, 27, 29, 31, 32, 33, 37, 43} if any(row.get('feature', '').startswith('sway_acceleration_rms_') and row['value'] is not None for row in results.rows) else set()
    for item in rows:
        if item['signal_source'] == 'inventory' and int(item['sway_feature_id']) in legacy:
            continue
        row = item.copy()
        value, unit, measure = (row.pop(key) for key in ('value', 'unit', 'measure'))
        row.pop('aggregate', None)
        results.add(f'sway_extended_{row["signal_source"]}_{measure}', value, unit, measure=measure, sensors='6360' if row['signal_source'] in ('lumbar_acceleration', 'lumbar_apparent_tilt', 'pendulum_com') else '', **row)


def spectrogram_embedding(spectrogram, encoder):
    """Apply a supplied compatible trained encoder; no training or diagnosis inferred."""
    if encoder is None:
        return [sway_row(41, 'learned_spectrogram_features', reason=CONDITIONAL_REASONS[41])]
    embedding = np.asarray(encoder(spectrogram), float)
    if embedding.ndim != 1 or not len(embedding) or not np.isfinite(embedding).all():
        raise ValueError('The trained sway encoder must return a finite one-dimensional feature vector')
    return [sway_row(41, f'learned_spectrogram_feature_{index}', value, 'model unit', 'Supplied trained encoder; record its weights, preprocessing and validation separately') for index, value in enumerate(embedding)]
