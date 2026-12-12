#!/usr/bin/env python3
"""Extract movement features from explicitly selected aligned or cleaned IMU data.

Run: .venv/bin/python movement_features/main_code/extract_imu_features.py --subjects all
Full cleaned recordings are the default; --stage aligned selects video overlap.
Native signals remain at their original sampling rate. Source files are read only.
"""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.integrate import trapezoid
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from preprocessing.imu.movement_phase.algorithms import METHODS, PARAMETERS, extract, gait_candidates
from preprocessing.imu.movement_phase.data import discover_trials, json_value, read_trial
from preprocessing.imu.movement_phase.extract_phases import boundary_time, event_rows, phase_intervals
from clinical_features import read_anthropometry, read_clinical, sha256
from feature_paths import DEFAULT_DATA, IMU_OUTPUT, PAIRED_OUTPUT
from feature_math import segments, statistics
from balance_math import SWAY_METHOD, SWAY_PARAMETERS, SWAY_PUBLICATION
from sway_extraction import analyze_imu_sway
from sway_math import SWAY_SETTINGS
from imu_feature_math import GRAVITY, freezing_index, rise_velocity, world_acceleration
from imu_feature_math import RISE_PARAMETERS, RISE_SIGNAL_METHOD, phase_rise_velocity
from imu_feature_math import SWAY_ACCELERATION_NOTE, SWAY_SIGNAL_METHOD, SWAY_TILT_NOTE, sway_signals
from head_features import HEAD_MOUNT_NOTE, HEAD_SIGNAL_METHOD, analyze_head_posture, analyze_turn_coordination
from vendor_features import vendor_walking_features
from muscle_features import DEFAULT_CONFIG, TIMING_PUBLICATION, chair_height, chair_height_sensitivity, five_rise_power, measurement_config, merge_anthropometry
from imu_feature_math import SPATIAL_PARAMETERS, autocorrelation_regularities, distance_summary, foot_strides, harmonic_ratio, heading_acceleration, lowpass, sway_features, temporal_features, usable_segments


DEFAULT_OUTPUT = IMU_OUTPUT
FIELDS = ['subject', 'trial', 'task', 'condition', 'modality', 'feature', 'measure', 'side', 'axis', 'window', 'value', 'unit', 'n', 'sample_sd', 'cv_percent', 'status', 'start_s', 'end_s', 'coverage', 'sensors', 'method', 'publication', 'source', 'quality', 'notes', 'source_field', 'source_page', 'source_status', 'source_stage', 'analysis_scope', 'condition_status', 'recorded_condition']
FIELDS += ['sensitivity_lower', 'sensitivity_upper']
FIELDS += ['sway_feature_id', 'sway_feature', 'signal_domain', 'signal_source', 'details_file']
PUBLICATIONS = {'gait': 'Romijnders et al. (2021), Validation of IMU-based gait event detection during curved walking and turning in older adults and Parkinson\'s Disease patients, https://doi.org/10.1186/s12984-021-00828-0; shank mid-swing seeding with local foot-gyro TC peak and IC angular-acceleration refinement; not the published contact algorithm', 'spatial': 'Shah et al. (2022), Inertial Sensor Algorithm to Estimate Walk Distance, https://doi.org/10.3390/s22031077; Potter et al. (2019), https://doi.org/10.3390/s19112601', 'sway': 'Mancini et al. (2012), ISway: a sensitive, valid and reliable measure of postural control, https://doi.org/10.1186/1743-0003-9-59', 'regularity': 'Moe-Nilssen and Helbostad (2004), Estimation of gait cycle characteristics by trunk accelerometry, https://doi.org/10.1016/S0021-9290(03)00233-1', 'harmonics': 'Bellanca et al. (2013), Harmonic ratios: a quantification of step to step symmetry, https://pubmed.ncbi.nlm.nih.gov/23317758/', 'mobility': 'Salarian et al. (2010), iTUG, a Sensitive and Reliable Measure of Mobility, https://doi.org/10.1109/TNSRE.2010.2047606', 'transfers': 'Van Lummel et al. (2013), Automated approach for quantifying the repeated sit-to-stand using one body fixed sensor in young and older adults, https://pubmed.ncbi.nlm.nih.gov/23195854/; local lumbar/thigh adaptation', 'frailty': 'Schwenk et al. (2015), Wearable sensor-based in-home assessment of gait, balance, and physical activity for discrimination of frailty status, https://doi.org/10.1159/000369095'}


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            values = {key: '' if value is None or isinstance(value, (float, np.floating)) and not np.isfinite(value) else value for key, value in row.items()}
            writer.writerow(values)


class Features:
    def __init__(self, trial, phase):
        self.trial, self.phase, self.rows = trial, phase, []
        self.rise_kinematics = []

    def add(self, feature, value=None, unit='', **extra):
        trial = self.trial
        row = dict(subject=trial['subject'], trial=trial['alignment'].get('id', trial['clean_path'].stem), task=trial['task'], condition=trial['condition'], modality='imu', feature=feature, value=value, unit=unit, n=1, status='imu_estimate_needs_validation', source=str(trial['path']), quality=';'.join(self.phase['quality']), coverage=float(trial['valid'].mean()))
        row.update(extra)
        if trial.get('raw_prefix_recovery'):
            row['notes'] = row.get('notes', '') + ' Trimmed prefix recovered from original raw recording with saved calibration; original clean-clock origin retained. See manifest raw_prefix_recovery.'
        scope = 'native_imu_only' if trial.get('stage') == 'clean' else 'aligned_imu'
        row.update(source_stage=trial.get('stage', 'aligned'), analysis_scope=extra.get('analysis_scope', scope), condition_status=trial.get('condition_status', 'recorded'), recorded_condition=trial.get('recorded_condition', trial['condition']), source_status=trial.get('status', 'unknown'))
        if row['condition_status'] == 'unresolved':
            row['status'] = 'imu_estimate_condition_unresolved'
        if value is None or not np.isfinite(value):
            row.update(value=None, status='unavailable', n=extra.get('n', 0))
        self.rows.append(row)
        return row

    def summary(self, feature, values, unit, **extra):
        stats = statistics(values)
        cv = stats['cv'] if extra.pop('include_cv', False) else None
        return self.add(feature, stats['mean'], unit, n=stats['n'], sample_sd=stats['sd'], cv_percent=cv, measure='mean', **extra)


def load_trial(path, condition_review=None):
    trial = read_trial(path)
    with h5py.File(path, 'r') as handle:
        trial['stage'] = 'aligned' if 'Native' in handle else 'clean'
        group = handle['Native/Sensors'] if 'Native' in handle else handle['Sensors']
        for sid, sensor in group.items():
            if sid in trial['sensors']:
                trial['sensors'][sid]['acceleration_unfiltered'] = 'Filtered/Accelerometer' in sensor
                continue
            values = {name: sensor[name][:] for name in ['Accelerometer', 'Gyroscope', 'Angles', 'Orientation'] if name in sensor}
            if any(array.shape != (len(trial['t']), 3 if name in ['Accelerometer', 'Gyroscope'] else 4) for name, array in values.items()):
                raise ValueError(f'Inconsistent native dimensions for sensor {sid}')
            valid = sensor['valid'][:] if 'valid' in sensor else np.ones(len(trial['t']), bool)
            trial['sensors'][sid] = dict(values=values, attrs=dict(sensor.attrs), valid=valid, acceleration_unfiltered='Filtered/Accelerometer' in sensor)
    if trial['stage'] == 'aligned' and trial['clean_path'].is_file():
        with h5py.File(trial['clean_path']) as source:
            for sid, sensor in trial['sensors'].items():
                sensor['acceleration_unfiltered'] = f'Sensors/{sid}/Filtered/Accelerometer' in source
    trial['recorded_condition'] = trial['condition']
    trial['condition_status'] = 'recorded'
    if condition_review:
        if condition_review['source_sha256'] != sha256(trial['clean_path']) or condition_review['recorded_condition'] != trial['condition']:
            raise ValueError('Condition review does not match the source recording')
        if condition_review['status'] not in ['recorded', 'corrected', 'unresolved']:
            raise ValueError('Unknown recording condition review status')
        for evidence in condition_review.get('evidence', []):
            if isinstance(evidence, dict) and 'path' in evidence and sha256(evidence['path']) != evidence['sha256']:
                raise ValueError('Recording condition evidence has changed')
        trial['condition_status'] = condition_review['status']
        trial['condition_review'] = condition_review
        if condition_review['status'] == 'corrected':
            if not condition_review.get('evidence') or condition_review.get('condition') not in ['eyes_open', 'eyes_closed']:
                raise ValueError('A condition correction requires evidence and a known eye condition')
            trial['condition'] = condition_review['condition']
        if condition_review['status'] == 'unresolved':
            trial['condition'] = 'unknown'
        if condition_review['status'] != 'recorded':
            trial['quality'].append('condition_identity_unresolved' if condition_review['status'] == 'unresolved' else 'condition_corrected_with_evidence')
    return trial


def analyze_temporal(results):
    trial, phase = results.trial, results.phase
    observations = temporal_features(trial, phase)
    sensors = phase.get('gait_sensors', '7450;7464')
    timing_method = phase['method'] + '; native IC/TC candidates; complete straight-walking cycles only'
    for feature in ['step_time', 'stride_time', 'stance_time', 'swing_time', 'double_support_time', 'stance_percent', 'swing_percent', 'double_support_percent']:
        for side in ['left', 'right']:
            selected = [item for item in observations if item['feature'] == feature and item['side'] == side]
            values = [item['value'] for item in selected]
            unit = '%' if feature.endswith('percent') else 's'
            extra = dict(side=side, sensors=sensors, publication=PUBLICATIONS['gait'], method=timing_method, include_cv=True)
            results.summary(feature, values, unit, **extra)
            stats = statistics(values)
            if feature.endswith('time'):
                results.add(feature + '_sd', stats['sd'], unit, side=side, n=stats['n'], method='Sample SD, ddof=1, by side', publication=PUBLICATIONS['frailty'])
                results.add(feature + '_cv', stats['cv'], '%', side=side, n=stats['n'], method='100 * sample SD / positive mean, by side', publication=PUBLICATIONS['frailty'])
    steps = [item['value'] for item in observations if item['feature'] == 'step_time']
    results.add('cadence', float(60 / np.mean(steps)) if steps else None, 'steps/min', n=len(steps), sensors=sensors, method='60 / mean opposite-foot step interval; ' + phase['method'], publication=PUBLICATIONS['mobility'])
    for feature in ['stance_time', 'swing_time']:
        left = [item['value'] for item in observations if item['feature'] == feature and item['side'] == 'left']
        right = [item['value'] for item in observations if item['feature'] == feature and item['side'] == 'right']
        if left and right:
            ratio = float(np.mean(right) / np.mean(left))
            results.add(feature + '_right_left_ratio', ratio, 'ratio', side='right/left', n=len(left) + len(right), method='mean(R) / mean(L)', publication='Yogev et al. (2007), https://pubmed.ncbi.nlm.nih.gov/16972073/')
            if feature == 'swing_time':
                results.add('swing_time_gait_asymmetry', float(100 * abs(np.log(ratio))), 'scaled index', n=len(left) + len(right), method='100 * abs(ln(mean(R) / mean(L)))', publication='Yogev et al. (2007), https://pubmed.ncbi.nlm.nih.gov/16972073/')
    return observations


def analyze_spatial(results, settings):
    trial, phase = results.trial, results.phase
    strides, rejected = foot_strides(trial, phase, settings)
    note = 'Vendor orientation; minimum-angular-speed stationary anchors; linear endpoint velocity correction. Level overground walking adaptation. Rejects are retained; no imputation.'
    for side in ['left', 'right']:
        selected = [item for item in strides if item['side'] == side and item['straight']]
        for feature, key, unit in [('stride_length', 'length_m', 'm'), ('gait_speed', 'speed_m_s', 'm/s')]:
            values = [item[key] for item in selected]
            results.summary(feature, values, unit, side=side, sensors='7469' if side == 'left' else '7452', method='Horizontal foot-flat displacement / midstance-to-midstance interval' if feature == 'gait_speed' else 'Horizontal displacement between successive same-foot stationary anchors', publication=PUBLICATIONS['spatial'], notes=note, include_cv=True)
            stats = statistics(values)
            results.add(feature + '_sd', stats['sd'], unit, side=side, n=stats['n'], method='Sample SD by side', publication=PUBLICATIONS['frailty'])
            results.add(feature + '_cv', stats['cv'], '%', side=side, n=stats['n'], method='100 * sample SD / positive mean, by side', publication=PUBLICATIONS['frailty'])
    start, end = float(trial['t'][0]), float(trial['t'][-1] + 1 / trial['fs'])
    distance = distance_summary(trial, strides, phase, start, end, settings)
    results.add('observed_stride_distance', distance['distance_m'], 'm', n=distance['n'], sensors='7469;7452', method='Average of left and right sums of accepted horizontal stride displacements', publication=PUBLICATIONS['spatial'], start_s=start, end_s=end, coverage=min(distance['left_motion_coverage'], distance['right_motion_coverage']), notes='Partial boundary and rejected strides are omitted; inspect per-foot totals and coverage in distance.json.')
    return strides, rejected, distance


def analyze_walking_signals(results, observations):
    trial, phase = results.trial, results.phase
    selected = phase['lanes']['task'] == 'straight_walking'
    for window, (a, b) in enumerate(usable_segments(trial, ['6360'], ['Accelerometer', 'Orientation'], selected, 3)):
        sensor = trial['sensors']['6360']['values']
        times = trial['t'][a:b]
        acc = heading_acceleration(sensor['Accelerometer'][a:b], sensor['Orientation'][a:b])
        acc = lowpass(acc, trial['fs'], 15)
        cycles = [item for item in phase['cycles'] if item['eligible'] and a <= item['ic'] < item['next_ic'] < b]
        local = [item for item in observations if item['start_s'] >= times[0] and item['end_s'] <= times[-1]]
        steps = [item['value'] for item in local if item['feature'] == 'step_time']
        strides = [item['value'] for item in local if item['feature'] == 'stride_time']
        for axis, values in zip(['AP', 'ML', 'vertical'], acc.T):
            extra = dict(axis=axis, window=window, start_s=float(times[0]), end_s=float(times[-1]), sensors='6360')
            results.add('gait_acceleration_rms', float(np.sqrt(np.mean((values - values.mean()) ** 2))), 'm/s^2', n=len(values), method='RMS of demeaned gravity-removed lumbar acceleration; 15 Hz low-pass', publication=PUBLICATIONS['regularity'], **extra)
            repeated_cycles = max((sum(item['side'] == side for item in cycles) for side in ['left', 'right']), default=0)
            if repeated_cycles >= 5 and steps and strides:
                regularities = autocorrelation_regularities(values, trial['fs'], np.median(steps), np.median(strides))
                if regularities:
                    results.add('step_regularity', regularities[0], 'autocorrelation', n=len(values), method='Unbiased normalized autocorrelation at median event-derived step lag', publication=PUBLICATIONS['regularity'], **extra)
                    results.add('stride_regularity', regularities[1], 'autocorrelation', n=len(values), method='Unbiased normalized autocorrelation at median event-derived stride lag', publication=PUBLICATIONS['regularity'], **extra)
            for side in ['left', 'right']:
                ratios = [harmonic_ratio(times, values, trial['t'][item['ic']], trial['t'][item['next_ic']], axis) for item in cycles if item['side'] == side]
                ratios = [value for value in ratios if value is not None]
                if ratios:
                    results.summary('harmonic_ratio', ratios, 'ratio', side=side, method='First 20 Fourier harmonics per stride; even/odd for AP/vertical, odd/even for ML', publication=PUBLICATIONS['harmonics'], **extra)


def analyze_sway(results):
    trial, phase = results.trial, results.phase
    selected = np.char.startswith(phase['lanes']['task'], 'standing_')
    found = False
    for window, (a, b) in enumerate(usable_segments(trial, ['6360'], ['Accelerometer'], selected, 2)):
        found = True
        sensor = trial['sensors']['6360']['values']
        acc = sway_signals(sensor['Accelerometer'][a:b], trial['fs'])['acceleration']
        for feature, value, unit in sway_features(trial['t'][a:b], acc, trial['fs'], prefiltered=True):
            shape = any(label in feature for label in ['covariance', 'ellipse', 'entropy'])
            method = SWAY_SIGNAL_METHOD + '; 3.5 Hz zero-phase Butterworth; centered per continuous standing window; PSD band 0.1-3.5 Hz'
            note = SWAY_ACCELERATION_NOTE + ' Acceleration-domain balance outcome; no CoP or whole-body CoM displacement is inferred.'
            if shape:
                method += '; ' + SWAY_METHOD
                note += ' Ellipse describes data spread, not a confidence interval for the mean. Entropy is blank for short/constant signals or zero matching template pairs.'
            ids = [('rms', '3'), ('range', '8'), ('mean_radius', '1'), ('path_length', '14'), ('jerk_cost', '27'), ('ellipse', '17'), ('loop_frequency', '29'), ('median_frequency', '31'), ('95_percent_frequency', '32'), ('centroidal_frequency', '33'), ('sway_power', '37'), ('sample_entropy', '43')]
            feature_id = next((number for label, number in ids if label in feature), '')
            metadata = dict(window=window, n=b - a, start_s=float(trial['t'][a]), end_s=float(trial['t'][b - 1]))
            if feature_id == '43':
                count = min(SWAY_PARAMETERS['entropy_min_samples'], int(np.floor((trial['t'][b - 1] - trial['t'][a]) * 10 + 1e-8)) + 1)
                metadata.update(n=count, end_s=float(trial['t'][a] + (count - 1) / 10))
            results.add(feature, value, unit, sway_feature_id=feature_id, signal_domain='acceleration', signal_source='lumbar_acceleration', sensors='6360', method=method, publication=SWAY_PUBLICATION if shape else PUBLICATIONS['sway'], notes=note, **metadata)
    if not found:
        results.add('sway_acceleration_rms_horizontal', notes='No continuous usable standing interval of at least two seconds.', publication=PUBLICATIONS['sway'])


def analyze_freezing_index(results):
    trial = results.trial
    note = 'Exploratory shank vertical-acceleration power ratio; no episode classification, count, duration or freezing percentage. Uses the base native acceleration, not Filtered/Accelerometer; no further low-pass is applied. In the project schema, acc_cutoff_hz describes only the separately saved Filtered dataset.'
    method = 'World-vertical shank acceleration; 6 s Hann periodogram windows every 0.5 s; integral(PSD,3-8 Hz)/integral(PSD,0.5-3 Hz); no squaring or log normalization'
    publication = 'Moore et al. (2008), https://pubmed.ncbi.nlm.nih.gov/17928063/; declared ratio variant discussed in https://doi.org/10.3389/fneur.2025.1528963'
    for side, sid in [('left', '7450'), ('right', '7464')]:
        sensor = trial['sensors'].get(sid, {})
        cutoff = sensor.get('attrs', {}).get('acc_cutoff_hz', np.inf)
        retained = sensor.get('acceleration_unfiltered', False) or cutoff >= 8
        rows = []
        blocks = usable_segments(trial, [sid], ['Accelerometer', 'Orientation'], minimum_s=5.9) if retained and trial['fs'] > 16 else []
        for a, b in blocks:
            values = sensor['values']
            vertical = world_acceleration(values['Accelerometer'][a:b], values['Orientation'][a:b])[:, 2]
            for item in freezing_index(trial['t'][a:b], vertical, trial['fs']):
                extra = {key: item[key] for key in ['start_s', 'end_s', 'n']}
                rows.append(results.add('freezing_index', item['value'], 'ratio', side=side, sensors=sid, window=len(rows), status='exploratory_imu_index', method=method, publication=publication, notes=note + f' Locomotor-band power={item["locomotor_power"]:.9g}; freezing-band power={item["freezing_band_power"]:.9g} m^2/s^4. Unfiltered base confirmed={sensor.get("acceleration_unfiltered", False)}; filter metadata={cutoff:g} Hz.', **extra))
        if not rows:
            results.add('freezing_index', side=side, sensors=sid, unit='ratio', method=method, publication=publication, notes=note + ' No usable six-second shank window with sampling >16 Hz and acceleration cutoff >=8 Hz.')


def turning_contacts(trial):
    events = []
    for side, sid in [('left', '7450'), ('right', '7464')]:
        for a, b in usable_segments(trial, [sid], ['Gyroscope'], minimum_s=0.75):
            values = trial['sensors'][sid]['values']['Gyroscope'][a:b]
            block = trial | dict(t=trial['t'][a:b], sensors={sid: dict(values={'Gyroscope': values})})
            _, contacts, _ = gait_candidates(block, PARAMETERS)
            events.extend(dict(index=a + item['ic'], time_s=float(trial['t'][a + item['ic']]), side=side, sensor=sid) for item in contacts.get(side, []))
    return sorted(events, key=lambda item: item['index'])


def analyze_motion(results):
    trial, phase = results.trial, results.phase
    selected = phase['lanes']['task'] == 'straight_walking' if trial['task'] == 'walk' else phase['lanes']['task'] != 'unclassified'
    signals = ['Accelerometer'] if trial['task'] == 'sway' else ['Angles', 'Gyroscope']
    for window, (a, b) in enumerate(usable_segments(trial, ['6360'], signals, selected, 1)):
        sensor = trial['sensors']['6360']['values']
        angles = sway_signals(sensor['Accelerometer'][a:b], trial['fs'])['apparent_tilt'] if trial['task'] == 'sway' else lowpass(sensor['Angles'][a:b, :2], trial['fs'], 6)
        for axis, values in zip(['pitch', 'roll'], angles.T):
            extra = dict(axis=axis, window=window, sensors='6360', start_s=float(trial['t'][a]), end_s=float(trial['t'][b - 1]), publication=PUBLICATIONS['mobility'], notes='Relative to the saved quiet posture; nominal mounting axes and Euler-angle coupling limit interpretation.')
            method = 'Mean vendor-derived quiet-referenced segment angle'
            if trial['task'] == 'sway':
                extra.update(notes=SWAY_TILT_NOTE, signal_source='lumbar_apparent_tilt', signal_domain='angle')
                method = SWAY_SIGNAL_METHOD + '; mean apparent accelerometer tilt'
            results.summary('trunk_inclination_component', values, 'degree', method=method, **extra)
            results.add('trunk_angular_excursion', float(np.ptp(values)), 'degree', n=len(values), method='max(angle) - min(angle) in a continuous window', **extra)


def recover_turn_prefix(trial):
    raw_path = trial['clean_path'].parent.parent / 'rawData' / trial['clean_path'].name
    if not raw_path.is_file() or trial['task'] != 'turn_360':
        return trial
    from preprocessing.imu.preprocess_imu import body_angles
    with h5py.File(raw_path, 'r') as raw:
        times = raw['Sensors/6360/Time'][:].reshape(-1).astype(np.int64)
        cut = int(np.searchsorted(times, trial['time_us'][0]))
        if cut == 0 or not np.array_equal(times[cut:cut + len(trial['time_us'])], trial['time_us']):
            return trial
        raw_t = (times - times[0]) / 1e6
        sensors = {}
        for sid, sensor in trial['sensors'].items():
            if f'Sensors/{sid}/Time' not in raw or not np.array_equal(raw[f'Sensors/{sid}/Time'][:].reshape(-1), times):
                return trial
            attrs = sensor['attrs']
            matrix = attrs['R_body_from_sensor']
            values = dict(Accelerometer=raw[f'Sensors/{sid}/Accelerometer'][:] @ matrix.T, Gyroscope=(raw[f'Sensors/{sid}/Gyroscope'][:] - attrs['gyro_bias_rad_s']) @ matrix.T)
            if 'Angles' in sensor['values'] or 'Orientation' in sensor['values']:
                quiet = slice(np.searchsorted(raw_t, attrs['quiet_start_s']), np.searchsorted(raw_t, attrs['quiet_end_s'], side='right'))
                angles, orientation = body_angles(raw[f'Processed/{sid}/Orientation'][:], matrix, quiet)
                values.update(Angles=angles, Orientation=orientation)
            for name, original in sensor['values'].items():
                if not np.allclose(values[name][cut:cut + len(original)], original, atol=2e-3, rtol=1e-5):
                    raise ValueError(f'Raw prefix calibration does not reproduce saved {sid}/{name}')
            combined = {name: np.concatenate([values[name][:cut], original]) for name, original in sensor['values'].items()}
            sensors[sid] = sensor | dict(values=combined, valid=np.r_[np.ones(cut, bool), sensor['valid']])
    prefix_t = trial['t'][0] + (times[:cut] - int(trial['time_us'][0])) / 1e6
    rate = float(trial['attrs'].get('imu_rate', 1))
    video = trial['video_t'][0] + rate * (prefix_t - trial['t'][0])
    provenance = dict(source=str(raw_path), sha256=sha256(raw_path), samples=cut, recovered_s=float(trial['t'][0] - prefix_t[0]), calibration='Saved body rotation, gyro bias and quiet-window Euler reference; reconstructed overlap checked against every saved sensor signal.', time_base='Original clean clock extended to negative seconds; source indices refer to the raw recording.')
    return trial | dict(t=np.r_[prefix_t, trial['t']], video_t=np.r_[video, trial['video_t']], time_us=np.r_[times[:cut], trial['time_us'].astype(np.int64)], source_index=np.arange(cut + len(trial['t'])), sensors=sensors, valid=np.r_[np.ones(cut, bool), trial['valid']], raw_prefix_recovery=provenance)


def analyze_turns(results):
    trial, phase = results.trial, results.phase
    contacts = turning_contacts(trial)
    details = []
    for number, turn in enumerate(phase['turns'], 1):
        a, b = turn['start'], turn['end']
        start = float(trial['t'][a])
        end = boundary_time(trial['t'], b, 1 / trial['fs'], endpoint=True)
        sensor = trial['sensors']['6360']['values']
        gyro_angle, peak = None, None
        if 'Gyroscope' in sensor and 'Orientation' in sensor:
            rotation = Rotation.from_quat(sensor['Orientation'][a:b, [1, 2, 3, 0]])
            yaw_rate = rotation.apply(sensor['Gyroscope'][a:b])[:, 2]
            gyro_angle = abs(float(np.degrees(trapezoid(yaw_rate, trial['t'][a:b]))))
            smooth_rate = lowpass(yaw_rate, trial['fs'], 1.5) if b - a > 32 else yaw_rate
            peak = float(np.max(np.abs(np.degrees(smooth_rate))))
        extra = dict(window=number, side=turn['direction'], start_s=start, end_s=end, sensors='6360', publication=PUBLICATIONS['mobility'], notes='Local Pham heading adaptation; turn boundaries and completed angle need validation. ' + ';'.join(turn['flags']))
        partial = 'boundary_truncated' in turn['flags']
        if partial:
            extra['notes'] += ' Observed partial turn only; complete-turn measurements are unavailable.'
        speed = gyro_angle / (end - start) if gyro_angle is not None else None
        for feature, value, unit in [('turn_duration', end - start, 's'), ('turn_angle', gyro_angle, 'degree'), ('turn_mean_angular_speed', speed, 'degree/s'), ('turn_peak_angular_speed', peak, 'degree/s'), ('turn_hesitation_count', len(turn['hesitations']), 'hesitations')]:
            method = 'Integrated calibrated lumbar gyroscope projected onto world vertical; mean/peak speed use the same signal' if feature in ['turn_angle', 'turn_mean_angular_speed', 'turn_peak_angular_speed'] else 'Candidate turn interval from unwrapped lumbar heading'
            results.add(feature, None if partial else value, unit, method=method, **extra)
        if partial:
            results.add('partial_turn_observed_duration', end - start, 's', method='Duration observed inside available data; full turn is truncated', **extra)
            results.add('partial_turn_observed_angle', abs(turn['angle_deg']), 'degree', method='Angular excursion observed inside available data; full turn is truncated', **extra)
        results.add('turn_heading_excursion', None if partial else abs(turn['angle_deg']), 'degree', method='Unwrapped orientation-heading excursion; diagnostic that can include sensor-fusion heading jumps', **extra)
        if gyro_angle is not None:
            note = extra['notes'] + f' Gyro-versus-heading excursion difference={abs(gyro_angle - abs(turn["angle_deg"])):.3g} degrees; this is signal agreement, not independent ground truth.'
            results.add('turn_gyro_angle', None if partial else gyro_angle, 'degree', method='Time integral of calibrated lumbar gyroscope projected onto world vertical over the same candidate turn interval', **(extra | dict(notes=note)))
        covered = any(lo <= a and hi >= b for lo, hi in usable_segments(trial, ['7450', '7464'], ['Gyroscope'], minimum_s=0.75))
        selected = [item for item in contacts if a <= item['index'] < b]
        details.extend(dict(turn=number, **item) for item in selected)
        note = extra['notes'] + ' Bilateral shank IC candidates are detected during turns without the straight-cycle eligibility filter; pivots and shuffles may be miscounted and require review. Missing bilateral coverage leaves the count blank.'
        results.add('turn_step_count', len(selected) if covered and not partial else None, 'steps', n=len(selected) if covered and not partial else 0, method='Count bilateral shank candidate initial contacts in the half-open turn interval [start,end)', **(extra | dict(sensors='7450;7464', notes=note)))
    return details


def analyze_transitions(results, config=None):
    trial, phase = results.trial, results.phase
    config = config or {}
    complete_rises = [item for item in phase['transitions'] if item['phase'] == 'rising' and item['complete'] and 'boundary_truncated' not in item['flags']]
    results.add('complete_rise_count', len(complete_rises), 'rises', n=len(complete_rises), sensors='6360;6306;6307', method='Count complete seated-to-standing thigh/lumbar transitions', publication=PUBLICATIONS['transfers'])
    for number, item in enumerate(phase['transitions'], 1):
        if not item['complete'] or 'boundary_truncated' in item['flags']:
            continue
        a, b = item['start'], item['end']
        start = float(trial['t'][a])
        end = boundary_time(trial['t'], b, 1 / trial['fs'], endpoint=True)
        sensor = trial['sensors']['6360']['values']
        pitch = lowpass(sensor['Angles'][a:b, 0], trial['fs'], 5) if b - a > 32 else sensor['Angles'][a:b, 0]
        angular_speed = np.abs(np.degrees(sensor['Gyroscope'][a:b, 1]))
        extra = dict(window=number, start_s=start, end_s=end, sensors='6360;6306;6307', publication=PUBLICATIONS['mobility'], notes='Movement-preparation to standing/seated posture; not seat-off timing. Segmentation is a local lumbar/thigh adaptation.')
        for feature, value, unit in [('duration', end - start, 's'), ('trunk_pitch_excursion', float(np.ptp(pitch)), 'degree'), ('peak_trunk_angular_speed', float(angular_speed.max()), 'degree/s'), ('mean_trunk_angular_speed', float(angular_speed.mean()), 'degree/s')]:
            results.add(item['phase'] + '_' + feature, value, unit, method='Candidate transfer interval; lumbar sagittal gyroscope and pitch', **extra)
        if item['phase'] == 'rising':
            analyze_rise_kinematics(results, item, number, config)
    if not complete_rises:
        results.add('sit_to_stand_peak_vertical_velocity', unit='m/s', sensors='6360', signal_source=RISE_SIGNAL_METHOD, signal_domain='velocity', method=RISE_SIGNAL_METHOD, notes='No complete eligible rising transition was detected; no endpoint-constrained velocity is available.')
    if trial['task'] == 'sit_to_stand':
        duration, note = None, 'Fewer than five complete rises are present in the aligned recording.'
        if len(complete_rises) >= 5:
            a, b = complete_rises[0]['start'], complete_rises[4]['end']
            continuous = np.all(trial['valid'][a:b]) and np.all(np.diff(trial['t'][a:b]) <= 1.5 / trial['fs']) and np.all(phase['lanes']['task'][a:b] != 'unclassified')
            if continuous:
                duration = boundary_time(trial['t'], b, 1 / trial['fs'], endpoint=True) - trial['t'][a]
                note = 'First candidate rising onset to fifth completed standing posture. Candidate movement onset differs from a command-timed clinical endpoint.'
        start = float(trial['t'][complete_rises[0]['start']]) if duration is not None else None
        extra = dict(start_s=start, end_s=start + duration if duration is not None else None)
        results.add('five_rise_duration', duration, 's', n=5 if duration is not None else 0, method='First rising onset to fifth rise completion, only with continuous complete coverage', publication=PUBLICATIONS['transfers'], notes=note, **extra)
        power, power_note = five_rise_power(duration, config)
        power_note = note + ' ' + power_note
        for feature, key, unit in [('sit_to_stand_mean_concentric_power', 'power', 'W'), ('relative_sit_to_stand_mean_concentric_power', 'relative_power', 'W/kg')]:
            value = power[key] if power else None
            mass_note = ' Measured body mass is unavailable.' if key == 'power' and power and value is None else ''
            results.add(feature, value, unit, n=5 if value is not None else 0, measure='Alcazar five-rise timing estimate', method='0.9*m*g*(0.5*height-chair_height)/(0.1*five_rise_duration); divide by m for W/kg', publication=TIMING_PUBLICATION, notes=power_note + mass_note, sensitivity_lower=power[key + '_lower'] if power else None, sensitivity_upper=power[key + '_upper'] if power else None, **extra)
        seat, seat_note = chair_height(config)
        low, high, sensitivity_note = chair_height_sensitivity(config, seat)
        results.add('sit_to_stand_chair_height', seat, 'm', measure='power estimator chair-height input', status='video_geometry_estimate' if config.get('chair_height_m') is None else 'supplied_measurement', analysis_scope='measurement_input', method='Recorded chair_height_m or measured body_height_m*seat_to_floor_px/standing_height_px', notes=seat_note + ' ' + sensitivity_note, sensitivity_lower=low, sensitivity_upper=high)


def analyze_rise_kinematics(results, item, number, config):
    trial = results.trial
    a, b = item['start'], item['end']
    times = trial['t'][a:b]
    extra = dict(window=number, start_s=float(times[0]), end_s=float(times[-1]), sensors='6360', publication='Soangra and Lockhart (2012), https://pmc.ncbi.nlm.nih.gov/articles/PMC3716258/; local lumbar pitch adaptation')
    # The fourth-order zero-phase filter requires more than 15 samples.
    peaks = False
    if len(times) > 15:
        pitch = lowpass(trial['sensors']['6360']['values']['Angles'][a:b, 0], trial['fs'], 5)
        rate = np.gradient(pitch, times)
        flexion = int(np.argmax(rate))
        extension = flexion + int(np.argmin(rate[flexion:]))
        peaks = rate[flexion] > 5 and rate[extension] < -5 and 0 < flexion < extension < len(times) - 1
    if peaks:
        values = [('rise_onset_to_peak_flexion_time', times[flexion] - times[0]), ('rise_peak_flexion_to_peak_extension_time', times[extension] - times[flexion]), ('rise_peak_extension_to_end_time', times[-1] - times[extension])]
        for feature, value in values:
            results.add(feature, float(value), 's', method='Ordered positive/negative extrema of filtered lumbar pitch rate within the complete rise candidate', notes='Candidate flexion/extension timing; lumbar placement and Butterworth filtering adapt the source method. Does not establish seat-off or the four anatomical STS phases.', **extra)
    else:
        reason = 'The rise interval is too short for the lumbar pitch filter.' if len(times) <= 15 else 'The complete rise interval lacks an interior positive flexion peak followed by a negative extension peak.'
        results.add('rise_peak_flexion_to_peak_extension_time', unit='s', method='Ordered lumbar pitch-rate extrema', notes=reason, **extra)
    analyze_phase_rise_velocity(results, item, number)
    kinematics, reason = rise_velocity(trial, item, results.phase['transitions'])
    reviewed = next((rise for rise in config.get('reviewed_rises', []) if rise.get('reviewed') and rise['start_s'] <= times[0] and rise['end_s'] >= times[-1]), None)
    power, power_note = None, 'Power requires a reviewed seat-off-to-standing interval and a declared lumbar CoM approximation; no chair-supported interval is treated as unsupported power.'
    if kinematics and reviewed and reviewed.get('com_model') == 'lumbar_proxy':
        selected = (kinematics['times'] >= reviewed['seat_off_s']) & (kinematics['times'] <= reviewed['standing_s'])
        bounds = kinematics['start_s'] <= reviewed['seat_off_s'] < reviewed['standing_s'] <= kinematics['end_s']
        if bounds and np.count_nonzero(selected) >= 3:
            power = float(np.max((GRAVITY + kinematics['acceleration'][selected]) * kinematics['velocity'][selected]))
            power = power if power > 0 else None
            power_note = 'Reviewed unsupported interval; F/m=g+corrected world-vertical lumbar acceleration. Lumbar CoM proxy and measured weight do not establish isolated muscle force.'
    if kinematics is None:
        power_note += ' ' + reason
    power_extra = extra | dict(publication='Zijlstra et al. (2010), https://pubmed.ncbi.nlm.nih.gov/19963386/; declared local lumbar CoM proxy and unsupported-phase calculation')
    results.add('relative_sit_to_stand_peak_power', power, 'W/kg', method='max((g+az)*vz) over reviewed seat-off-to-standing interval', notes=power_note, **power_extra)
    mass = config.get('body_mass_kg')
    if mass is not None and (isinstance(mass, bool) or not np.isfinite(mass) or mass <= 0):
        raise ValueError('body_mass_kg must be a finite positive measured mass')
    absolute = power * mass if power is not None and mass is not None else None
    results.add('sit_to_stand_peak_power', absolute, 'W', method='body_mass_kg * relative peak power', notes=power_note + (' Measured body mass is missing.' if mass is None else f' Supplied mass={mass:g} kg.'), **power_extra)


def analyze_phase_rise_velocity(results, item, number):
    trial = results.trial
    times = trial['t'][item['start']:item['end']]
    extra = dict(window=number, start_s=float(times[0]), end_s=float(times[-1]), sensors='6360')
    motion, failure = phase_rise_velocity(trial, item, results.phase['transitions'])
    velocity = float(np.max(motion['velocity'])) if motion else None
    method = RISE_SIGNAL_METHOD + '; 5 Hz world-vertical acceleration integrated within the complete detected rise; linear endpoint velocity constraint'
    assumption = 'Zero vertical velocity is assumed at the complete thigh/lumbar rise endpoints, rather than established by measured stillness. Lumbar sensor motion is a CoM proxy. Boundary sensitivity uses +/-0.1 s endpoint scenarios, not confidence limits.'
    note = failure + ' ' if failure else f'Height gain={motion["displacement_m"]:.6g} m; vertical velocity correction={motion["velocity_correction_m_s"]:.6g} m/s. '
    bounds = dict(sensitivity_lower=motion['sensitivity_lower'], sensitivity_upper=motion['sensitivity_upper']) if motion else {}
    definition = dict(signal_source=RISE_SIGNAL_METHOD, signal_domain='velocity', status='imu_phase_constrained_estimate_needs_validation', n=len(motion['times']) if motion else 0)
    publication = 'Local lumbar phase-endpoint adaptation; zero-endpoint integration convention: https://www.jmir.org/2026/1/e100936/; lumbar rise kinematics: https://pmc.ncbi.nlm.nih.gov/articles/PMC5948784/'
    results.add('sit_to_stand_peak_vertical_velocity', velocity, 'm/s', method=method, notes=note + assumption, **(extra | dict(publication=publication) | bounds | definition))
    if motion:
        results.rise_kinematics.append(dict(window=number, **motion))


def save_rise_details(results, output):
    for item in results.rise_kinematics:
        filename = Path('details') / f'rise_velocity_{item["window"]}.npz'
        (output / filename).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / filename, signal_method=RISE_SIGNAL_METHOD, **item)
        for row in results.rows:
            if row['feature'] == 'sit_to_stand_peak_vertical_velocity' and row['window'] == item['window']:
                row['details_file'] = str(filename)


def analyze_tug(results):
    intervals = phase_intervals(results.trial, results.phase)
    for item in intervals:
        if item['lane'] == 'task' and item['phase'] in ['chair_rise', 'outward_walk', '180_turn', 'return_walk', 'chair_turn_and_sit']:
            results.add('tug_' + item['phase'] + '_duration', item['duration_s'], 's', start_s=item['start_s'], end_s=item['end_s'], method='Duration of a continuous candidate TUG component; split bouts stay separate', publication=PUBLICATIONS['mobility'], notes='A declared multisensor composite; incomplete clips do not establish full TUG time.')
    rises = [item for item in results.phase['transitions'] if item['phase'] == 'rising' and item['complete']]
    lowers = [item for item in results.phase['transitions'] if item['phase'] == 'lowering' and item['complete']]
    value = None
    if rises and lowers and rises[0]['start'] < lowers[-1]['end']:
        a, b = rises[0]['start'], lowers[-1]['end']
        labels = results.phase['lanes']['task'][a:b]
        if np.all(np.diff(results.trial['t'][a:b]) <= 1.5 / results.trial['fs']) and all(np.any(labels == label) for label in ['outward_walk', '180_turn', 'return_walk']) and 'unclassified' not in labels:
            value = boundary_time(results.trial['t'], b, 1 / results.trial['fs'], endpoint=True) - results.trial['t'][a]
    results.add('tug_total_duration', value, 's', method='Complete candidate rise-to-final-seat interval with both walks and a far turn', publication=PUBLICATIONS['mobility'], notes='No full duration is assigned when required components or continuous coverage are missing.')


def analyze_six_minute(results, strides, config, settings=None):
    trial, phase = results.trial, results.phase
    start = float(config.get('six_minute_start_s', 0))
    if not np.isfinite(start) or start < 0:
        raise ValueError('The supplied six-minute onset must be finite nonnegative clean-clock seconds')
    distance = distance_summary(trial, strides, phase, start, start + 360, settings)
    notes = 'Six-minute task assumed from dataset protocol; default clean-clock onset is 0 s. No distance is extrapolated over missing signals or rejected strides. Foot-motion coverage excludes sustained stationary samples using the same gyro/acceleration criteria as stride anchors; original task-time coverage is retained separately in distance.json. Straight and turning strides contribute.'
    if config.get('six_minute_start_s') is not None:
        notes = 'Supplied clean-clock six-minute onset. ' + notes
    results.add('six_minute_walk_distance', distance['distance_m'] if distance['full_window'] else None, 'm', start_s=start, end_s=start + 360, coverage=distance['signal_coverage'], n=distance['n'], sensors='7469;7452', method='Mean of the two feet horizontal stride-distance sums over 360 s; full native coverage and at least 95% nonstationary foot-motion coverage on each foot required (v2)', publication=PUBLICATIONS['spatial'], notes=notes if distance['full_window'] else notes + ' Full-window or motion-coverage requirement was not met.')
    for minute in range(6):
        a, b = start + 60 * minute, start + 60 * (minute + 1)
        summary = distance_summary(trial, strides, phase, a, b, settings)
        results.add('walk_distance_per_minute', summary['distance_m'] if summary['full_window'] else None, 'm', window=minute + 1, start_s=a, end_s=b, coverage=summary['signal_coverage'], n=summary['n'], method='Same bilateral distance calculation for each nonoverlapping minute', publication=PUBLICATIONS['spatial'], notes='Boundary-crossing strides are excluded; minute totals can be slightly smaller than the full-test total.')
    return distance


def process_trial(path, output, settings, config, trial=None):
    """Extract features from a recording or from its preloaded, configured trial."""
    audit = config.get('source_audit')
    if audit and audit['clean_sha256'] != sha256(path):
        raise ValueError('Raw-to-clean source audit failed or the cleaned source changed')
    if trial is None:
        trial = load_trial(path, config.get('condition_review'))
    # Vendor analysis status is provenance; native eligibility is checked per signal and feature.
    if audit and not audit['native_eligible']:
        raise ValueError('Raw-to-clean source audit did not establish measurement eligibility')
    phase = extract(trial)
    if trial['task'] == 'turn_360' and any(turn['start'] == 0 and 'boundary_truncated' in turn['flags'] for turn in phase['turns']):
        trial = recover_turn_prefix(trial)
        phase = extract(trial)
    results = Features(trial, phase)
    observations, strides, rejected, distances, turn_steps = [], [], [], {}, []
    if trial['task'] == 'walk':
        observations = analyze_temporal(results)
        strides, rejected, distances['observed'] = analyze_spatial(results, settings)
        analyze_walking_signals(results, observations)
        distances['six_minute'] = analyze_six_minute(results, strides, config, settings)
    if trial['task'] == 'sway':
        analyze_sway(results)
    analyze_motion(results)
    analyze_head_posture(results)
    if trial['task'] in ['walk', 'turn_360', 'tug']:
        analyze_freezing_index(results)
        turn_steps = analyze_turns(results)
        analyze_turn_coordination(results)
    if trial['task'] in ['sit_to_stand', 'tug']:
        analyze_transitions(results, config)
    if trial['task'] == 'tug':
        analyze_tug(results)
    output.mkdir(parents=True, exist_ok=False)
    if trial.get('raw_prefix_recovery'):
        import matplotlib
        from preprocessing.imu.movement_phase.extract_phases import write_trial
        with matplotlib.rc_context({'font.family': 'Times New Roman', 'font.size': 12}):
            write_trial(output / 'recovered_movement_phase', trial, phase, plots=True)
    if trial['task'] == 'sway':
        analyze_imu_sway(results, config, output)
    save_rise_details(results, output)
    write_csv(output / 'features.csv', results.rows, FIELDS)
    write_csv(output / 'events.csv', event_rows(trial, phase), ['event', 'side', 'index', 'source_sample_index', 'time_s', 'video_time_s', 'flags'])
    write_csv(output / 'turn_step_events.csv', turn_steps, ['turn', 'index', 'time_s', 'side', 'sensor'])
    write_csv(output / 'phases.csv', phase_intervals(trial, phase), ['lane', 'phase', 'start_index', 'end_index', 'start_s', 'end_s', 'duration_s', 'video_start_s', 'video_end_s'])
    write_csv(output / 'temporal_observations.csv', observations, ['feature', 'side', 'value', 'unit', 'start_s', 'end_s'])
    write_csv(output / 'strides.csv', strides, ['side', 'sensor', 'block', 'start_index', 'end_index', 'start_s', 'end_s', 'duration_s', 'length_m', 'speed_m_s', 'velocity_correction_m_s', 'height_change_m', 'straight'])
    write_csv(output / 'rejected_strides.csv', rejected, ['side', 'sensor', 'block', 'start_index', 'end_index', 'start_s', 'end_s', 'duration_s', 'reason', 'length_m', 'velocity_correction_m_s', 'height_change_m'])
    (output / 'distance.json').write_text(json.dumps(distances, indent=2, default=json_value, allow_nan=False) + '\n')
    manifest = dict(source=str(path), clean_source=str(trial['clean_path']), subject=trial['subject'], task=trial['task'], condition=trial['condition'], fs_hz=trial['fs'], samples=len(trial['t']), clean_clock_start_s=float(trial['t'][0]), clean_clock_end_s=float(trial['t'][-1]), native_time='Native/u - cut_elapsed_s', alignment=trial['alignment'], phase_method=phase['method'], phase_parameters=PARAMETERS, spatial_parameters=settings, trial_config=config, quality=phase['quality'], counts=dict(Counter(row['status'] for row in results.rows)), source_size=path.stat().st_size, source_mtime_ns=path.stat().st_mtime_ns)
    manifest.update(source_stage=trial['stage'], analysis_scope='native_imu_only' if trial['stage'] == 'clean' else 'aligned_imu', native_time='t; original absolute Time in microseconds' if trial['stage'] == 'clean' else manifest['native_time'], source_sha256=sha256(path), clean_source_sha256=sha256(trial['clean_path']) if trial['clean_path'].is_file() else None, recorded_condition=trial['recorded_condition'], condition_status=trial['condition_status'], condition_review=trial.get('condition_review'), video_alignment_required=trial['stage'] == 'aligned')
    manifest['source_status'] = trial['status']
    manifest['sensor_quality'] = trial.get('sensor_quality', [])
    manifest['recording_interval_policy'] = 'full_clean_recording' if trial['stage'] == 'clean' else 'video_overlap'
    if trial.get('raw_prefix_recovery'):
        manifest['raw_prefix_recovery'] = trial['raw_prefix_recovery']
    if trial['task'] == 'walk':
        manifest.update(gait_method=phase['gait_method'], gait_sensors=phase['gait_sensors'])
    manifest['additional_features'] = dict(sway_parameters=SWAY_PARAMETERS, extended_sway_parameters=SWAY_SETTINGS, freezing_index=dict(window_s=6, step_s=0.5, locomotor_band_hz=[0.5, 3], freezing_band_hz=[3, 8], source='native shank world-vertical acceleration', diagnostic=False), turn_steps='bilateral shank IC candidates without straight-cycle filtering', rise_velocity=RISE_PARAMETERS | dict(signal_method=RISE_SIGNAL_METHOD), head_posture=dict(signal_method=HEAD_SIGNAL_METHOD, definition=HEAD_MOUNT_NOTE))
    if trial['task'] == 'sway':
        manifest['additional_features'].update(sway_signal_method=SWAY_SIGNAL_METHOD, sway_acceleration_definition=SWAY_ACCELERATION_NOTE, sway_angle_definition=SWAY_TILT_NOTE, feature_10_definition='Mean absolute centered acceleration; equals feature 11 MAD for this signal. Uncentered values are separate diagnostics.')
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=json_value, allow_nan=False) + '\n')
    return dict(source=str(path), subject=trial['subject'], task=trial['task'], condition=trial['condition'], status='processed', rows=len(results.rows), numeric_rows=sum(row['value'] is not None for row in results.rows), accepted_strides=len(strides), rejected_strides=len(rejected), output=str(output))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subjects', nargs='+', default=['all'])
    parser.add_argument('--data-root', '--preprocessed', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--alignment-run', default='latest')
    parser.add_argument('--stage', choices=['aligned', 'clean'], default='clean', help='Default: full clean native recordings; aligned restricts measurements to video overlap')
    parser.add_argument('--camera', help='Only needed for separate camera exports; shared timelines are read once')
    parser.add_argument('--tasks', nargs='+', choices=sorted(METHODS), default=sorted(METHODS))
    parser.add_argument('--clinical-dir', type=Path, help='Default: <data-root>/Demographic_files')
    parser.add_argument('--no-clinical', action='store_true')
    parser.add_argument('--config', type=Path, help='JSON with spatial_parameters and per-subject trials keyed by alignment id')
    parser.add_argument('--muscle-config', type=Path, default=DEFAULT_CONFIG, help='Shared power/anthropometry inputs; defaults and per-subject trials')
    args = parser.parse_args(argv)
    if args.output.resolve() == PAIRED_OUTPUT and args.stage == 'aligned':
        parser.error('Use run_paired_features.py to update aligned features, or --stage clean --tasks sway for native balance in the consolidated subject folders')
    config = json.loads(args.config.read_text()) if args.config else {}
    muscle_config = json.loads(args.muscle_config.read_text())
    overrides = config.get('spatial_parameters', {})
    if set(overrides) - set(SPATIAL_PARAMETERS) or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0 for value in overrides.values()):
        parser.error('Spatial parameter overrides must be known finite positive numbers')
    settings = SPATIAL_PARAMETERS | overrides
    if settings['min_stride_s'] >= settings['max_stride_s'] or settings['min_stride_m'] >= settings['max_stride_m']:
        parser.error('Minimum stride limits must be below maximum limits')
    if args.output.resolve() == PAIRED_OUTPUT and args.stage == 'clean':
        from consolidate_native_sway import update_native_sway
        return update_native_sway(args)
    subjects = sorted(path for path in args.data_root.glob('Sub[0-9][0-9][0-9]') if path.is_dir()) if args.subjects == ['all'] else [args.data_root / f'Sub{int(value.lower().removeprefix("sub")):03d}' for value in dict.fromkeys(args.subjects)]
    if not subjects:
        parser.error('No subject directories were found at the selected data root')
    stamp = datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')
    output = args.output / stamp
    output.mkdir(parents=True, exist_ok=False)
    summary, all_rows, failures, clinical_provenance = [], [], [], {}
    for subject in subjects:
        subject_output = output / subject.name
        subject_output.mkdir()
        anthropometry = {}
        if not args.no_clinical:
            try:
                clinical, provenance = read_clinical(subject.name, args.clinical_dir or args.data_root / 'Demographic_files')
                anthropometry = read_anthropometry(subject.name, args.clinical_dir or args.data_root / 'Demographic_files')
                write_csv(subject_output / 'clinical_features.csv', clinical, FIELDS)
                all_rows.extend(clinical)
                clinical_provenance[subject.name] = provenance
            except (OSError, ValueError, KeyError) as error:
                failures.append(dict(subject=subject.name, stage='clinical', error=str(error)))
                print(f'{subject.name}: clinical import failed: {error}', file=sys.stderr, flush=True)
        vendor_rows, vendor_manifest = vendor_walking_features(subject)
        if vendor_rows:
            vendor_output = subject_output / 'vendor'
            write_csv(vendor_output / 'features.csv', vendor_rows, FIELDS)
            (vendor_output / 'manifest.json').write_text(json.dumps(vendor_manifest, indent=2) + '\n')
            all_rows.extend(vendor_rows)
        try:
            paths = discover_trials(subject, args.stage, args.alignment_run, args.camera)
        except (OSError, ValueError, KeyError) as error:
            failures.append(dict(subject=subject.name, stage='discovery', error=str(error)))
            paths = []
        if not paths:
            summary.append(dict(subject=subject.name, status=f'skipped_no_{args.stage}_input'))
            print(f'{subject.name}: no {args.stage} IMU trials; clinical measurements retained when available', flush=True)
        for number, path in enumerate(paths, 1):
            try:
                with h5py.File(path, 'r') as handle:
                    metadata = dict(handle.attrs) | json.loads(handle.attrs.get('alignment_metadata', '{}'))
                if metadata.get('task') not in args.tasks:
                    continue
                trial_id = metadata.get('id', path.stem)
                trial_config = measurement_config(muscle_config, subject.name, 'trials', trial_id) | measurement_config(config, subject.name, 'trials', trial_id)
                trial_config = merge_anthropometry(trial_config, anthropometry)
                result = process_trial(path, subject_output / f'{number:02d}_{trial_id}', settings, trial_config)
                summary.append(result)
                if result['status'] == 'processed':
                    with (Path(result['output']) / 'features.csv').open() as handle:
                        all_rows.extend(csv.DictReader(handle))
                print(f'{subject.name} {metadata.get("task")}: {result["status"]}, {result.get("numeric_rows", 0)} numeric features', flush=True)
            except (OSError, ValueError, KeyError) as error:
                failures.append(dict(subject=subject.name, source=str(path), stage='extraction', error=str(error)))
                summary.append(dict(subject=subject.name, source=str(path), status='failed', error=str(error)))
                print(f'{subject.name} {path.parent.name}: failed: {error}', file=sys.stderr, flush=True)
    write_csv(output / 'features.csv', all_rows, FIELDS)
    write_csv(output / 'summary.csv', summary)
    code_paths = [Path(__file__), *[Path(__file__).with_name(name) for name in ('imu_feature_math.py', 'muscle_features.py', 'balance_math.py', 'sway_catalog.py', 'sway_math.py', 'sway_models.py', 'sway_extraction.py', 'head_features.py', 'vendor_features.py', 'feature_math.py', 'clinical_features.py')], PROJECT / 'preprocessing/imu/movement_phase/algorithms.py', PROJECT / 'preprocessing/imu/movement_phase/data.py']
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), arguments=vars(args), config_sha256=sha256(args.config) if args.config else None, source_code_sha256={str(path.relative_to(PROJECT)): sha256(path) for path in code_paths}, subjects=len(subjects), summary=summary, failures=failures, clinical_provenance=clinical_provenance, source_signal_group='Native/Sensors', reference_document=str(PROJECT / 'moevemnt_features/imu_features.md'), spatial_parameters=settings)
    manifest.update(source_stage=args.stage, source_signal_group='Sensors' if args.stage == 'clean' else 'Native/Sensors', analysis_scope='native_imu_only' if args.stage == 'clean' else 'aligned_imu', status='failed' if failures else 'complete', muscle_config_sha256=sha256(args.muscle_config))
    (output / 'run.json').write_text(json.dumps(manifest, indent=2, default=json_value, allow_nan=False) + '\n')
    print(f'Saved {len(all_rows)} feature rows to {output}; {len(failures)} failures', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
