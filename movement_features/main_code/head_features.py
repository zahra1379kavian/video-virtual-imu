"""Head posture and turn coordination proxies from nominally aligned IMUs."""

import numpy as np
from scipy.spatial.transform import Rotation

from feature_math import segments
from imu_feature_math import lowpass, usable_segments


HEAD_NOTE = 'Forehead 7507, sternum 7490, lumbar 6360. Nominal body axes and vendor orientation; lumbar is a pelvis-motion proxy. These are motion descriptors, not eye gaze or a clinical en-bloc-turning score.'
HEAD_SIGNAL_METHOD = 'nominal_mount_vendor_orientation_v1'
HEAD_MOUNT_NOTE = 'Fixed nominal mounting axes reconstructed from saved body-to-world quaternions and the saved sensor-to-body transform. Independent of the trial quiet-posture reference; sensor-to-anatomy offsets and relative sensor-heading errors remain possible. No anatomical neck-angle calibration is claimed.'


def nominal_head_rotation(trial, sid, start, end):
    from preprocessing.imu.preprocess_imu import MOUNTING, body_frame, flip, forward_candidates
    sensor = trial['sensors'][sid]
    attrs = sensor['attrs']
    up = np.asarray(MOUNTING[sid]['up'])
    flipped = attrs.get('flipped', False)
    frame, _, _ = body_frame(flip(up) if flipped else up, forward_candidates(sid, flipped))
    original = np.asarray(attrs['R_body_from_sensor'])
    orientation = sensor['values']['Orientation'][start:end]
    rotation = Rotation.from_quat(orientation[:, [1, 2, 3, 0]])
    return rotation * Rotation.from_matrix(original) * Rotation.from_matrix(frame).inv()


def analyze_head_posture(results):
    trial = results.trial
    for feature, sensors in [('head_pitch', ['7507']), ('neck_flexion_proxy', ['7507', '7490'])]:
        calibrated = all('R_body_from_sensor' in trial['sensors'].get(sid, {}).get('attrs', {}) for sid in sensors)
        blocks = usable_segments(trial, sensors, ['Orientation'], minimum_s=1) if calibrated else []
        for number, (a, b) in enumerate(blocks, 1):
            head = nominal_head_rotation(trial, '7507', a, b)
            rotation = nominal_head_rotation(trial, '7490', a, b).inv() * head if len(sensors) == 2 else head
            forward = rotation.apply(np.tile([1., 0, 0], (b - a, 1)))
            pitch = np.degrees(np.arctan2(-forward[:, 2], np.hypot(forward[:, 0], forward[:, 1])))
            pitch = lowpass(pitch, trial['fs'], 3.5)
            reference = 'sternum nominal mounting frame' if len(sensors) == 2 else 'world horizontal plane'
            method = HEAD_SIGNAL_METHOD + '; forehead forward-axis depression relative to ' + reference + '; 3.5 Hz per continuous recording window'
            extra = dict(window=number, start_s=float(trial['t'][a]), end_s=float(trial['t'][b - 1]), sensors=';'.join(sensors), signal_source=HEAD_SIGNAL_METHOD, signal_domain='angle', method=method, notes=HEAD_NOTE + ' ' + HEAD_MOUNT_NOTE)
            results.summary(feature, pitch, 'degree', **extra)
            results.add(feature + '_excursion', float(np.ptp(pitch)), 'degree', n=b - a, **extra)
        if not blocks:
            results.add(feature, unit='degree', sensors=';'.join(sensors), signal_source=HEAD_SIGNAL_METHOD, signal_domain='angle', method=HEAD_SIGNAL_METHOD, notes='No >=1 s continuous finite orientation window with the saved sensor-to-body transform. ' + HEAD_MOUNT_NOTE)
    return dict(signal_method=HEAD_SIGNAL_METHOD)


def recover_head_references(trial, phase):
    """Rebuild failed quiet references only from the same trial and posture."""
    from preprocessing.imu.preprocess_imu import FRAME_MIN_ANGLE_DEG, QUIET_ACC_STD_MAX, QUIET_GYRO_STD_MAX_DEGS, body_frame, forward_candidates
    labels = phase['lanes'].get('posture', phase['lanes']['task'])
    posture = trial.get('posture', 'unknown')
    selected = labels == 'seated' if posture == 'seated' else np.char.startswith(labels, 'standing') if posture == 'standing' else np.zeros(len(labels), bool)
    sensors, recovered = trial['sensors'].copy(), {}
    for sid in ['7507', '7490']:
        sensor = sensors.get(sid, {})
        attrs = sensor.get('attrs', {})
        if attrs.get('quiet_ok', True) and attrs.get('frame_ok', True):
            continue
        if 'R_body_from_sensor' not in attrs:
            continue
        candidates = []
        width, step = round(trial['fs']), max(1, round(0.125 * trial['fs']))
        values = sensor['values']
        for a, b in usable_segments(trial, [sid], ['Accelerometer', 'Gyroscope', 'Orientation'], selected, 1):
            for start in range(a, b - width + 1, step):
                end = start + width
                gyro_std = np.degrees(np.linalg.norm(values['Gyroscope'][start:end].std(axis=0)))
                acceleration = values['Accelerometer'][start:end]
                if gyro_std < QUIET_GYRO_STD_MAX_DEGS and np.linalg.norm(acceleration, axis=1).std() < QUIET_ACC_STD_MAX:
                    candidates.append((float(gyro_std), start, end))
        if not candidates:
            continue
        score, a, b = min(candidates)
        original = np.asarray(attrs['R_body_from_sensor'])
        up = (values['Accelerometer'][a:b] @ original).mean(axis=0)
        frame, angle, axis = body_frame(up, forward_candidates(sid, attrs.get('flipped', False)))
        if angle < FRAME_MIN_ANGLE_DEG:
            continue
        change = frame @ original.T
        quaternions = values['Orientation']
        valid = np.isfinite(quaternions).all(axis=1) & (np.linalg.norm(quaternions, axis=1) > 1e-8)
        rotation = Rotation.from_quat(quaternions[valid][:, [1, 2, 3, 0]]) * Rotation.from_matrix(change).inv()
        orientation, angles = quaternions.copy(), values.get('Angles', np.full((len(quaternions), 4), np.nan)).copy()
        orientation[valid] = rotation.as_quat()[:, [3, 0, 1, 2]]
        forward = rotation.apply(np.tile([1., 0, 0], (valid.sum(), 1)))
        angles[valid, 0] = np.degrees(np.arctan2(-forward[:, 2], np.hypot(forward[:, 0], forward[:, 1])))
        recovered[sid] = dict(start_s=float(trial['t'][a]), end_s=float(trial['t'][b - 1]), posture=posture, gyro_std_deg_s=score)
        updated = attrs | dict(quiet_ok=True, frame_ok=True, R_body_from_sensor=frame, frame_x_from=axis)
        sensors[sid] = sensor | dict(attrs=updated, values=values | dict(Orientation=orientation, Angles=angles))
    return trial | dict(sensors=sensors), recovered


def analyze_head_posture_quiet_reference(results):
    trial, recovered = recover_head_references(results.trial, results.phase)
    reference_note = ' Same-recording quiet-reference recovery: ' + str(recovered) + '; original source flags retained.' if recovered else ''
    selected = results.phase['lanes']['task'] != 'unclassified'
    blocks = usable_segments(trial, ['7507'], ['Angles'], selected, 1)
    head = trial['sensors'].get('7507', {})
    if not head.get('attrs', {}).get('frame_ok', True) or not head.get('attrs', {}).get('quiet_ok', True):
        blocks = []
    for number, (a, b) in enumerate(blocks, 1):
        pitch = lowpass(head['values']['Angles'][a:b, 0], trial['fs'], 3.5)
        extra = dict(window=number, start_s=float(trial['t'][a]), end_s=float(trial['t'][b - 1]), sensors='7507', notes=HEAD_NOTE + ' Head pitch uses the quiet-posture body frame; no standing reference is substituted for a seated quiet posture.' + reference_note, method='Forward-positive forehead pitch, 3.5 Hz per continuous task window')
        results.summary('head_pitch', pitch, 'degree', **extra)
        results.add('head_pitch_excursion', float(np.ptp(pitch)), 'degree', n=b - a, **extra)
    if not blocks:
        results.add('head_pitch', unit='degree', sensors='7507', notes=HEAD_NOTE + ' No continuous eligible forehead pitch window or the mounting/quiet reference failed.')
    blocks = usable_segments(trial, ['7507', '7490'], ['Orientation'], selected, 1)
    if any(not trial['sensors'].get(sid, {}).get('attrs', {}).get(flag, True) for sid in ['7507', '7490'] for flag in ['frame_ok', 'quiet_ok']):
        blocks = []
    for number, (a, b) in enumerate(blocks, 1):
        head = Rotation.from_quat(trial['sensors']['7507']['values']['Orientation'][a:b, [1, 2, 3, 0]])
        trunk = Rotation.from_quat(trial['sensors']['7490']['values']['Orientation'][a:b, [1, 2, 3, 0]])
        forward = (trunk.inv() * head).apply(np.tile([1., 0, 0], (b - a, 1)))
        pitch = np.degrees(np.arctan2(-forward[:, 2], np.hypot(forward[:, 0], forward[:, 1])))
        pitch = lowpass(pitch, trial['fs'], 3.5)
        extra = dict(window=number, start_s=float(trial['t'][a]), end_s=float(trial['t'][b - 1]), sensors='7507;7490', notes=HEAD_NOTE + ' Relative head-forward elevation in the sternum frame; nominal alignment limits anatomical neck-flexion interpretation.' + reference_note, method='atan2(-z,hypot(x,y)) of head forward axis expressed in sternum body frame; 3.5 Hz')
        results.summary('neck_flexion_proxy', pitch, 'degree', **extra)
        results.add('neck_flexion_proxy_excursion', float(np.ptp(pitch)), 'degree', n=b - a, **extra)
    if not blocks:
        results.add('neck_flexion_proxy', unit='degree', sensors='7507;7490', notes=HEAD_NOTE + ' No common continuous head/sternum orientation window with usable mounting/quiet references.')
    return recovered


def analyze_turn_coordination(results):
    trial = results.trial
    sensors = [('head', '7507'), ('sternum', '7490'), ('lumbar', '6360')]
    blocks = usable_segments(trial, [sid for _, sid in sensors], ['Orientation'], minimum_s=1)
    if any(not trial['sensors'].get(sid, {}).get('attrs', {}).get(flag, True) for _, sid in sensors for flag in ['frame_ok', 'quiet_ok']):
        blocks = []
    for number, turn in enumerate(results.phase['turns'], 1):
        a, b = turn['start'], turn['end']
        block = next(((lo, hi) for lo, hi in blocks if lo <= a < b <= hi), None)
        if block is None:
            results.add('head_sternum_turn_onset_delay', unit='s', window=number, sensors='7507;7490;6360', notes=HEAD_NOTE + ' Missing common continuous orientations or a failed mounting/quiet reference.')
            continue
        lo, hi = block
        start, stop = max(lo, a - round(trial['fs'])), min(hi, b + round(0.5 * trial['fs']))
        times = trial['t'][start:stop]
        heading, onset = {}, {}
        for name, sid in sensors:
            rotation = Rotation.from_quat(trial['sensors'][sid]['values']['Orientation'][start:stop, [1, 2, 3, 0]])
            forward = rotation.apply(np.tile([1., 0, 0], (len(times), 1)))
            if np.any(np.linalg.norm(forward[:, :2], axis=1) < 0.2):
                break
            yaw = np.degrees(np.unwrap(np.arctan2(forward[:, 1], forward[:, 0])))
            yaw = lowpass(yaw, trial['fs'], 1.5)
            heading[name] = yaw - yaw[0]
            rate = np.abs(np.gradient(yaw, times))
            runs = [(first, last) for first, last in segments(rate > 5, times) if last - first >= round(0.1 * trial['fs']) and rate[first:last].max() >= 10 and times[first] < trial['t'][min(b, len(trial['t']) - 1)]]
            onset[name] = float(times[runs[0][0]]) if runs and runs[0][0] > 0 else None
        if len(heading) != 3:
            results.add('head_sternum_turn_onset_delay', unit='s', window=number, notes=HEAD_NOTE + ' A forward axis is nearly vertical; heading is unresolved.')
            continue
        extra = dict(window=number, start_s=float(trial['t'][a]), end_s=float(trial['t'][b - 1]), sensors='7507;7490;6360', notes=HEAD_NOTE + ' Heading changes are zeroed at the common context start (up to 1 s before the lumbar turn); separation is change from that reference. Onsets truncated by context remain blank.')
        for first, second in [('head', 'sternum'), ('head', 'lumbar'), ('sternum', 'lumbar')]:
            label = first + '_' + second
            selected = (times >= trial['t'][a]) & (times <= trial['t'][b - 1])
            separation = heading[first][selected] - heading[second][selected]
            results.add(label + '_turn_peak_heading_separation', float(np.max(np.abs(separation))), 'degree', method='Maximum absolute difference of reference-zeroed world horizontal forward-axis headings during the lumbar turn', n=int(selected.sum()), **extra)
            delay = onset[first] - onset[second] if onset[first] is not None and onset[second] is not None else None
            results.add(label + '_turn_onset_delay', delay, 's', method='First sustained |heading rate|>5 deg/s for >=0.1 s, peak>=10 deg/s; first minus second onset', **extra)
