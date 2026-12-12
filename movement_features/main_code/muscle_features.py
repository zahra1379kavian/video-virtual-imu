"""Functional power estimates with explicit anthropometry, geometry and timing."""

from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from imu_feature_math import GRAVITY


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'muscle_feature_config.json'
TIMING_PUBLICATION = 'Alcazar et al. (2018), https://doi.org/10.1016/j.exger.2018.08.006; assumptions assessed by https://doi.org/10.3390/app122211577'
VIDEO_PUBLICATION = 'Hwang et al. (2026), https://doi.org/10.1002/jcsm.70208; local calibrated landmark/CoM approximation, not a replication of its proprietary pose model'


def measurement_config(config, subject, section, key):
    subject_config = config.get(subject, {})
    shared = {name: value for name, value in subject_config.items() if name not in ('clips', 'trials')}
    return config.get('defaults', {}) | shared | subject_config.get(section, {}).get(key, {})


def positive_measurement(config, key):
    value = config.get(key)
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0):
        raise ValueError(f'{key} must be a finite positive number in the documented units')
    return value


def merge_anthropometry(config, anthropometry):
    result = config.copy()
    for key, source in [('body_mass_kg', 'body_mass_source'), ('body_height_m', 'body_height_source')]:
        if key not in result and key in anthropometry:
            result[key] = anthropometry[key]
            result[source] = anthropometry.get(source, {})
    return result


def chair_height(config):
    measured = positive_measurement(config, 'chair_height_m')
    if measured is not None:
        return measured, 'Supplied chair height; ' + config.get('chair_height_source', 'measurement source unspecified')
    geometry = config.get('chair_height_video', {})
    height = positive_measurement(config, 'body_height_m')
    if not geometry.get('reviewed') or height is None:
        return None, 'Chair height needs a measured value or reviewed video seat/floor and full-standing-height geometry with measured body height.'
    if not geometry.get('same_depth_approximation') or not geometry.get('source_video'):
        return None, 'Video chair-height scaling needs a source video and an explicit local same-depth approximation.'
    standing_px = positive_measurement(geometry, 'standing_height_px')
    seat_px = positive_measurement(geometry, 'seat_to_floor_px')
    if standing_px is None or seat_px is None or seat_px >= standing_px:
        return None, 'Video chair height needs positive full-standing and seat-to-floor pixel heights in the same vertical direction.'
    value = height * seat_px / standing_px
    note = f'Video-estimated chair height={value:.6g} m; H={height:g} m, standing={standing_px:g} px, seat-to-floor={seat_px:g} px; local same-depth approximation. Source={geometry["source_video"]}; frame={geometry.get("frame_time_s", "unspecified")} s. Perspective and landmark selection introduce unvalidated error.'
    return value, note


def chair_height_sensitivity(config, seat):
    fraction = config.get('chair_height_video', {}).get('sensitivity_fraction') if config.get('chair_height_m') is None else None
    if fraction is None or seat is None:
        return None, None, ''
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not np.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError('Chair-height sensitivity_fraction must lie between zero and one')
    return seat * (1 - fraction), seat * (1 + fraction), f'Chair-height sensitivity assumes +/-{100 * fraction:g}% video-estimation error; scenario bounds, not confidence limits or validated accuracy.'


def five_rise_power(duration, config):
    protocol = config.get('sts_protocol', {})
    if not protocol.get('reviewed') or protocol.get('fastest') is not True or protocol.get('arm_assistance') is not False:
        return None, 'Timing-based power requires confirmed fastest-possible five rises without arm assistance.'
    if duration is None or not np.isfinite(duration) or duration <= 0:
        return None, 'A complete continuous seated-start-to-fifth-standing duration is unavailable.'
    height = positive_measurement(config, 'body_height_m')
    seat, note = chair_height(config)
    if height is None or seat is None:
        return None, 'Measured body height and an eligible chair-height input are required. ' + note
    displacement = 0.5 * height - seat
    if displacement <= 0:
        return None, 'The estimated concentric displacement, 0.5*height-chair_height, is not positive.'
    relative = 0.9 * GRAVITY * displacement / (0.1 * duration)
    mass = positive_measurement(config, 'body_mass_kg')
    note += ' Mean concentric power uses 0.9 of body mass, 0.5*height-chair_height displacement and 0.1*five-rise time per concentric phase. These are population assumptions; this is not peak power or maximal strength.'
    low, high, sensitivity_note = chair_height_sensitivity(config, seat)
    relative_low = 0.9 * GRAVITY * (0.5 * height - high) / (0.1 * duration) if high is not None and high < 0.5 * height else None
    relative_high = 0.9 * GRAVITY * (0.5 * height - low) / (0.1 * duration) if low is not None and high < 0.5 * height else None
    return dict(relative_power=relative, power=relative * mass if mass is not None else None, chair_height_m=seat, relative_power_lower=relative_low, relative_power_upper=relative_high, power_lower=mass * relative_low if mass is not None and relative_low is not None else None, power_upper=mass * relative_high if mass is not None and relative_high is not None else None), note + ' ' + sensitivity_note


def video_five_rise_interval(clip, rises, config):
    reviewed = config.get('five_rise_interval', {})
    if reviewed.get('reviewed') and reviewed.get('rise_count') == 5:
        start, end = reviewed['start_s'], reviewed['end_s']
        if not clip['times'][0] <= start < end <= clip['times'][-1]:
            return None, 'Reviewed five-rise boundaries lie outside the source-video interval.'
        return dict(start_s=start, end_s=end, duration_s=end - start, reviewed=True, boundary_uncertainty_s=reviewed.get('boundary_uncertainty_s')), 'Reviewed video seated-start-to-fifth-standing interval and count. ' + reviewed.get('notes', '')
    if len(rises) != 5:
        return None, f'Expected exactly five complete candidate rises; detected {len(rises)}. Ambiguous repetitions require reviewed boundaries.'
    if not all(rise.get('posture_verified', False) for rise in rises):
        return None, 'Five height candidates lack bilateral seated-to-standing knee-posture corroboration; supply reviewed five-rise boundaries.'
    start, end = rises[0]['start_frame'], rises[4]['end_frame']
    times, ids = clip['times'][start:end + 1], clip['ids'][start:end + 1]
    names = ['nose', 'left_shoulder', 'right_shoulder']
    indexes = [clip['lookup'][name] for name in names if name in clip['lookup']]
    continuous = len(indexes) == len(names) and np.isfinite(clip['points'][start:end + 1, indexes]).all()
    continuous &= np.all(ids >= 0) and np.all(ids == ids[0]) and np.all(np.diff(times) <= 1.5 * np.median(np.diff(clip['times'])))
    if not continuous:
        return None, 'The five candidate rises do not share continuous visible pose/source-ID coverage.'
    return dict(start_s=float(times[0]), end_s=float(times[-1]), duration_s=float(times[-1] - times[0]), reviewed=False), 'First candidate rising onset to fifth standing extremum; endpoint review is needed before clinical interpretation.'


def video_rise_power(clip, rise, config):
    geometry = config.get('video_power', {})
    if not geometry.get('reviewed') or not geometry.get('sagittal_view') or not geometry.get('same_depth_approximation'):
        return None, 'Video power needs reviewed sagittal geometry and an explicit local same-depth approximation.'
    scale = positive_measurement(geometry, 'metres_per_pixel')
    if scale is None:
        height = positive_measurement(config, 'body_height_m')
        standing = positive_measurement(geometry, 'standing_height_px')
        scale = height / standing if height is not None and standing is not None else None
    up = np.asarray(geometry.get('up_direction_image', []), dtype=float)
    if scale is None or up.shape != (2,) or not np.isfinite(up).all() or np.linalg.norm(up) == 0:
        return None, 'Video power needs metre scaling and a finite nonzero image-up vector.'
    model = geometry.get('com_model')
    weights = {'left_hip': 0.5, 'right_hip': 0.5} if model == 'pelvis_proxy' else geometry.get('com_weights', {}) if model == 'weighted_landmarks' else {}
    if not weights or any(isinstance(weight, bool) or not isinstance(weight, (int, float)) or not np.isfinite(weight) or weight < 0 for weight in weights.values()) or not np.isclose(sum(weights.values()), 1):
        return None, 'Declare pelvis_proxy or reviewed weighted_landmarks CoM coefficients that are nonnegative and sum to one.'
    if model == 'weighted_landmarks' and not geometry.get('model_source'):
        return None, 'A weighted CoM approximation needs its model source.'
    weights = {name: weight for name, weight in weights.items() if weight > 0}
    if any(name not in clip['lookup'] for name in weights):
        return None, 'Required CoM-model landmarks are absent from this pose representation.'
    if not rise.get('reviewed'):
        return None, 'Video power needs reviewed seat-off and standing boundaries.'
    start, end, seat_off, standing = (rise[name] for name in ('start_s', 'end_s', 'seat_off_s', 'standing_s'))
    if not clip['times'][0] <= start <= seat_off < standing <= end <= clip['times'][-1]:
        return None, 'Reviewed rise/unsupported-phase boundaries are inconsistent or outside this source clip.'
    if seat_off - start < 0.2 or end - standing < 0.2:
        return None, 'Video derivatives need at least 0.2 s of context before seat-off and after standing.'
    selected = (clip['times'] >= start) & (clip['times'] <= end)
    times, ids = clip['times'][selected], clip['ids'][selected]
    indexes = [clip['lookup'][name] for name in weights]
    points = clip['points'][selected][:, indexes]
    if len(times) < 20 or not np.isfinite(points).all() or not np.all(ids >= 0) or not np.all(ids == ids[0]) or np.max(np.diff(times)) > 1.5 * np.median(np.diff(clip['times'])):
        return None, 'Video rise lacks continuous visible CoM landmarks, a stable source ID or enough context samples.'
    fs = 1 / np.median(np.diff(times))
    if fs <= 8:
        return None, 'Video sampling must retain the 4 Hz low-pass band.'
    up /= np.linalg.norm(up)
    basis = np.column_stack([[-up[1], up[0]], up])
    pixels = np.einsum('njd,j->nd', points, list(weights.values()))
    position = (pixels - pixels[0]) @ basis * scale
    regular = np.linspace(times[0], times[-1], round((times[-1] - times[0]) * fs) + 1)
    position = np.column_stack([np.interp(regular, times, position[:, axis]) for axis in range(2)])
    fs = (len(regular) - 1) / (regular[-1] - regular[0])
    position = sosfiltfilt(butter(4, 4, fs=fs, output='sos'), position, axis=0)
    velocity = np.gradient(position, regular, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, regular, axis=0, edge_order=2)
    relative = acceleration[:, 0] * velocity[:, 0] + (acceleration[:, 1] + GRAVITY) * velocity[:, 1]
    unsupported = (regular >= seat_off) & (regular <= standing)
    if np.count_nonzero(unsupported) < 3 or np.max(velocity[unsupported, 1]) <= 0 or np.diff(position[unsupported, 1]).sum() <= 0:
        return None, 'Reviewed unsupported interval does not contain a resolved upward rise.'
    mass = positive_measurement(config, 'body_mass_kg')
    peak = float(np.max(relative[unsupported]))
    if peak <= 0:
        return None, 'No positive power peak occurs during the reviewed unsupported rise.'
    return dict(times=regular, position=position, velocity=velocity, acceleration=acceleration, relative_power=relative, unsupported=unsupported, peak_velocity=float(np.max(velocity[unsupported, 1])), peak_relative_power=peak, peak_power=mass * peak if mass is not None else None, scale_m_px=scale, com_model=model), ''
