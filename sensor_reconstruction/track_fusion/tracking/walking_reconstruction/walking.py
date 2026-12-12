"""Estimate walking acceleration and foot landings from clock-checked camera tracks."""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from motion import FEET, INDEX, POSE_2D, POSE_3D, TRUNK, available_runs, integrated, interp, projection
from simulate_track_imu import gravity, sos_low
from shared.evaluation import band
from shared.inputs import landmarks
from shared.tracking import centers

TRACKERS = ('lk', 'cotracker', 'alltracker')
SITES = [*TRUNK, *FEET.values()]
AXES = np.eye(3)


def walking_basis(base):
    rot, _ = gravity(base['sensors']['6360']['values'])
    ahead = rot.as_matrix()[:, :, 0].copy()
    ahead[:, 2] = 0
    ahead /= np.linalg.norm(ahead, axis=1)[:, None].clip(.01)
    up = np.broadcast_to(AXES[2], ahead.shape)
    return np.stack([ahead, np.cross(up, ahead), up], axis=2)


def view_geometry(row, view, kin):
    t, xy = view['t'], view['xy']
    scale = row['height_m'] / row['mesh_height_m'] if np.isfinite(row['height_m'] * row['mesh_height_m']) else 1.
    joints = interp(t, kin['times'], kin['joints']) * scale
    fit = projection(xy, joints)
    if fit is None:
        return None
    axes, error = fit
    world = (joints[:, POSE_3D] - joints[:, [0]]) @ axes.T
    image = xy[:, POSE_2D] - landmarks(xy, [11, 12])[:, None]
    valid = np.isfinite(image).all(2)
    numerator = np.nansum(world * image, axis=(1, 2))
    denominator = np.sum(np.where(valid[:, :, None], world ** 2, 0.), axis=(1, 2))
    factors = numerator / denominator.clip(1e-6)
    good = (valid.sum(1) >= 5) & (factors > 20)
    if good.sum() < 6:
        return None
    typical = np.median(factors[good])
    factors = np.interp(t, t[good], factors[good]).clip(.40 * typical, 2.5 * typical)
    factors = gaussian_filter1d(factors, max(1., .22 * view['fs']))
    reader = cv2.VideoCapture(view['row'].source_video, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        center = .5 * np.array([reader.get(cv2.CAP_PROP_FRAME_WIDTH), reader.get(cv2.CAP_PROP_FRAME_HEIGHT)])
    finally:
        reader.release()
    if (center <= 0).any():
        raise OSError(view['row'].source_video)
    patches = np.stack([centers(frame)[0] for frame in xy])
    zoom = np.diff(np.log(factors), prepend=np.log(factors[0]))
    weight = (typical / 450.) ** 2 / (1 + 4 * error + 8 * view['row'].clock_uncertainty_s)
    return dict(axes=axes, factors=factors, zoom_motion=(patches - center) * zoom[:, None, None], stature_scale=scale, weight=weight)


def on_clock(t, values, target, fs, minimum):
    """Interpolate local gaps up to 0.17 s and preserve absent camera intervals."""
    good = np.flatnonzero(np.isfinite(values.reshape(len(t), -1)).all(1))
    output = np.full((len(target), *values.shape[1:]), np.nan)
    for span in np.split(good, np.flatnonzero(np.diff(good) > round(.17 * fs)) + 1):
        if len(span) < minimum:
            continue
        inside = (target >= t[span[0]]) & (target <= t[span[-1]])
        output[inside] = interp(target[inside], t[span], values[span])
    return output


def observations(views, kin, base, axes, tracker):
    t = base['video_t']
    system = {sid: np.zeros((len(t), 2, 2)) for sid in TRUNK}
    rhs = {sid: np.zeros((len(t), 2)) for sid in TRUNK}
    acceleration_rhs = {sid: np.zeros((len(t), 2)) for sid in TRUNK}
    speeds = {side: np.zeros(len(t)) for side in FEET}
    weights = {side: np.zeros(len(t)) for side in FEET}
    for view in views:
        model = view['geometry']
        vt, fs = view['t'], view['fs']
        delta = view[tracker]
        for side, sid in FEET.items():
            speed = np.linalg.norm(delta[:, INDEX[sid]], axis=1) * fs / max(1., view['row'].height_px)
            signal = on_clock(vt, speed, t, fs, 6)
            ok = np.isfinite(signal)
            w = (max(1., view['row'].height_px) / 500.) / (1 + 10 * view['row'].clock_uncertainty_s)
            weights[side][ok] += w
            speeds[side][ok] += w * signal[ok]
        if model is None:
            continue
        cam = model['axes']
        design = cam @ axes[:, :, 1:]
        for sid in TRUNK:
            index = INDEX[sid]
            pos = interp(vt, kin['times'], kin[sid + '_position']) * model['stature_scale']
            expected = np.diff(pos @ cam.T, axis=0, prepend=(pos @ cam.T)[:1])
            measured = (delta[:, index] - model['zoom_motion'][:, index]) / model['factors'][:, None]
            residual = integrated(measured - expected, fs, 4., .40)
            # Differentiate each continuous view before fusing it. A camera entering
            # or leaving the field of view otherwise produces a false acceleration.
            for span in available_runs(np.isfinite(residual).all(1)):
                if span.stop - span.start < 1.1 * fs:
                    continue
                times = vt[span]
                ok = (t >= times[0]) & (t <= times[-1])
                if not ok.any():
                    continue
                loc = residual[span]
                acceleration = band(np.gradient(np.gradient(loc, times, axis=0), times, axis=0), fs, .55, 3.6)
                baseline_acc = np.gradient(np.gradient(pos[span] @ cam.T, times, axis=0), times, axis=0)
                predicted_rms = np.sqrt(np.mean(band(baseline_acc, fs, .55, 3.6) ** 2))
                residual_rms = np.sqrt(np.mean(acceleration ** 2))
                reliability = min(1., (predicted_rms + .15) / (residual_rms + .15)) ** 2
                distance = np.minimum(t[ok] - times[0], times[-1] - t[ok])
                w = model['weight'] * reliability * np.clip(distance / .35, 0., 1.) ** 2
                a = design[ok]
                system[sid][ok] += w[:, None, None] * (a.transpose(0, 2, 1) @ a)
                rhs[sid][ok] += w[:, None] * np.einsum('nij,ni->nj', a, interp(t[ok], times, loc))
                acceleration_rhs[sid][ok] += w[:, None] * np.einsum('nij,ni->nj', a, interp(t[ok], times, acceleration))
    corrections = {}
    for sid in TRUNK:
        observed = system[sid].trace(axis1=1, axis2=2) > .01
        normal = system[sid] + .12 * np.eye(2)
        displacement = np.linalg.solve(normal, rhs[sid][..., None])[..., 0]
        acceleration = np.linalg.solve(normal, acceleration_rhs[sid][..., None])[..., 0]
        world = np.einsum('nij,nj->ni', axes[:, :, 1:], displacement)
        accel = np.einsum('nij,nj->ni', axes[:, :, 1:], acceleration)
        corrections[sid] = (world, accel, observed)
    signals = {side: np.divide(speeds[side], w, out=np.full(len(t), np.nan), where=w > 0) for side, w in weights.items()}
    return corrections, signals


def foot_landings(t, signals, fs, level):
    events = {}
    for side, signal in signals.items():
        times = []
        for span in available_runs(np.isfinite(signal)):
            if span.stop - span.start < .8 * fs:
                continue
            speed = gaussian_filter1d(signal[span], .040 * fs)
            floor, upper = np.quantile(speed, [.15, .85])
            peaks, _ = find_peaks(speed, distance=round(.48 * fs), prominence=max(.06, .32 * (upper - floor)))
            for peak in peaks:
                limit = min(len(speed), peak + round(.45 * fs) + 1)
                minimum = peak + np.argmin(speed[peak:limit])
                threshold = speed[minimum] + level * (speed[peak] - speed[minimum])
                below = np.flatnonzero(speed[peak + 1:minimum + 1] <= threshold)
                if not len(below) or speed[peak] - speed[minimum] < max(.05, .18 * (upper - floor)):
                    continue
                k = peak + 1 + below[0]
                frac = (threshold - speed[k]) / max(1e-9, speed[k - 1] - speed[k])
                times.append(t[span.start + k] - frac / fs)
        events[side] = np.array(times)
    return events


def match(reference, estimated, tolerance=.15):
    distance = np.abs(reference[:, None] - estimated)
    # Prioritize the count within tolerance, then minimize the absolute time error.
    invalid = (max(distance.shape) + 1) * tolerance
    i, j = linear_sum_assignment(np.where(distance <= tolerance, distance, invalid))
    ok = distance[i, j] <= tolerance
    return i[ok], j[ok]


def sensor_parts(base, axes, corrections):
    result = {}
    for sid in TRUNK:
        values = base['sensors'][sid]['values']
        rot, g = gravity(values)
        world = rot.apply(values['Accelerometer'] - g)
        slow = sos_low(world, base['fs'], 3.6)
        directions = axes.transpose(0, 2, 1)
        components = np.einsum('nij,nj->ni', directions, slow)
        correction = np.einsum('nij,nj->ni', directions, corrections[sid][1])
        tracked = components.copy()
        tracked[:, 1:] += correction[:, 1:]
        result[sid] = dict(gravity=g, rotated=rot, axes=axes, control=components, tracks=tracked)
    return result


def accelerations(parts, method, gains):
    result = {}
    for sid, p in parts.items():
        source = p['control'] if method == 'control' else p['tracks']
        weights = np.array(gains[sid]).copy()
        if method == 'tracks':
            weights[0] = 1.
        world = np.einsum('nij,nj->ni', p['axes'], source * weights)
        result[sid] = dict(Accelerometer=p['gravity'] + p['rotated'].inv().apply(world))
    return result
