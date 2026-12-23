"""Convert camera tracks into candidate sensor motion on the frozen native clock."""

from study_paths import REPOSITORY

TRACK_FUSION_CODE = REPOSITORY / "sensor_reconstruction/track_fusion"

from pathlib import Path
import sys

import numpy as np
from scipy.fft import dst, idst
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from shared.evaluation import GRAVITY, band
from shared.inputs import ARCHIVE, PARTS, landmarks, torso_size

sys.path.insert(0, str(TRACK_FUSION_CODE / 'validation/landmark_tracking'))
from standing import ground_axes

SENSORS = list(PARTS)
TRUNK = ['6360', '7490', '7507']
THIGHS = ['6306', '6307']
FEET = {'left': '7469', 'right': '7452'}
INDEX = {sensor: i for i, sensor in enumerate(SENSORS)}
POSE_2D = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
POSE_3D = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
TORSO_TRACKS = ARCHIVE / 'Results/GVHMR_WIMUSim_enhancement/runs/step1/tracks'
ALL_TRACKS = ARCHIVE / 'Results/alltracker_full/tracks'


def interp(target, times, values):
    shape = values.shape
    cols = values.reshape(len(values), -1).T
    return np.column_stack([np.interp(target, times, x) for x in cols]).reshape(len(target), *shape[1:])


def available_runs(good):
    d = np.flatnonzero(np.diff(np.r_[False, good, False]))
    return [slice(a, b) for a, b in zip(d[::2], d[1::2])]


def integrated(delta, fs, cutoff, lower=.1):
    valid = np.isfinite(delta).all(1)
    good = np.flatnonzero(valid)
    output = np.full_like(delta, np.nan, dtype=float)
    if len(good) < fs:
        return output
    for indices in np.split(good, np.flatnonzero(np.diff(good) > round(.18 * fs)) + 1):
        if len(indices) < max(fs, 20):
            continue
        take = np.arange(indices[0], indices[-1] + 1)
        motion = np.cumsum(interp(take, indices, delta[indices]), axis=0)
        output[take] = band(motion, fs, lower, cutoff)
    return output


def spectral_fuse(signals, weights, fs):
    signal = np.asarray(signals)
    weights = np.asarray(weights) / max(weights)
    raw = np.fft.rfft(signal, axis=1)
    f = np.fft.rfftfreq(signal.shape[1], 1 / fs)
    fused = np.zeros_like(raw[0])
    for lo, hi in [(0., .5), (.5, 1.), (1., 1.5), (1.5, 2.), (2., fs / 2 + 1)]:
        mask = (f >= lo) & (f < hi)
        if not mask.any() or lo >= 2:
            continue
        x = raw[:, mask]
        products = np.real(np.einsum('ifd,jfd->ij', x, x.conj()))
        norm = np.sqrt(np.maximum(products.diagonal(), 1e-14))
        correlations = (products / (norm[:, None] * norm[None, :])).clip(-1., 1.)
        if len(x) > 1:
            np.fill_diagonal(correlations, np.nan)
            support = np.maximum(0., np.nanmean(correlations, axis=1))
        else:
            support = np.ones(1) if hi <= 1 else np.zeros(1)
        camera_weights = weights * (.15 + .85 * support)
        retain = np.average(support, weights=camera_weights)
        if hi <= 1:
            retain = .38 + .62 * retain
        fused[mask] = retain * np.average(x, axis=0, weights=camera_weights)
    return np.fft.irfft(fused, n=signal.shape[1], axis=0)


def projection(xy, joints):
    world = joints[:, POSE_3D]
    image = xy[:, POSE_2D]
    pelvis = world[:, [6, 7]].mean(1)
    center = landmarks(image, [6, 7])
    w = world - pelvis[:, None]
    u = image - center[:, None]
    good = np.isfinite(u).all(2) & np.isfinite(w).all(2)
    if good.sum() < 60:
        return None
    chosen = np.arange(len(world)) % 3 != 1
    train, test = good & chosen[:, None], good & ~chosen[:, None]
    if test.sum() < 15:
        return None
    a, b = w[train], u[train]
    fit = np.linalg.lstsq(a, b, rcond=None)[0]
    for _ in range(3):
        diff = np.linalg.norm(a @ fit - b, axis=1)
        weights = np.sqrt(np.minimum(1., (1.5 * np.median(diff) + 1.) / (diff + 1.)))
        fit = np.linalg.lstsq(a * weights[:, None], b * weights[:, None], rcond=None)[0]
    err = np.median(np.linalg.norm(w[test] @ fit - u[test], axis=1))
    span = np.nanmedian(torso_size(xy))
    basis, _, forward = np.linalg.svd(fit.T, full_matrices=False)
    if not np.isfinite(span) or err > .42 * span or np.linalg.cond(fit) > 6:
        return None
    return basis @ forward, err / span


def standing_inputs(row, views, native, kinematics):
    height = row['height_m'] if np.isfinite(row['height_m']) else 1.6
    ratio = height / row['mesh_height_m'] if np.isfinite(row['mesh_height_m']) else 1.
    reference = {sid: kinematics[sid + '_position'][:, 2] for sid in SENSORS}
    floor = np.median(np.minimum(reference[FEET['left']], reference[FEET['right']]))
    levers = {sid: max(.16, (np.median(x) - floor) * ratio) for sid, x in reference.items()}
    gathered = {sid: [] for sid in SENSORS}
    archived = {tracker: [] for tracker in ['lk', 'cotracker', 'alltracker']}
    for view in views:
        v = view['row']
        t, xy, fs = view['t'], view['xy'], view['fs']
        try:
            axes = ground_axes(xy, np.isfinite(xy).all(2)) * (1.6 / height)
        except (ValueError, np.linalg.LinAlgError):
            continue
        weight = max(1., v.height_px) ** 2 / (1 + 5 * v.clock_uncertainty_s)
        inverse = np.linalg.inv(axes.T)
        shift = view['shifts']
        for sid, i in INDEX.items():
            move = integrated(shift[:, i], fs, 2)
            good = np.isfinite(move).all(1)
            if good.mean() < .83 or good.sum() < 4 * fs:
                continue
            relative = np.interp(native, t[good], move[good, 0]), np.interp(native, t[good], move[good, 1])
            gathered[sid].append((weight, np.column_stack(relative) @ inverse))
        key = f"{row['subject']}_sway_{row['condition']}_{v.camera}"
        for tracker in archived:
            path = (ALL_TRACKS if tracker == 'alltracker' else TORSO_TRACKS) / tracker / key / 'tracks.npz'
            if not path.is_file():
                continue
            with np.load(path) as data:
                t_old = data['camera_times'] + v.camera_offset_s
                p = data['displacement_px'][:, 1]
            good = np.isfinite(p).all(1)
            if good.mean() < .90 or good.sum() < 4 * fs:
                continue
            filled = interp(t_old, t_old[good], p[good])
            # Subtract the measured background displacement before estimating slow sway.
            bg = integrated(view['background'], fs, 2)
            bg_good = np.isfinite(bg).all(1)
            if bg_good.any():
                filled -= interp(t_old, t[bg_good], bg[bg_good])
            filtered = band(filled, fs, .1, 2.) @ inverse
            archived[tracker].append((weight, interp(native, t_old, filtered)))
    fs = 1 / np.median(np.diff(native))

    def combine(items):
        return spectral_fuse([m for _, m in items], [w for w, _ in items], fs) if items else None

    patch = {sid: combine(items) for sid, items in gathered.items()}
    trackers = {tracker: combine(items) for tracker, items in archived.items()}
    if trackers['lk'] is None:
        trackers['lk'] = patch['6360']
    controls = {}
    if archived['lk']:
        controls['one_camera'] = max(archived['lk'], key=lambda pair: pair[0])[1]
        controls['equal_weights'] = spectral_fuse([m for _, m in archived['lk']], np.ones(len(archived['lk'])), fs)
        controls['nominal_height'] = trackers['lk'] * (1.6 / height)
    return patch, trackers, levers, controls


def contact_candidates(t, flow, view_xy, side, fs):
    sid = FEET[side]
    i = INDEX[sid]
    joints = [19, 17, 18] if side == 'left' else [22, 20, 21]
    y = view_xy[:, joints, 1]
    valid = np.isfinite(y).sum(1) >= 2
    good = valid & np.isfinite(flow[:, i]).all(1)
    results = []
    for sl in available_runs(good):
        if sl.stop - sl.start < 2 * fs:
            continue
        speed = gaussian_filter1d(np.linalg.norm(flow[sl, i], axis=1), 1.0)
        floorward = gaussian_filter1d(np.nanmedian(y[sl], axis=1), 1.1)
        step_min = .55 * fs
        peaks, _ = find_peaks(-speed, distance=step_min, prominence=max(.22, np.quantile(speed, .55) * .21))
        for j in peaks:
            if floorward[j] < np.quantile(floorward[max(0, j - 12):j + 13], .45):
                continue
            slope = speed[j - 1:j + 2]
            correction = .5 * (slope[0] - slope[2]) / max(1e-8, slope[0] - 2 * slope[1] + slope[2])
            results.append(t[sl.start + j] + np.clip(correction, -.5, .5) / fs)
    return np.array(results)


def motion_inputs(row, views, native, kinematics, rotation):
    t3 = kinematics['times']
    height_scale = row['height_m'] / row['mesh_height_m'] if np.isfinite(row['height_m']) and np.isfinite(row['mesh_height_m']) else 1.
    sid_list = TRUNK + THIGHS if row['task'] in ['sit_to_stand', 'tug'] else TRUNK
    models = []
    contacts = {side: [] for side in FEET}
    rise = None
    for view in views:
        v = view['row']
        t, xy, fs, shift = view['t'], view['xy'], view['fs'], view['shifts']
        if row['task'] == 'walk':
            for side in contacts:
                contact = contact_candidates(t, shift, xy, side, fs)
                if len(contact):
                    contacts[side].append((v.camera == row['camera'], len(contact), contact))
        joints = interp(t, t3, kinematics['joints']) * height_scale
        fit = projection(xy, joints)
        if fit is None:
            continue
        basis, error = fit
        line = np.cross(*basis)
        direction = rotation['6360'].as_matrix()[:, :, 0]
        side = np.median(np.abs(direction @ line))
        weight = (max(v.height_px, 1) / 500.) ** 2 / (1 + 3 * error + 5 * v.clock_uncertainty_s)
        models.append((view, basis, error, side, weight))
    if row['task'] == 'sit_to_stand' and models:
        models = [min(models, key=lambda m: (m[3] + m[2]) / (m[0]['row'].torso_fraction + .2))]
    if row['task'] == 'sit_to_stand' and models:
        view, basis, _, _, _ = models[0]
        vertical = basis[:, 2]
        hip = landmarks(view['xy'], [11, 12])
        good = np.isfinite(hip).all(1)
        if good.mean() > .8 and np.linalg.norm(vertical) > .55:
            pixel_height = interp(view['t'], view['t'][good], hip[good]) @ vertical
            smooth = gaussian_filter1d(pixel_height, .18 * view['fs'])
            peaks, props = find_peaks(smooth, distance=.75 * view['fs'], prominence=.18 * np.ptp(smooth))
            order = np.argsort(props['prominences'])[-5:]
            rise = np.sort(view['t'][peaks[order]])
    position = {}
    for sid in sid_list:
        i = INDEX[sid]
        left = np.zeros((len(native), 3, 3))
        right = np.zeros((len(native), 3))
        for view, basis, error, side, weight in models:
            v = view['row']
            t, fs = view['t'], view['fs']
            scale = (.30 * v.height_px) / (.30 * (row['height_m'] if np.isfinite(row['height_m']) else 1.6))
            span = torso_size(view['xy'])
            good = np.isfinite(span)
            relative_scale = np.ones(len(t))
            if good.mean() > .3:
                filled = np.interp(t, t[good], span[good])
                relative_scale = np.clip(gaussian_filter1d(filled / np.median(span[good]), fs / 2), .55, 1.8)
            shift = view['shifts'][:, i] / (scale * relative_scale[:, None])
            position_3d = interp(t, t3, kinematics[sid + '_position']) * height_scale
            base_projected = position_3d @ basis.T
            predicted_shift = np.vstack([np.zeros((1, 2)), np.diff(base_projected, axis=0)])
            residual = integrated(shift - predicted_shift, fs, 3.8, .45 if row['task'] != 'sit_to_stand' else 1.)
            for sl in available_runs(np.isfinite(residual).all(1)):
                inside = (native >= t[sl.start] + .12) & (native <= t[sl.stop - 1] - .12)
                if not inside.any():
                    continue
                xy = interp(native[inside], t[sl], residual[sl])
                edge = np.minimum(native[inside] - t[sl.start], t[sl.stop - 1] - native[inside])
                w = weight * np.clip((edge - .12) / .3, 0, 1)
                left[inside] += w[:, None, None] * (basis.T @ basis)
                right[inside] += w[:, None] * (xy @ basis)
        damping = .15
        residual = np.linalg.solve(left + damping * np.eye(3), right[..., None])[..., 0]
        measured = np.trace(left, axis1=1, axis2=2) > .15
        position[sid] = (residual, measured)
    events = {side: max(items, key=lambda x: (x[0], x[1]))[2] if items else np.empty(0) for side, items in contacts.items()}
    diagnostics = [dict(camera=v['row'].camera, projection_error=e, side_score=s, weight=w) for v, _, e, s, w in models]
    return position, events, rise, diagnostics


# The four bands span the same 2 Hz passband as the tracking noise model.
SWAY_EDGES = np.array([0.1, 0.5, 1.0, 1.5, 2.0])
SWAY_CENTERS = (SWAY_EDGES[1:] + SWAY_EDGES[:-1]) / 2


def sway_motion(displacement, dt, gain):
    """Filter horizontal metres before differentiating, with odd end reflection.

    Interpolate development-set amplitude corrections in frequency. The
    cosine taper removes the interpolation and view-switching noise that
    a second difference would otherwise magnify above the tracker band.
    """
    n = len(displacement)
    # Remove the line through the endpoints before the sine transform.
    # The reflected path then has continuous position and velocity.
    trend = np.linspace(displacement[0], displacement[-1], n)
    hz = np.arange(1, n - 1) / (2 * (n - 1) * np.median(dt))
    gain = np.broadcast_to(gain, SWAY_CENTERS.shape)
    weights = np.interp(hz, SWAY_CENTERS, gain)
    taper = np.clip((hz - SWAY_CENTERS[-1]) / (SWAY_EDGES[-1] - SWAY_CENTERS[-1]), 0, 1)
    weights *= 0.5 * (1 + np.cos(np.pi * taper))
    spectrum = dst((displacement - trend)[1:-1], type=1, axis=0)
    result = trend * gain[0]
    result[1:-1] += idst(spectrum * weights[:, None], type=1, axis=0)
    return result


def pendulum_values(mean, xy, height, dt):
    """Ankle-pivot motion in upright forward, left, up axes. Rotations map local to world."""
    # Keep the static sensor mount separate from the upright heading.
    forward = mean.apply([1., 0., 0.])
    heading = Rotation.from_euler('z', np.arctan2(forward[1], forward[0]))
    # Up crossed with displacement. A positive left lean rotates about -forward.
    axes = np.column_stack((-xy[:, 1], xy[:, 0], np.zeros(len(xy)))) / height
    lean = Rotation.from_rotvec(axes)
    rot = heading * lean * heading.inv() * mean
    # Use the same rotation for the lever trajectory (including vertical
    # motion) and the angular rates. Differentiate on the native clock.
    position = lean.apply([0., 0., height])
    t = np.r_[0., np.cumsum(dt)]
    velocity = np.gradient(position, t, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, t, axis=0, edge_order=2)
    force = rot.inv().apply(heading.apply(acceleration) + GRAVITY)
    return kinematics_values(rot, force, dt)


def standing_values(base, displacement, height, dt, gain, foot=False):
    n = len(base['Accelerometer'])
    q = Rotation.from_quat(base['Orientation'][:, [1, 2, 3, 0]])
    mean = q.mean()
    if foot:
        rot = Rotation.from_quat(np.repeat(mean.as_quat()[None], n, axis=0))
        force = rot.inv().apply(np.tile(GRAVITY, (n, 1)))
        return kinematics_values(rot, force, dt)
    xy = sway_motion(displacement, dt, gain)
    return pendulum_values(mean, xy, height, dt)


def kinematics_values(rot, acceleration, dt):
    rates = (rot[:-1].inv() * rot[1:]).as_rotvec() / dt[:, None]
    gyro = np.vstack([rates[0], .5 * (rates[:-1] + rates[1:]), rates[-1]])
    euler = rot.as_euler('ZYX', degrees=True)
    yaw, pitch, roll = euler.T
    tilt = np.degrees(np.arccos(np.clip(rot.as_matrix()[:, 2, 2], -1, 1)))
    angles = np.column_stack([pitch, -roll, np.degrees(np.unwrap(np.radians(yaw - yaw[0]))), tilt])
    return dict(Accelerometer=acceleration, Gyroscope=gyro, Angles=angles, Orientation=rot.as_quat()[:, [3, 0, 1, 2]])


def smooth_position(position, observed, dt):
    # Constant-acceleration Kalman filter and Rauch–Tung–Striebel backward pass.
    n = len(position)
    transition = np.array([[1., dt, .5 * dt ** 2], [0., 1., dt], [0., 0., 1.]])
    process = np.outer([dt ** 3 / 6, dt ** 2 / 2, dt], [dt ** 3 / 6, dt ** 2 / 2, dt]) * 1800
    states = np.zeros((n, 3, 3))
    cov = np.zeros((n, 3, 3))
    x = np.vstack([position[0], np.zeros((2, 3))])
    p = np.diag([.003, .1, 3.])
    for i in range(n):
        x = transition @ x
        p = transition @ p @ transition.T + process
        error = .001 ** 2 if observed[i] else .004 ** 2
        gain = p[:, 0] / (p[0, 0] + error)
        x = x + gain[:, None] * (position[i] - x[0])
        p = p - np.outer(gain, p[0])
        states[i], cov[i] = x, p
    for i in range(n - 2, -1, -1):
        predicted = transition @ cov[i] @ transition.T + process
        gain = np.linalg.solve(predicted, transition @ cov[i]).T
        states[i] += gain @ (states[i + 1] - transition @ states[i])
    return states[:, 2]


def acceleration_variants(row, base, kinematics, views, native, fs):
    rotations = {k: Rotation.from_quat(s['values']['Orientation'][:, [1, 2, 3, 0]]) for k, s in base['sensors'].items()}
    if row['task'] == 'sway':
        return standing_inputs(row, views, native, kinematics), {}, None, []
    return motion_inputs(row, views, native, kinematics, rotations)
