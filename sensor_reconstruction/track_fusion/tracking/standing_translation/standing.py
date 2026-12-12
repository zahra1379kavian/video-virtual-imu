"""Learn standing camera weights and convert pelvis displacement to lumbar IMU values."""

from study_paths import REPOSITORY

TRACK_FUSION_CODE = REPOSITORY / "sensor_reconstruction/track_fusion"

from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import detrend

from shared.evaluation import band, rms
from shared.inputs import ARCHIVE, PARTS

sys.path.insert(0, str(TRACK_FUSION_CODE / 'validation/landmark_tracking'))
from standing import BODY_HEIGHT_M, GRAVITY, filtered_track, ground_axes

TRACKERS = ('lk', 'cotracker', 'alltracker')
TRACKS = ARCHIVE / 'Results/GVHMR_WIMUSim_enhancement/runs/step1/tracks'
SWEEP = ARCHIVE / 'Evaluation/visualization/step1/step2'
ALL_TRACKS = ARCHIVE / 'Results/alltracker_full/tracks/alltracker'
SENSOR = '6360'
LUMBAR_PATCH = list(PARTS).index(SENSOR)
NOMINAL_LEVER = .9
BANDS = ((.1, .5), (.5, 1.), (1., 2.))
BAND_CENTERS = np.mean(BANDS, axis=1)
METHODS = {'candidate': 'lk', 'equal_weights': 'lk', 'one_camera': 'lk', 'nominal_height': 'lk', 'lk_matched': 'lk_matched', 'cotracker': 'cotracker', 'alltracker': 'alltracker'}


def heights(row, times):
    with np.load(Path(row['clip']) / 'simulation/kinematics.npz') as kin:
        select = (kin['times'] >= times[0]) & (kin['times'] <= times[-1])
        ankle = kin['joints'][select][:, [7, 8], 2].mean(axis=1)
        lever = np.median(kin[f'{SENSOR}_position'][select, 2] - ankle)
    mesh, recorded = row['mesh_height_m'], row['height_m']
    height = recorded if np.isfinite(recorded) else mesh
    if not np.isfinite(height) or not np.isfinite(mesh) or min(mesh, height, lever) <= 0:
        raise ValueError(f"Invalid stature or lumbar-to-ankle height for {row['clip_id']}")
    source = 'recorded' if np.isfinite(recorded) else 'canonical_mesh'
    return height, height * lever / mesh, source


def interpolate(target, times, values):
    return np.column_stack([np.interp(target, times, x) for x in values.T])


def integrate(times, delta, max_gap=.12):
    good = np.isfinite(delta).all(axis=1)
    if good.mean() < .90 or np.diff(times[good]).max(initial=0.) > max_gap + 1e-8:
        raise ValueError('Insufficient continuous optical-flow increments')
    return np.cumsum(interpolate(times, times[good], delta[good]), axis=0)


def archived_track(view, tracker):
    folder = TRACKS / tracker / view.view_id
    short = SWEEP / 'short_tracks' / tracker / view.view_id
    if tracker == 'alltracker':
        folder = ALL_TRACKS / view.view_id
    elif (short / 'summary.json').is_file():
        folder = short
    receipt_path = folder / 'summary.json'
    if not receipt_path.is_file():
        raise ValueError('No archived tracking receipt')
    receipt = json.loads(receipt_path.read_text())
    if receipt['status'] != 'completed':
        raise ValueError(receipt['status'])
    identity = receipt['identity']
    if receipt['view_id'] != view.view_id or receipt['tracker'] != tracker or identity['video_sha256'] != view.video_sha256 or identity['pose_sha256'] != view.pose_sha256:
        raise RuntimeError(f'Tracking receipt disagrees with the manifest for {view.view_id}')
    with np.load(folder / 'tracks.npz') as data:
        times = data['times']
        np.testing.assert_allclose(times, data['camera_times'] + view.camera_offset_s, atol=1e-6, rtol=0)
        return times, data['xy'], data['usable'], data['displacement_px'][:, 1]


def prepare_view(view, background, tracker, native, height):
    t = background['t']
    shake = integrate(t, background['background'])
    if tracker == 'stage_0_lk':
        times, xy = t, background['xy']
        usable = np.isfinite(xy).all(axis=2)
        pixels = integrate(t, background['delta'][:, LUMBAR_PATCH, :2], max_gap=.20) - shake
    else:
        times, xy, usable, pixels = archived_track(view, tracker)
        if native[0] < t[0] or native[-1] > t[-1]:
            raise ValueError('Background tracks do not cover the comparison interval')
        pixels = pixels - interpolate(times, t, shake)
    dt = np.diff(times)
    if len(dt) < 32 or dt.min() <= 0 or dt.max() > .12 + 1e-8 or native[0] < times[0] or native[-1] > times[-1]:
        raise ValueError('Track does not cover the fixed comparison interval')
    axes = ground_axes(xy, usable) * (BODY_HEIGHT_M / height)
    grid = np.linspace(times[0], times[-1], round((times[-1] - times[0]) / np.median(dt)) + 1)
    displacement = np.linalg.solve(axes, filtered_track(times, pixels, grid, 6.).T).T
    resolution = background['row'].height_px
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError('No image stature for camera weight')
    return interpolate(native, grid, displacement), resolution


def camera_agreement(tracks, fs):
    filtered = {camera: [band(motion, fs, *limits) for limits in BANDS] for camera, (motion, _) in tracks.items()}
    pairs = []
    for a, b in combinations(filtered, 2):
        x, y = np.asarray(filtered[a]), np.asarray(filtered[b])
        norm = np.sqrt(np.sum(x ** 2, axis=1) * np.sum(y ** 2, axis=1))
        signed = np.divide(np.sum(x * y, axis=1), norm, out=np.zeros_like(norm), where=norm > 1e-12)
        pairs.append((a, b, np.clip(signed, -1., 1.)))
    return pairs


def learn_curve(training, tracker):
    # Take one median per participant before pooling cameras and conditions.
    global_scores, camera_scores = [], {}
    for clips in training.values():
        pairs = [pair for clip in clips for pair in clip['pairs'][tracker]]
        if not pairs:
            continue
        global_scores.append(np.median([value for _, _, value in pairs], axis=0))
        for camera in {cam for a, b, _ in pairs for cam in (a, b)}:
            camera_scores.setdefault(camera, []).append(np.median([value for a, b, value in pairs if camera in (a, b)], axis=0))
    if not global_scores:
        raise ValueError(f'No multi-camera agreement training pairs for {tracker}')
    retain = np.clip(np.median(global_scores, axis=0), 0., 1.)
    support = {camera: np.clip(np.median(scores, axis=0), 0., 1.) for camera, scores in camera_scores.items()}
    return retain, support


def spectrum(tracks, fs):
    cameras = list(tracks)
    motions = np.asarray([tracks[camera][0] for camera in cameras])
    resolution = np.asarray([tracks[camera][1] for camera in cameras])
    n = motions.shape[1]
    pad = min(n - 1, round(4 * fs))
    padded = np.pad(detrend(motions, axis=1), ((0, 0), (pad, pad), (0, 0)), mode='reflect')
    freqs = np.fft.rfftfreq(n + 2 * pad, 1 / fs)
    keep = freqs < BANDS[-1][1]
    raw = np.fft.rfft(padded, axis=1)[:, keep]
    return cameras, resolution, n, pad, freqs[keep], raw


def fuse(data, curve, method):
    cameras, resolution, n, pad, f, raw = data
    retain, support = curve
    knots = [0., *BAND_CENTERS, BANDS[-1][1]]
    attenuation = np.column_stack([np.interp(f, knots, [0., *axis, 0.]) for axis in retain.T])
    if method == 'one_camera':
        combined = raw[resolution.argmax()]
    elif method == 'equal_weights':
        combined = raw.mean(axis=0)
    else:
        reliability = [support.get(camera, retain) for camera in cameras]
        confidence = np.asarray([np.column_stack([np.interp(f, BAND_CENTERS, axis) for axis in scores.T]) for scores in reliability])
        weights = resolution[:, None, None] ** 2 * (.1 + .9 * confidence)
        combined = (raw * weights).sum(axis=0) / weights.sum(axis=0)
    fused = combined * attenuation
    second = fused * (-(2 * np.pi * f) ** 2)[:, None]
    displacement, acceleration = np.fft.irfft(np.stack([fused, second]), n=n + 2 * pad, axis=1)[:, pad:pad + n]
    return displacement, acceleration


def predict(clip, method, curve):
    data = clip['spectra'].get(METHODS[method])
    if data is None:
        return None
    displacement, acceleration = fuse(data, curve, method)
    lever = clip['lever_m']
    if method == 'nominal_height':
        scale = BODY_HEIGHT_M / clip['height_m']
        displacement *= scale
        acceleration *= scale
        lever = NOMINAL_LEVER
    return np.column_stack([displacement, displacement / lever, acceleration])


def acceleration_rms(clip, motion, sway_signals):
    # The frozen horizontal metric is linear in signal scale on fixed standing windows.
    horizontal = motion[:, 4:] + GRAVITY * motion[:, 2:4]
    acc = np.column_stack([horizontal, np.full(len(horizontal), GRAVITY)])
    return np.mean([rms(sway_signals(acc[sl], clip['fs'])['acceleration']) for sl in clip['windows']])


def fit_fold(held, people, sway_signals):
    training = {subject: clips for subject, clips in people.items() if subject != held}
    curves = {tracker: learn_curve(training, tracker) for tracker in dict.fromkeys(METHODS.values())}
    gains = {}
    for method, tracker in METHODS.items():
        sums = []
        for clips in training.values():
            pairs = []
            for clip in clips:
                motion = predict(clip, method, curves[tracker])
                if motion is not None and clip['windows']:
                    pairs.append([acceleration_rms(clip, motion, sway_signals), clip['real_rms']])
            if pairs:
                predicted, target = np.asarray(pairs).T
                sums.append([np.mean(predicted * target), np.mean(predicted ** 2)])
        numerator, denominator = np.sum(sums, axis=0)
        gains[method] = max(0., float(numerator / denominator))
    return curves, gains
