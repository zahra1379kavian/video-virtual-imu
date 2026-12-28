"""Quiet-stance gate and the track-based sway signal used inside it. No task label, no worn data.

Why: Stage A corrected positions and kept the body model's orientation (05_simulation/build.py, delta_imu).
In quiet stance the accelerometer's sway signal is mostly gravity seen through the lean of the body:
for a site at height h that moves horizontally by D, f = D'' - (g / h) D (lib/sway.py). At 0.3 Hz the
gravity term is 2.8 times the translation term for h = 1 m. The body model's lean carries noise of the same
size as the whole signal, so a position-only correction cannot recover it.

Gate (computed from the body model of any video):
  upright   lumbar higher than UPRIGHT x body height above the lower foot
  planted   both feet slower than SPEED (1 Hz low-pass of the body model's site speed)
  still     lumbar slower than SPEED
  sustained for at least HOLD seconds (0.1 Hz, the lowest sway frequency, needs about 10 s)
Inside a gated stretch the three trunk sensors take the inverted-pendulum signal from the tracked
displacement of that stretch (gravity and translation terms, no fitted gain); elsewhere the input signal is
kept. The gyroscope and all limb sensors are never changed. The constants are physical choices made before
scoring: quiet-stance sway speed is centimetres per second, walking and rising are tenths of a metre per second.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

import sway
import tat
import tracks
import vimu

UPRIGHT, SPEED, HOLD, RAMP = 0.45, 0.05, 10.0, 0.5
BAND = (0.1, 6.0)
TRUNK = (0, 1, 2)
FEET = (7, 8)


def lowpass(x, fs, hz=1.0):
    return sosfiltfilt(butter(2, hz, fs=fs, output='sos'), x, axis=0)


def body_height(row):
    """Measured height where the study has it, else the body model's own height (two people lack the measurement)."""
    return float(row['height_m']) if np.isfinite(row['height_m']) else float(row['mesh_height_m'])


def gate(clip, height_m):
    """q (T,) in [0, 1] and the list of gated stretches (sample slices)."""
    fs = float(clip['fs'])
    pos = clip['body_pos'].astype(float)                       # (15, T, 3)
    T = pos.shape[1]
    if T < HOLD * fs:
        return np.zeros(T), []
    smooth = lowpass(pos.transpose(1, 0, 2).reshape(T, -1), fs).reshape(T, 15, 3)
    speed = np.linalg.norm(np.gradient(smooth, 1 / fs, axis=0), axis=2)       # (T, 15)
    floor = np.minimum(smooth[:, FEET[0], 2], smooth[:, FEET[1], 2])
    upright = smooth[:, 0, 2] - floor > UPRIGHT * height_m
    quiet = upright & (speed[:, list(FEET) + [0]].max(1) < SPEED)
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    q, stretches = np.zeros(T), []
    for a, b in zip(edges[::2], edges[1::2]):
        if (b - a) < HOLD * fs:
            continue
        n = int(RAMP * fs)
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.minimum(1, np.minimum(np.arange(b - a) + 1, np.arange(b - a)[::-1] + 1) / n))
        q[a:b] = ramp
        stretches.append(slice(int(a), int(b)))
    return q, stretches


def view_displacement(view_id, height_m, t, window, band=BAND, tracker='lk30', min_frames=5 * 30):
    """lib/sway.view_displacement restricted to one stretch: axes, path and filter use only its frames."""
    lk = tracks.load_lk(view_id)
    if lk is None:
        return None
    inside = (lk['t'] >= window[0]) & (lk['t'] <= window[1])
    if inside.sum() < min_frames:
        return None
    axes = sway.ground_axes(lk['xy'][inside], height_m)
    if axes is None:
        return None
    if tracker == 'lk30':
        times, step = lk['t'][inside], lk['step'][inside].copy()
    else:
        src = tracks.load_at(view_id)
        if src is None:
            return None
        keep = (src['t'] >= window[0]) & (src['t'] <= window[1])
        if keep.sum() < 50:
            return None
        times, step = src['t'][keep], src['step'][keep].copy()
        step[0] = 0.0
    fps = 1.0 / np.median(np.diff(times))
    inv = np.linalg.inv(axes.T)
    out = np.full((len(t), 15, 2), np.nan)
    for j in range(15):
        filled, seen = tat.fill_steps(step[:, j], 3 if tracker == 'lk30' else 1)
        if seen.mean() < 0.83:
            continue
        path = np.cumsum(filled, axis=0) @ inv
        path = sosfiltfilt(butter(2, [band[0], min(band[1], 0.4 * fps)], btype='bandpass', fs=fps, output='sos'),
                           path - path.mean(0), axis=0)
        ok = (t >= times[0]) & (t <= times[-1])
        out[ok, j] = CubicSpline(times, path, axis=0)(t[ok])
    return out


def displacement(clip_id, height_m, t, window, band=BAND, denoise=False, fs=128.0, tracker='lk30', min_frames=5 * 30):
    """Weighted mean over the clip's views, weights as in lib/sway.displacement.

    denoise: the cameras measure the same displacement, so their scatter about the mean estimates how much of the
    mean's power is measurement noise. Per site and frequency band the mean is scaled by sqrt(1 - noise share)
    (the study's idea, lib/sway.displacement). It uses no worn data. Views that cover at least 95% of the stretch
    take part, on the samples they share; with fewer than two such views nothing is changed.
    Returns the displacement, the number of views and the median noise share of the lumbar site (NaN if not used).
    """
    views, weights = [], []
    for view in tracks.views(clip_id).to_dict('records'):
        d = view_displacement(f"{clip_id}__{view['camera']}", height_m, t, window, band, tracker, min_frames)
        if d is None:
            continue
        views.append(d)
        weights.append(max(1.0, view['height_px']) ** 2 / (1 + 5 * view['clock_uncertainty_s']))
    if not views:
        return np.full((len(t), 15, 2), np.nan), 0, np.nan
    views, weights = np.array(views), np.array(weights)
    ok = np.isfinite(views).all(3, keepdims=True)
    w = ok * weights[:, None, None, None]
    total = w.sum(0)
    out = np.where(total > 0, (np.where(ok, views, 0.0) * w).sum(0) / np.maximum(total, 1e-30), np.nan)
    if not denoise or len(views) < 2:
        return out, len(views), np.nan
    inside = (t >= window[0]) & (t <= window[1])
    result, lumbar = out.copy(), np.nan
    for j in range(15):
        full = ok[:, inside, j, 0].mean(1) >= 0.95
        if full.sum() < 2:
            continue
        common = np.zeros(len(t), bool)
        common[inside] = ok[full][:, inside, j, 0].all(0)
        run = vimu.longest(common)
        if run.stop - run.start < 5 * fs:
            continue
        wj = weights[full] / weights[full].sum()
        mean = (views[full][:, run, j] * wj[:, None, None]).sum(0)
        shaped, shares = np.zeros_like(mean), []
        for lo, hi in sway.NOISE_BANDS:
            if lo >= band[1]:
                continue
            m = vimu.band(mean, fs, lo, min(hi, band[1]))
            parts = np.array([vimu.band(v[run, j], fs, lo, min(hi, band[1])) for v in views[full]])
            scatter = (wj[:, None, None] * (parts - m) ** 2).sum()
            noise = scatter / max(1.0 - (wj ** 2).sum(), 1e-6) * (wj ** 2).sum()
            share = min(noise / max((m ** 2).sum(), 1e-30), 1.0)
            shares.append(share)
            shaped += np.sqrt(max(1.0 - share, 0.0)) * m
        result[run, j] = shaped
        if j == 0:
            lumbar = float(np.median(shares))
    return result, len(views), lumbar


def fused(clip_id, height_m, t, window, denoise=False, fs=128.0, crossover=0.5):
    """Slow part from the long-range tracker (AllTracker, 10 Hz), fast part from the 30 Hz Lucas-Kanade tracks.

    Summed frame-to-frame steps drift; a tracker that follows points over long windows does not (lib/sway
    .fused_displacement, experiment 15c). Complementary zero-phase filters at 0.5 Hz, on the samples of the stretch.
    Where only one tracker has support, that one is used alone.
    """
    slow, n_a, _ = displacement(clip_id, height_m, t, window, (0.1, 2.0), denoise, fs, 'at10')
    fast, n_l, share = displacement(clip_id, height_m, t, window, BAND, denoise, fs, 'lk30')
    sos = butter(2, crossover, fs=fs, output='sos')
    out = np.full_like(fast, np.nan)
    for j in range(15):
        a, b = np.isfinite(slow[:, j]).all(1), np.isfinite(fast[:, j]).all(1)
        both = vimu.longest(a & b)
        out[b, j] = fast[b, j]
        only = a & ~b
        out[only, j] = slow[only, j]
        if both.stop - both.start > 5 * fs:
            out[both, j] = sosfiltfilt(sos, slow[both, j], axis=0) + fast[both, j] - sosfiltfilt(sos, fast[both, j], axis=0)
    return out, max(n_a, n_l), share


def pendulum(clip, disp, sl):
    """lib/sway.pendulum on one stretch: mean orientation, heights and floor are those of the stretch."""
    part = {k: clip[k][:, sl] for k in ('body_quat', 'body_pos')} | dict(fs=clip['fs'], t=clip['t'][sl])
    return sway.pendulum(part, disp[sl], True)[0]


def apply(clip, clip_id, height_m, acc, band=BAND, denoise=False, fuse=False):
    """acc (15, T, 3) in the body model's nominal sensor frames -> gated signal, gate and a note."""
    q, stretches = gate(clip, height_m)
    out = acc.astype(float).copy()
    note = dict(gated=float(q.mean()), stretches=len(stretches), views=0, replaced=0.0, noise_share=np.nan)
    t = clip['video_t'].astype(float)
    used = np.zeros(len(t))
    for sl in stretches:
        window = (t[sl.start], t[sl.stop - 1])
        disp, n, share = (fused(clip_id, height_m, t, window, denoise, float(clip['fs'])) if fuse else
                          displacement(clip_id, height_m, t, window, band, denoise, float(clip['fs'])))
        note['noise_share'] = share
        note['views'] = max(note['views'], n)
        if not n:
            continue
        sim = pendulum(clip, disp, sl)
        for i in TRUNK:
            ok = np.isfinite(sim[i]).all(1)
            w = (q[sl] * ok)[:, None]
            out[i, sl] = (1 - w) * out[i, sl] + w * np.where(ok[:, None], sim[i], 0.0)
            if i == 0:
                used[sl] = w[:, 0]
    note['replaced'] = float(used.mean())
    return out, q, note
