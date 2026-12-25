"""Standing sway from tracked displacement with an inverted-pendulum model, for any tracker in the study's cache.

A site at height h above the ankles that moves horizontally by D(t) is modelled as the tip of a rigid stick:
    tilt            omega = z x D / h                      (small rotation about a horizontal axis)
    specific force  f = R(t)^T (D'' + g z),  R(t) = Rot(omega) R_mean
so, along a horizontal sensor axis, f = D'' - (g / h) D: the gravity term and the translation term have the same
sign and the accelerometer is the displacement scaled by (w^2 + g / h). The study's exported standing signal keeps
only the gravity term (times a fitted gain). Nothing here is fitted to worn sensors.

Displacement comes from image tracks: each view's pixel path is mapped to metres along the person's forward and
left directions with the study's anatomical ground axes (shoulder width and foot length), views are averaged.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

import tat
import tracks
import vimu

G = 9.80665
FEET = (7, 8)


def ground_axes(xy, height_m):
    """2x2 matrix: image pixels per metre of forward (column 0) and leftward (column 1) motion in this view."""
    ok = np.isfinite(xy[:, [5, 6]]).all((1, 2))
    if not ok.any():
        return None
    left = np.median((xy[:, 5] - xy[:, 6])[ok], axis=0)
    feet = []
    for toes, heel in (([17, 18], 19), ([20, 21], 22)):
        good = np.isfinite(xy[:, toes + [heel]]).all((1, 2))
        if good.any():
            feet.append(np.median(xy[good][:, toes].mean(1) - xy[good, heel], axis=0))
    if not feet:
        return None
    axes = np.column_stack([np.mean(feet, axis=0) / (0.15 * 1.6), left / (0.23 * 1.6)]) * (1.6 / height_m) ** -1
    return None if np.linalg.cond(axes) > 10 else axes


def view_displacement(view_id, height_m, tracker, t, band):
    """Forward/left displacement (T, 15, 2) in metres on the clip's samples for one view, NaN where unsupported."""
    lk = tracks.load_lk(view_id)
    if lk is None:
        return None
    axes = ground_axes(lk["xy"], height_m)
    if axes is None:
        return None
    src = lk if tracker == "lk30" else tracks.load_at(view_id)
    if src is None:
        return None
    times, step = src["t"], src["step"].copy()
    fps = 1.0 / np.median(np.diff(times))
    if tracker == "at10":
        step[0] = 0.0
    inv = np.linalg.inv(axes.T)
    hi = min(band[1], 0.4 * fps)
    out = np.full((len(t), 15, 2), np.nan)
    for j in range(15):
        filled, seen = tat.fill_steps(step[:, j], 3 if tracker == "lk30" else 1)
        if seen.mean() < 0.83:
            continue
        path = np.cumsum(filled, axis=0) @ inv
        path = sosfiltfilt(butter(2, [band[0], hi], btype="bandpass", fs=fps, output="sos"), path - path.mean(0), axis=0)
        inside = (t >= times[0]) & (t <= times[-1])
        out[inside, j] = CubicSpline(times, path, axis=0)(t[inside])
    return out


NOISE_BANDS = [(0.1, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 6.0)]


def displacement(clip_id, height_m, t, tracker="lk30", band=(0.1, 6.0), only_main=False, denoise=False, fs=128.0):
    """Weighted mean over views (weight: squared pixel height / clock uncertainty, as in the study).

    denoise=True applies the study's idea of a noise share, per clip, site and band: the scatter of the views about
    their mean estimates how much of the mean's power is measurement noise, and the band is scaled by
    sqrt(1 - noise share). A person who barely sways is then not credited with the tracker's noise. It needs two
    views of the site; with one view nothing is changed.
    """
    views, weights, used = [], [], []
    for view in tracks.views(clip_id, main_only=only_main).to_dict("records"):
        d = view_displacement(f"{clip_id}__{view['camera']}", height_m, tracker, t, band)
        if d is None:
            continue
        views.append(d)
        weights.append(max(1.0, view["height_px"]) ** 2 / (1 + 5 * view["clock_uncertainty_s"]))
        used.append(view["camera"])
    if not views:
        return np.full((len(t), 15, 2), np.nan), used
    views, weights = np.array(views), np.array(weights)
    ok = np.isfinite(views).all(3, keepdims=True)                              # (V, T, 15, 1)
    w = ok * weights[:, None, None, None]
    total = w.sum(0)
    out = np.where(total > 0, (np.where(ok, views, 0.0) * w).sum(0) / np.maximum(total, 1e-30), np.nan)
    if not denoise or len(views) < 2:
        return out, used
    result = out.copy()
    for j in range(15):
        seen = ok[:, :, j, 0].all(1)                                           # views that cover the whole clip here
        if seen.sum() < 2 or not np.isfinite(out[:, j]).all():
            continue
        wj = weights[seen] / weights[seen].sum()
        mean = (views[seen][:, :, j] * wj[:, None, None]).sum(0)
        shaped = np.zeros_like(mean)
        for lo, hi in NOISE_BANDS:
            if lo >= band[1]:
                continue
            m = vimu.band(mean, fs, lo, min(hi, band[1]))
            parts = np.array([vimu.band(v[:, j], fs, lo, min(hi, band[1])) for v in views[seen]])
            scatter = (wj[:, None, None] * (parts - m) ** 2).sum()
            noise = scatter / max(1.0 - (wj ** 2).sum(), 1e-6) * (wj ** 2).sum()
            share = min(noise / max((m ** 2).sum(), 1e-30), 1.0)
            shaped += np.sqrt(max(1.0 - share, 0.0)) * m
        result[:, j] = shaped
    return result, used


def fused_displacement(clip_id, height_m, t, crossover=0.5, only_main=False, denoise=False, fs=128.0):
    """Slow part from the 10 Hz AllTracker tracks, fast part from the 30 Hz full-resolution Lucas-Kanade tracks.

    Experiment 15c: below 0.5 Hz the AllTracker displacement ranks people's sway better (it follows points over long
    windows, whereas frame-to-frame steps accumulate drift when summed); above 0.5 Hz the full-resolution 30 Hz tracks
    follow the worn sensors better. The two are joined with complementary zero-phase filters at `crossover` Hz.
    Where only one tracker has support, that one is used alone.
    """
    slow, used_a = displacement(clip_id, height_m, t, "at10", (0.1, 2.0), only_main, denoise, fs)
    fast, used_l = displacement(clip_id, height_m, t, "lk30", (0.1, 6.0), only_main, denoise, fs)
    sos = butter(2, crossover, fs=fs, output="sos")
    out = np.full_like(fast, np.nan)
    for j in range(15):
        a, b = np.isfinite(slow[:, j]).all(), np.isfinite(fast[:, j]).all()
        if a and b:
            out[:, j] = sosfiltfilt(sos, slow[:, j], axis=0) + fast[:, j] - sosfiltfilt(sos, fast[:, j], axis=0)
        elif b:
            out[:, j] = fast[:, j]
        elif a:
            out[:, j] = slow[:, j]
    return out, sorted(set(used_a) | set(used_l))


def heights(clip):
    """Height of each site above the lower foot sensor (m), as used by the pendulum."""
    z = clip["body_pos"][:, :, 2]
    floor = np.nanmedian(np.minimum(z[FEET[0]], z[FEET[1]]))
    return np.array([max(0.16, float(np.nanmedian(z[i]) - floor)) for i in range(15)])


def shared_tilt(clip, disp, sites=(0, 1, 3, 4, 5, 6)):
    """One lean angle for the whole body: the mean over trunk and leg sites of displacement / height.

    A rigid inverted pendulum has a single angle, so every tracked site measures it; averaging the sites' estimates
    reduces independent tracking noise. Returns displacement for every site as angle x its own height (arms keep
    their own displacement). Sites without support are left out of the mean.
    """
    h = heights(clip)
    ok = [i for i in sites if np.isfinite(disp[:, i]).all()]
    if len(ok) < 2:
        return disp
    angle = np.mean([disp[:, i] / h[i] for i in ok], axis=0)
    out = disp.copy()
    for i in sites:
        out[:, i] = angle * h[i]
    return out


def pendulum(clip, disp, translation=True):
    """Virtual accelerometer and gyroscope (15, T, 3) in the body model's nominal sensor frames from displacement."""
    fs = float(clip["fs"])
    T = len(clip["t"])
    quat = clip["body_quat"]
    mean = [Rotation.from_quat(q[np.isfinite(q).all(1)][:, [1, 2, 3, 0]]).mean() for q in quat]
    forward = mean[0].apply([1.0, 0, 0]) * [1, 1, 0]
    forward /= np.linalg.norm(forward)
    left = np.cross([0, 0, 1.0], forward)
    z = clip["body_pos"][:, :, 2]
    floor = np.nanmedian(np.minimum(z[FEET[0]], z[FEET[1]]))
    acc, gyr = np.full((15, T, 3), np.nan), np.full((15, T, 3), np.nan)
    for i in range(15):
        up = mean[i].inv().apply([0, 0, G])
        if i in FEET:
            acc[i], gyr[i] = up, 0.0
            continue
        d = disp[:, i]
        ok = np.isfinite(d).all(1)
        if ok.mean() < 0.75:
            continue
        d = np.where(ok[:, None], d, 0.0)
        height = max(0.16, float(np.nanmedian(z[i]) - floor))
        world = d[:, :1] * forward + d[:, 1:] * left                     # (T, 3) horizontal displacement
        omega = np.cross([0, 0, 1.0], world) / height
        rot = Rotation.from_rotvec(omega) * mean[i]
        lin = np.gradient(np.gradient(world, 1 / fs, axis=0), 1 / fs, axis=0) if translation else 0.0
        acc[i] = rot.inv().apply(lin + np.array([0, 0, G]))
        gyr[i] = mean[i].inv().apply(np.gradient(omega, 1 / fs, axis=0))
        acc[i][~ok], gyr[i][~ok] = np.nan, np.nan
    return acc, gyr
