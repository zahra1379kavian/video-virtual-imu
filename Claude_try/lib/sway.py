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


def displacement(clip_id, height_m, t, tracker="lk30", band=(0.1, 6.0), only_main=False):
    """Weighted mean over views (weight: squared pixel height / clock uncertainty, as in the study)."""
    total, weight, used = np.zeros((len(t), 15, 2)), np.zeros((len(t), 15, 1)), []
    for view in tracks.views(clip_id, main_only=only_main).to_dict("records"):
        d = view_displacement(f"{clip_id}__{view['camera']}", height_m, tracker, t, band)
        if d is None:
            continue
        w = max(1.0, view["height_px"]) ** 2 / (1 + 5 * view["clock_uncertainty_s"])
        ok = np.isfinite(d).all(2, keepdims=True)
        total += np.where(ok, d, 0.0) * w
        weight += ok * w
        used.append(view["camera"])
    out = np.where(weight > 0, total / np.maximum(weight, 1e-30), np.nan)
    return out, used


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
