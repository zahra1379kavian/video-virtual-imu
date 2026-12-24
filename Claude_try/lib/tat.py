"""Track-anchored translation (TAT): the fast, in-image part of each site's motion from 30 Hz full-resolution tracks.

Why. The body model's site positions, differentiated twice, are mostly noise above about 1.5 Hz at the trunk
and arms (experiments 01c, 12c). The study's cache holds Lucas-Kanade patch tracks made on every frame of the
full-resolution video for the same 15 sites; experiment 13a shows that their vertical acceleration follows the
worn sensors up to about 5 Hz where the body model does not.

How (same geometry as lib/keypoints.py, a different image measurement).
  1. For each camera view a local scaled-orthographic camera (pixels per metre and two image axes expressed in
     the body model's world frame) is fitted to the body model's own 3D site layout and the 2D keypoints.
  2. Each site's per-frame track step is converted to metres, summed to a path, low-passed at 6 Hz like the body
     model's motion, and high-passed at a cross-over frequency.
  3. Above the cross-over the 3D displacement of each site is re-estimated by weighted least squares from the
     views' image displacements with the body model's displacement as a weak prior, which also fills the
     direction no camera observes (depth for one view). Below the cross-over the body model is kept.
Nothing is fitted to worn sensors. Orientation is not changed.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

import keypoints as kp
import tracks
import vimu

DEFAULT = dict(crossover_hz=1.0, prior=0.15, window_s=1.5, step_s=0.25, max_gap_frames=3, max_lag_s=0.25,
               ramp_s=0.2, sync=True, lowpass_hz=6.0, min_points=4)


def fill_steps(step, max_gap):
    """Linear fill of NaN runs of at most max_gap frames in (T, 2); returns filled steps and a per-frame seen flag."""
    ok = np.isfinite(step).all(1)
    seen = ok.copy()
    if ok.sum() < 8:
        return np.zeros_like(step), np.zeros(len(step), bool)
    idx = np.arange(len(step))
    out = np.column_stack([np.interp(idx, idx[ok], step[ok, a]) for a in range(2)])
    edges = np.flatnonzero(np.diff(np.r_[False, ~ok, False]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a <= max_gap and a > 0 and b < len(step):
            seen[a:b] = True
    out[~seen] = 0.0
    return out, seen


def fuse(clip, clip_id, params=None, only_main=True, image_only=False):
    """Returns dict(pos (15, T, 3) fused site positions, support (15, T), info list).

    image_only=True returns in `pos` only the tracked displacement above the cross-over, lifted to 3D: the component
    along directions no camera observes is zero instead of the body model's, and so is everything where no track
    exists. This is the measurement itself, for use as a separate input channel.
    """
    p = DEFAULT | (params or {})
    t = clip["video_t"].astype(float)
    fs = float(clip["fs"])
    world = clip["body_pos"].astype(float).transpose(1, 0, 2)            # (T, 15, 3)
    T = len(t)
    body_hp = kp.highpass(world.reshape(T, -1), fs, p["crossover_hz"]).reshape(T, 15, 3)
    lhs = np.tile((0.02 if image_only else p["prior"]) * np.eye(3), (T, 15, 1, 1))
    rhs = np.zeros_like(body_hp) if image_only else p["prior"] * body_hp.copy()
    support = np.zeros((T, 15))
    info = []
    for view in tracks.views(clip_id, main_only=only_main).to_dict("records"):
        lk = tracks.load_lk(f"{clip_id}__{view['camera']}", p["min_points"])
        if lk is None or len(lk["t"]) < 30:
            continue
        times = lk["t"]
        fps = 1.0 / np.median(np.diff(times))
        pts = kp.site_points(lk["xy"])                                    # image position of each site (keypoints)
        image = kp.resample(times, pts, t, 0.12)
        cam = kp.camera_axes(world, image, fs, p["window_s"], p["step_s"])
        if cam is None:
            continue
        lag, agreement = 0.0, np.nan
        if p["sync"]:
            lag, agreement = kp.estimate_lag(world, image, *cam, fs, p["max_lag_s"])
            if abs(lag) > 1e-4:
                image = kp.resample(times - lag, pts, t, 0.12)
                cam = kp.camera_axes(world, image, fs, p["window_s"], p["step_s"]) or cam
        scale, axes = cam                                                 # (T,), (T, 2, 3) on the clip's samples
        x = np.linspace(-1, 1, T)
        depth = np.polyval(np.polyfit(x, 1.0 / scale, min(3, max(1, int((t[-1] - t[0]) / 3)))), x)
        scale = 1.0 / np.clip(depth, 1e-6, None)
        scale30 = np.interp(times - lag, t, scale)                        # pixels per metre at each video frame
        used = 0
        for j in range(15):
            step, seen30 = fill_steps(lk["step"][:, j], p["max_gap_frames"])
            if seen30.mean() < 0.3:
                continue
            path = np.cumsum(step / scale30[:, None], axis=0)             # metres along the two image axes
            if p["lowpass_hz"] and len(path) > 30:
                path = sosfiltfilt(butter(4, p["lowpass_hz"], fs=fps, output="sos"), path, axis=0)
            inside = (t >= times[0] - lag) & (t <= times[-1] - lag)
            delta = np.zeros((T, 2))
            delta[inside] = CubicSpline(times - lag, path, axis=0)(t[inside])
            delta = kp.highpass(delta, fs, p["crossover_hz"])
            weight = np.interp(t, times - lag, seen30.astype(float)) * inside
            weight = (weight > 0.99).astype(float)
            ramp = int(p["ramp_s"] * fs)
            if ramp > 1:                                                  # fade in and out so a lost track is not a step
                kernel = np.hanning(2 * ramp + 1)
                weight = np.minimum(weight, np.convolve(weight, kernel / kernel.sum(), mode="same"))
                weight = np.clip(2 * weight - 1, 0, 1)
            lhs[:, j] += weight[:, None, None] * np.einsum("tki,tkj->tij", axes, axes)
            rhs[:, j] += weight[:, None] * np.einsum("tki,tk->ti", axes, delta)
            support[:, j] += weight
            used += 1
        info.append(dict(camera=view["camera"], is_main=bool(view["is_main"]), lag_s=lag, agreement=agreement, sites=used,
                         px_per_m=float(np.median(scale))))
    fused_hp = np.linalg.solve(lhs, rhs[..., None])[..., 0]
    if image_only:
        return dict(pos=fused_hp.transpose(1, 0, 2), support=support.T, info=info)
    pos = world - body_hp + fused_hp
    return dict(pos=pos.transpose(1, 0, 2), support=support.T, info=info)


def accelerometer(clip, pos):
    """Body-model accelerometer with the translation of `pos` in place of the body model's: (15, T, 3)."""
    fs = float(clip["fs"])
    out = clip["body_acc"].astype(float).copy()
    for i in range(15):
        change = pos[i] - clip["body_pos"][i].astype(float)
        acc = np.gradient(np.gradient(change, 1 / fs, axis=0), 1 / fs, axis=0)
        out[i] += Rotation.from_quat(clip["body_quat"][i][:, [1, 2, 3, 0]]).inv().apply(acc)
    return out


def main_camera(clip, clip_id):
    """Image axes of the body model's own camera in the body model's world frame: (T, 2, 3) orthonormal rows, or None."""
    for view in tracks.views(clip_id, main_only=True).to_dict("records"):
        lk = tracks.load_lk(f"{clip_id}__{view['camera']}")
        if lk is None or len(lk["t"]) < 30:
            return None
        world = clip["body_pos"].astype(float).transpose(1, 0, 2)
        image = kp.resample(lk["t"], kp.site_points(lk["xy"]), clip["video_t"].astype(float), 0.12)
        cam = kp.camera_axes(world, image, float(clip["fs"]), DEFAULT["window_s"], DEFAULT["step_s"])
        return None if cam is None else cam[1]
    return None
