"""Keypoint-anchored translation (KAT): let raw 2D keypoints carry the fast, in-image part of each site's motion.

Why. The body model's global track is regressed by a network; twice differentiated it is mostly noise above
about 1 Hz (experiment 01c). The 2D keypoints of the same frames measure where each body part is in the
image directly, to a few millimetres, in every camera that sees the person.

How. For each camera view of a clip
  1. the 15 sensor sites are located in the image from the whole-body keypoints (same definitions as the
     study's tracking patches);
  2. a local scaled-orthographic camera (2x3 matrix: pixels per metre times two orthonormal image axes
     expressed in the body model's world frame) is fitted in sliding windows to the body model's own 3D
     site layout, so no calibration file is needed;
  3. the view's clock is aligned to the body model by the lag that maximises the agreement of predicted
     and observed image motion (the recorder clocks are only known to about 0.1 s).
Above a cross-over frequency the 3D displacement of each site is then re-estimated by weighted least
squares from all views' image displacements, with the body model's own displacement as a weak prior. The
prior decides the direction no camera observes (depth for a single view). Below the cross-over the body
model is kept. Nothing is fitted to worn sensors.
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

import vimu

# site -> (keypoints a, keypoints b, fraction): point = mean(a) + fraction * (mean(b) - mean(a))
PARTS = {"6360": ([11, 12], [5, 6], .12), "7490": ([5, 6], [11, 12], .23), "7507": ([1, 2], [5, 6], .03),
         "6306": ([11], [13], .48), "6307": ([12], [14], .48), "7450": ([13], [15], .62), "7464": ([14], [16], .62),
         "7469": ([19], [17, 18], .47), "7452": ([22], [20, 21], .47), "7457": ([5], [7], .46), "7461": ([6], [8], .46),
         "7468": ([7], [9], .76), "7467": ([8], [10], .76), "7449": ([9], [7], -.19), "7445": ([10], [8], -.19)}
DEFAULT = dict(crossover_hz=0.4, prior=0.15, window_s=1.5, step_s=0.25, max_gap_s=0.12, min_conf=0.3,
               max_lag_s=0.25, ramp_s=0.2, sync=True, centre=(1344.0, 760.0), scale_hz=0.25,
               scale="poly", scale_order=3, mode="metric")
_VIEWS = None


def views(clip_id):
    global _VIEWS
    if _VIEWS is None:
        _VIEWS = pd.read_csv(vimu.PRIVATE / "views.csv")
    return _VIEWS[_VIEWS.clip_id.eq(clip_id)].to_dict("records")


def site_points(xy):
    """(N, 133, 2) keypoints -> (N, 15, 2) sensor-site image points (NaN where a keypoint is missing)."""
    out = np.empty((len(xy), 15, 2))
    for i, sid in enumerate(vimu.SITES):
        a, b, fraction = PARTS[sid]
        pa, pb = xy[:, a].mean(1), xy[:, b].mean(1)
        out[:, i] = pa + fraction * (pb - pa)
    return out


def load_view(view, t0, t1, min_conf):
    """Raw keypoints of the reviewed participant in the reference clock: times (N,), sites (N, 15, 2)."""
    pose = Path(view["pose"])
    with h5py.File(pose) as h, h5py.File(pose.with_name("pose_raw.h5")) as g:
        t = h["timestamps"][:] + view["camera_offset_s"]
        index = np.flatnonzero((t > t0 - 0.6) & (t < t1 + 0.6))
        if len(index) < 30:
            return None
        sl = slice(index[0], index[-1] + 1)
        xy = g["keypoints/raw_xy"][sl, :23].astype(float)
        conf = g["keypoints/quality_confidence"][sl, :23]
        xy[conf < min_conf] = np.nan
        xy[h["track_id"][sl] < 0] = np.nan
        return t[sl], site_points(xy)


def resample(t_src, values, t_dst, max_gap):
    """Linear interpolation of (N, 15, 2) onto t_dst; samples further than max_gap from a valid frame are NaN."""
    out = np.full((len(t_dst), 15, 2), np.nan)
    for j in range(15):
        ok = np.isfinite(values[:, j]).all(1)
        if ok.sum() < 8:
            continue
        ts = t_src[ok]
        for a in range(2):
            out[:, j, a] = np.interp(t_dst, ts, values[ok, j, a])
        pos = np.searchsorted(ts, t_dst).clip(1, len(ts) - 1)
        gap = ts[pos] - ts[pos - 1]
        inside = (t_dst >= ts[0]) & (t_dst <= ts[-1]) & (gap <= max_gap)
        out[~inside, j] = np.nan
    return out


def highpass(x, fs, cut):
    return sosfiltfilt(butter(2, cut, btype="highpass", fs=fs, output="sos"), x - x.mean(axis=0), axis=0)


def filled(x):
    """Fill NaN stretches of (T, k) by linear interpolation so a zero-phase filter can run; ends are held."""
    x = x.copy()
    t = np.arange(len(x))
    for a in range(x.shape[1]):
        ok = np.isfinite(x[:, a])
        x[:, a] = np.interp(t, t[ok], x[ok, a]) if ok.any() else 0.0
    return x


def camera_axes(world, image, fs, window_s, step_s):
    """Local scaled-orthographic camera per sample.

    world (T, 15, 3), image (T, 15, 2) with NaN where unseen. Returns scale (T,) in pixels per metre and
    axes (T, 2, 3) with orthonormal rows, or None if the layout cannot be fitted.
    """
    T = len(world)
    ok = np.isfinite(image).all(2)                                   # (T, 15)
    count = ok.sum(1)
    w = np.where(ok[:, :, None], world, 0.0)
    u = np.where(ok[:, :, None], image, 0.0)
    wc = np.where(ok[:, :, None], world - w.sum(1, keepdims=True) / np.maximum(count, 1)[:, None, None], 0.0)
    uc = np.where(ok[:, :, None], image - u.sum(1, keepdims=True) / np.maximum(count, 1)[:, None, None], 0.0)
    good = count >= 6
    half, step = int(window_s * fs / 2), max(int(step_s * fs), 1)
    centres, mats = [], []
    for c in range(0, T, step):
        sl = slice(max(c - half, 0), min(c + half + 1, T))
        g = good[sl]
        if g.sum() < 0.3 * (sl.stop - sl.start):
            continue
        a = wc[sl][g].reshape(-1, 3)
        b = uc[sl][g].reshape(-1, 2)
        gram = a.T @ a
        if np.linalg.cond(gram) > 1e4:
            continue
        mats.append(np.linalg.solve(gram, a.T @ b).T)                # (2, 3)
        centres.append(c)
    if len(mats) < 1:
        return None
    mats = np.array(mats)
    m = np.stack([np.interp(np.arange(T), centres, mats[:, i, j]) for i in range(2) for j in range(3)], axis=1).reshape(T, 2, 3)
    left, sing, right = np.linalg.svd(m, full_matrices=False)
    return sing.mean(1), left @ right


def estimate_lag(world, image, scale, axes, fs, max_lag_s):
    """Lag (s) by which the view's keypoints trail the body model, from 0.5-3 Hz image motion of all sites."""
    predicted = np.einsum("tij,tsj->tsi", axes, world) * scale[:, None, None]
    sos = butter(2, [0.5, 3.0], btype="bandpass", fs=fs, output="sos")
    ok = np.isfinite(image).all((0, 2))
    if ok.sum() < 4:
        return 0.0, np.nan
    a = sosfiltfilt(sos, predicted[:, ok].reshape(len(world), -1), axis=0)
    b = sosfiltfilt(sos, image[:, ok].reshape(len(world), -1), axis=0)
    span = int(max_lag_s * fs)
    core = slice(span, len(a) - span)
    if core.stop - core.start < fs:
        return 0.0, np.nan
    lags = np.arange(-span, span + 1)
    score = np.array([np.sum(a[core] * b[span + k: len(b) - span + k]) for k in lags])
    score = score / np.sqrt(np.sum(a[core] ** 2) * np.sum(b[core] ** 2) + 1e-30)
    k = int(np.argmax(score))
    if 0 < k < len(lags) - 1:                                        # parabolic refinement to a fraction of a sample
        y0, y1, y2 = score[k - 1], score[k], score[k + 1]
        shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
    else:
        shift = 0.0
    return float((lags[k] + shift) / fs), float(score[k])


def fuse(clip, clip_id, params=None, only_main=False, drop_main=False):
    """Returns dict(pos (15, T, 3) fused site positions, support (15, T) number of views used, info list)."""
    p = DEFAULT | (params or {})
    p["centre"] = np.asarray(p["centre"], float)
    t = clip["video_t"].astype(float)
    fs = float(clip["fs"])
    world = clip["body_pos"].astype(float).transpose(1, 0, 2)        # (T, 15, 3)
    T = len(t)
    body_hp = highpass(world.reshape(T, -1), fs, p["crossover_hz"]).reshape(T, 15, 3)
    lhs = np.tile(p["prior"] * np.eye(3), (T, 15, 1, 1))
    rhs = p["prior"] * body_hp.copy()
    support = np.zeros((T, 15))
    info = []
    for view in views(clip_id):
        if (only_main and not view["is_main"]) or (drop_main and view["is_main"]):
            continue
        loaded = load_view(view, t[0], t[-1], p["min_conf"])
        if loaded is None:
            continue
        times, pts = loaded
        image = resample(times, pts, t, p["max_gap_s"])
        cam = camera_axes(world, image, fs, p["window_s"], p["step_s"])
        if cam is None:
            continue
        lag, agreement = (0.0, np.nan)
        if p["sync"]:
            lag, agreement = estimate_lag(world, image, *cam, fs, p["max_lag_s"])
            if abs(lag) > 1e-4:
                image = resample(times - lag, pts, t, p["max_gap_s"])
                cam = camera_axes(world, image, fs, p["window_s"], p["step_s"]) or cam
        scale, axes = cam
        # Distance changes slowly; any faster wiggle in the fitted scale is fitting noise that would be
        # multiplied by the pixel offset from the image centre. Keep only a smooth trend of 1/scale (~ distance).
        depth = 1.0 / scale
        if p["scale"] == "poly":
            x = np.linspace(-1, 1, T)
            depth = np.polyval(np.polyfit(x, depth, min(p["scale_order"], max(1, int((t[-1] - t[0]) / 3)))), x)
        elif p["scale"] == "lowpass" and T > 30:
            depth = sosfiltfilt(butter(2, p["scale_hz"], fs=fs, output="sos"), depth, padlen=min(T - 1, int(3 * fs)))
        scale = 1.0 / np.clip(depth, 1e-6, None)
        seen = np.isfinite(image).all(2)                              # (T, 15)
        used = 0
        for j in range(15):
            if seen[:, j].mean() < 0.3:
                continue
            if p["mode"] == "metric":
                # Metric position across the optical axis: pixel offset from the image centre divided by the
                # person's pixels per metre, then high-passed. Removes the perspective drift of a person walking
                # towards the camera, at the price of multiplying any scale error by the off-axis distance.
                delta = highpass(filled((image[:, j] - p["centre"]) / scale[:, None]), fs, p["crossover_hz"])
            else:
                delta = highpass(filled(image[:, j]), fs, p["crossover_hz"]) / scale[:, None]
            weight = seen[:, j].astype(float)
            ramp = int(p["ramp_s"] * fs)
            if ramp > 1:                                              # fade in and out so a view change is not a step
                kernel = np.hanning(2 * ramp + 1)
                weight = np.minimum(weight, np.convolve(weight, kernel / kernel.sum(), mode="same"))
                weight = np.clip(2 * weight - 1, 0, 1)
            lhs[:, j] += weight[:, None, None] * np.einsum("tki,tkj->tij", axes, axes)
            rhs[:, j] += weight[:, None] * np.einsum("tki,tk->ti", axes, delta)
            support[:, j] += weight
            used += 1
        info.append(dict(camera=view["camera"], is_main=bool(view["is_main"]), lag_s=lag, agreement=agreement, sites=used,
                         px_per_m=float(np.median(scale)), seen=float(seen.mean())))
    fused_hp = np.linalg.solve(lhs, rhs[..., None])[..., 0]
    pos = world - body_hp + fused_hp
    return dict(pos=pos.transpose(1, 0, 2), support=support.T, info=info)


def linear_acceleration(pos, quat, fs, lo=0.1, hi=6.0):
    """Translational acceleration of each site in its own sensor frame, 0.1-6 Hz: (15, T, 3)."""
    from scipy.spatial.transform import Rotation
    out = np.empty_like(pos, dtype=float)
    for i in range(15):
        # differentiate first: filtering a position that ramps by metres leaves large edge transients
        acc = np.gradient(np.gradient(pos[i], 1 / fs, axis=0), 1 / fs, axis=0)
        out[i] = Rotation.from_quat(quat[i][:, [1, 2, 3, 0]]).inv().apply(vimu.band(acc, fs, lo, hi))
    return out
