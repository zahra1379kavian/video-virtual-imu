"""Clock offset between the video and the worn sensors, per recording.

Experiment 12d: the tracked signal and the worn signal are shifted against each other by an amount that is constant
within a recording (SD 2.6 ms between its clips) and differs between recordings (SD about 50 ms, median size 30 ms). It is a property of
the reference alignment, not of any reconstruction method. This module estimates it once per recording from signals
that no evaluated method produces, and stores it in private/sync_table.csv.

  tracks   moving tasks: vertical translational acceleration of the three trunk sites from 30 Hz full-resolution
           tracks against the worn sensors' vertical translational acceleration, 0.5-6 Hz
  gyro     moving tasks: body-model gyroscope against worn gyroscope at thighs and shanks, 0.5-6 Hz (independent
           of the tracks: used as a check)
  sway     standing: pendulum accelerometer from the same tracks against the worn accelerometer, trunk sites, 0.2-3 Hz

Sign: lag > 0 means the video-derived signal must be delayed to match the worn one. A recording is one worn file
(catalog column real_aligned_imu), so a person's walking bouts share one value.
Uses worn data. It is needed to score and to train; a virtual IMU is produced without it.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

import tracks
import vimu

FILE = vimu.PRIVATE / "sync_table.csv"
SPAN = 45                                   # +-0.35 s at 128 Hz
MIN_PEAK, MAX_LAG_MS = 0.3, 200.0
G = 9.80665
_TABLE = None


def xcorr(x, y):
    """Sum over columns of the cross-products of x delayed by each lag with y: (2 SPAN + 1,), plus the two energies."""
    core = slice(SPAN, len(x) - SPAN)
    out = np.array([np.sum(x[SPAN - lag: len(x) - SPAN - lag] * y[core]) for lag in range(-SPAN, SPAN + 1)])
    return out, float(np.sum(x[core] ** 2)), float(np.sum(y[core] ** 2))


def peak(curve):
    k = int(np.argmax(curve))
    shift = 0.0
    if 0 < k < len(curve) - 1:
        y0, y1, y2 = curve[k - 1], curve[k], curve[k + 1]
        shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
    return k - SPAN + shift


def bandpass(x, fs, lo, hi):
    return sosfiltfilt(butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos"), x - x.mean(0), axis=0)


def to_clip(t_src, y, t_dst, max_gap=0.12):
    ok = np.isfinite(y)
    if ok.sum() < 30:
        return np.full(len(t_dst), np.nan)
    ts = t_src[ok]
    out = CubicSpline(ts, y[ok])(t_dst)
    pos = np.searchsorted(ts, t_dst).clip(1, len(ts) - 1)
    out[(t_dst < ts[0]) | (t_dst > ts[-1]) | (ts[pos] - ts[pos - 1] > max_gap)] = np.nan
    return out


def curves(row):
    """Cross-correlation curves of one clip for each estimator: {name: (curve, energy_x, energy_y)}."""
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    t = clip["video_t"].astype(float)
    out = {}
    edge = int(0.5 * fs)
    if row["task"] != "sway":
        view = tracks.views(row["clip_id"], main_only=True)
        lk = tracks.load_lk(f"{row['clip_id']}__{view.camera.iloc[0]}") if len(view) else None
        mpp = tracks.metres_per_pixel(lk["xy"], row["height_m"]) if lk is not None else None
        if mpp is not None:
            up = -tracks.path_from_steps(lk["step"], mpp)[:, :, 1]
            total = [0, 0, 0]
            for i in (0, 1, 2):
                q, a = clip["real_quat"][i], clip["real_acc"][i]
                v = to_clip(lk["t"], up[:, i], t)
                ok = clip["real_valid"][i] & np.isfinite(a).all(1) & np.isfinite(q).all(1) & np.isfinite(v)
                sl = vimu.longest(ok)
                if sl.stop - sl.start < 4 * fs:
                    continue
                w = Rotation.from_quat(q[sl][:, [1, 2, 3, 0]]).apply(a[sl].astype(float))[:, 2] - G
                x = np.gradient(np.gradient(bandpass(v[sl], fs, 0.5, 6), 1 / fs), 1 / fs)[edge:-edge]
                c = xcorr(x, bandpass(w, fs, 0.5, 6)[edge:-edge])
                total = [total[k] + c[k] for k in range(3)]
            if np.ndim(total[0]):
                out["tracks"] = tuple(total)
        total = [0, 0, 0]
        for i in (3, 4, 5, 6):
            x, y = clip["body_gyr"][i].astype(float), clip["real_gyr"][i].astype(float)
            ok = clip["real_valid"][i] & clip["body_valid"][i] & np.isfinite(x).all(1) & np.isfinite(y).all(1)
            sl = vimu.longest(ok)
            if sl.stop - sl.start < 4 * fs:
                continue
            x, y = bandpass(x[sl], fs, 0.5, 6), bandpass(y[sl], fs, 0.5, 6)
            x = x @ vimu.rotation(x, y)
            c = xcorr(x[edge:-edge], y[edge:-edge])
            total = [total[k] + c[k] for k in range(3)]
        if np.ndim(total[0]):
            out["gyro"] = tuple(total)
    else:
        path = vimu.PRIVATE / "pred/rout2" / f"{row['clip_id']}.npz"
        if path.exists():
            with np.load(path) as f:
                acc = f["acc"].astype(float)
            total = [0, 0, 0]
            for i in (0, 1, 2, 3, 4, 5, 6):
                x, y = acc[i], clip["real_acc"][i].astype(float)
                ok = clip["real_valid"][i] & np.isfinite(x).all(1) & np.isfinite(y).all(1)
                sl = vimu.longest(ok)
                if sl.stop - sl.start < 12 * fs:
                    continue
                x, y = bandpass(x[sl], fs, 0.2, 3), bandpass(y[sl], fs, 0.2, 3)
                head = int(5 * fs)                                     # leave out the settling movements
                x, y = x[head:-edge], y[head:-edge]
                x = x @ vimu.rotation(x, y)
                c = xcorr(x, y)
                total = [total[k] + c[k] for k in range(3)]
            if np.ndim(total[0]):
                out["sway"] = tuple(total)
    return row["clip_id"], out


def summarise(items):
    """Pooled lag (ms at 128 Hz) and peak correlation from a list of (curve, ex, ey)."""
    curve = sum(c for c, _, _ in items)
    ex, ey = sum(e for _, e, _ in items), sum(e for _, _, e in items)
    return 1000.0 * peak(curve) / 128.0, float(curve.max() / np.sqrt(ex * ey + 1e-30))


def table():
    global _TABLE
    if _TABLE is None:
        _TABLE = pd.read_csv(FILE)
    return _TABLE


def lag_samples(clip_id, fs=128.0, column="lag_ms"):
    """Whole samples by which a video-derived signal of this clip must be delayed to match the worn sensors."""
    t = table()
    row = t[t.clip_id.eq(clip_id)]
    if not len(row) or not np.isfinite(row[column].iloc[0]):
        return 0
    # Rule set before any synchronised model was scored: an estimate with a weak correlation peak (< 0.3) or an
    # implausible size (> 200 ms, towards the edge of the search range) is not used; such a recording is left as it is.
    if row.peak_r.iloc[0] < MIN_PEAK or abs(row[column].iloc[0]) > MAX_LAG_MS:
        return 0
    return int(np.rint(row[column].iloc[0] * fs / 1000.0))
