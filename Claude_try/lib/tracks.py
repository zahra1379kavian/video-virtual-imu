"""Read the study's cached image measurements for one camera view of a clip. Nothing is recomputed here.

  lk30   Lucas-Kanade patch tracks on every frame (30 Hz) of the full-resolution video: per-frame displacement of
         the 15 sensor-site patches and of 3 background patches (source pixels). Made by the study but never used
         as a reconstruction candidate.
  at10   AllTracker displacement per 0.1 s step (every third frame, 320-pixel crop), the tracks behind the report.
  kp     whole-body 2D keypoints (RTMW) on every frame: raw, and the study's cleaned version (5 Hz low-pass).
All times are on the clip's reference video clock. Site order is vimu.SITES.
"""
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

import keypoints
import vimu

PAPER = Path(os.environ["VIRTUAL_IMU_PAPER_OUTPUT"])
LK_ROOTS = [Path(os.environ["VIRTUAL_IMU_TRACKING_CACHE"]) / "results/tracks", PAPER / "recovery/tracks",
            PAPER / "recovery/long_chair/tracks", PAPER / "recovery/bouts/tracks"]
AT_ROOT = PAPER / "tracking"
_VIEWS = None


def views(clip_id=None, main_only=False):
    global _VIEWS
    if _VIEWS is None:
        _VIEWS = pd.read_csv(vimu.PRIVATE / "views.csv")
    v = _VIEWS if clip_id is None else _VIEWS[_VIEWS.clip_id.eq(clip_id)]
    return v[v.is_main] if main_only else v


def lk_path(view_id):
    for root in LK_ROOTS:
        if (root / f"{view_id}.npz").is_file():
            return root / f"{view_id}.npz"
    return None


def load_lk(view_id, min_points=4):
    """times (T,), site steps (T, 15, 2) px per frame with the background step removed, clean keypoints (T, 23, 2)."""
    path = lk_path(view_id)
    if path is None:
        return None
    with np.load(path) as f:
        t, d, counts, xy = f["times"], f["deltas"][:, :, :2].astype(float), f["counts"], f["xy"]
    background = np.nan_to_num(np.nanmedian(d[:, 15:], axis=1))
    site = d[:, :15] - background[:, None]
    site[counts[:, :15] < min_points] = np.nan
    return dict(t=t, step=site, xy=xy, background=background)


def load_at(view_id):
    """times (N,), site steps (N, 15, 2) px per 0.1 s step with the background step removed."""
    path, lk = AT_ROOT / f"{view_id}.npz", lk_path(view_id)
    if not path.is_file() or lk is None:
        return None
    with np.load(path) as f, np.load(lk) as g:
        t, step, index = f["times"], f["alltracker"].astype(float), f["indices"]
        bg = np.cumsum(np.nan_to_num(np.nanmedian(g["deltas"][:, 15:, :2], axis=1)), axis=0)[index]
    return dict(t=t, step=step - np.diff(bg, axis=0, prepend=bg[:1])[:, None])


def load_keypoints(view, t0, t1, min_conf=0.3):
    """Raw and cleaned site points of one view: times, raw (N, 15, 2), clean (N, 15, 2), raw body keypoints."""
    pose = Path(view["pose"])
    with h5py.File(pose) as h, h5py.File(pose.with_name("pose_raw.h5")) as g:
        t = h["timestamps"][:] + view["camera_offset_s"]
        index = np.flatnonzero((t > t0 - 0.6) & (t < t1 + 0.6))
        if len(index) < 30:
            return None
        sl = slice(index[0], index[-1] + 1)
        raw = g["keypoints/raw_xy"][sl, :23].astype(float)
        raw[g["keypoints/quality_confidence"][sl, :23] < min_conf] = np.nan
        clean = h["keypoints/clean_xy"][sl, :23].astype(float)
        lost = h["track_id"][sl] < 0
        raw[lost], clean[lost] = np.nan, np.nan
    return dict(t=t[sl], raw=keypoints.site_points(raw), clean=keypoints.site_points(clean), body=clean)


def metres_per_pixel(xy, height_m, fs=30.0):
    """Per-frame size of a pixel at the person, from the shoulder-to-ankle span of the cleaned keypoints (0.80 of stature)."""
    span = np.linalg.norm(xy[:, [5, 6]].mean(1) - xy[:, [15, 16]].mean(1), axis=1)
    ok = np.isfinite(span)
    if ok.mean() < 0.8:
        return None
    span = np.interp(np.arange(len(span)), np.flatnonzero(ok), span[ok])
    if len(span) > 30:
        span = sosfiltfilt(butter(2, 0.5, fs=fs, output="sos"), span)
    return 0.80 * height_m / span


def path_from_steps(step, scale=None):
    """Cumulative path of (T, 15, 2) steps (optionally times a per-frame scale); NaN steps stay NaN in the path."""
    s = step if scale is None else step * scale[:, None, None]
    path = np.cumsum(np.nan_to_num(s), axis=0)
    path[~np.isfinite(step)] = np.nan
    return path
