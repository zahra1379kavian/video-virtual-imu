"""Shared loaders for the rotation and depth experiments (steps D and E)."""
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

import keypoints as kp  # noqa: E402
import sync  # noqa: E402
import vimu  # noqa: E402

OUT = vimu.PRIVATE / "checks"
G = 9.80665
SEGMENT_OF = {"lumbar": 2, "sternum": 1, "forehead": 0, "thigh_L": 7, "thigh_R": 8, "shank_L": 9, "shank_R": 10,
              "upperarm_L": 3, "upperarm_R": 4, "wrist_L": 5, "wrist_R": 6}      # site -> whole-segment index of step B
CAMERAS = os.environ.get("CHECK_CAMERAS", "validated")             # "validated" or "anchored" (study offsets only)
TAG = "" if CAMERAS == "validated" else "_" + CAMERAS               # suffix of result files for the sensitivity run
_VIEWS = None


def views():
    """One row per usable camera view of a clip: clip_id, camera, main, offset_s (camera time + offset = reference time)."""
    global _VIEWS
    if _VIEWS is None:
        inv = pd.read_csv(OUT / "inventory.csv")
        done = {p.stem for p in (OUT / "tracks").glob("*.npz")}
        inv = inv[[f"{c}__{k}" in done for c, k in zip(inv.clip_id, inv.camera)]].copy()
        inv["main"] = inv.camera.eq(inv.body_camera)
        s = accepted(pd.read_csv(OUT / "sync_cameras.csv"))
        off = s.set_index(["subject", "task", "body_camera", "camera"]).offset_s
        inv["offset_s"] = [r.known_offset_s if r.main else off.get((r.subject, r.task, r.body_camera, r.camera), np.nan)
                           for r in inv.itertuples()]
        _VIEWS = inv[inv.offset_s.notna()][["clip_id", "subject", "task", "camera", "main", "offset_s"]]
    return _VIEWS


def accepted(s):
    """Camera clocks that may be used (step C, c_validate.py). Fixed on video data only.

    anchored  the study read the camera's on-screen clock; the offset is refined within +-0.35 s on the tracks and
              kept when the refinement is clear (peak r >= 0.3, shift <= 0.2 s).
    blind     no study offset; the +-2.5 s search is kept when its best peak stands clear of every other peak:
              margin >= 0.15, or >= 0.05 in walking (many passes pooled). Run blind on the 146 anchored cameras this
              rule keeps 59 and all 59 agree with the anchored offset within 0.05 s (sit-to-stand 22 of 22, walking
              20 of 20, turn 14 of 14, TUG 3 of 3); without the rule only 74% agree (walking 77%, TUG 55%).
    """
    margin = s.peak - s.second
    anchored = s.source.eq("refined") & (s.narrow_peak >= 0.3) & (s.narrow_lag_s.abs() <= 0.2)
    blind = s.source.eq("blind") & (s.peak >= 0.3) & ((margin >= 0.15) | (s.task.eq("walk") & (margin >= 0.05)))
    blind &= s.wide_lag_s.abs() <= 2.2                                 # not at the edge of the search
    return s[anchored | (blind & (CAMERAS == "validated"))]


def load_tracks(clip_id, camera, offset):
    """Tracks of one view with frame times on the reference clock.

    Left/right keypoint labels are used as given. They were checked on 254 views against the body model: the camera
    fitted with the labels as given has the lower residual in 98-99% of views, body-model camera or not. (Limb patches
    of two opposite views do move alike only after exchanging sides, but that is geometry, not labelling: the cameras
    look down by 11-25 degrees, so a swinging hand's forward motion shows up as image-vertical motion of opposite
    sign in opposite views.)
    """
    with np.load(OUT / "tracks" / f"{clip_id}__{camera}.npz") as f:
        d = {k: f[k] for k in f.files}
    for k in ("deltas", "seg", "xy"):
        d[k] = d[k].astype(float)
    d["fps"] = float(d["fps"])
    d["t"] = d["camera_times"] + offset                               # frame times on the reference clock
    d["t_step"] = d["t"] - 0.5 / d["fps"]                              # a step belongs to the middle of its interval
    d["background"] = np.nan_to_num(np.nanmedian(d["deltas"][:, 15:, :2], axis=1))
    return d


def camera(clip, tr):
    """Local scaled-orthographic camera of one view on the clip's samples: pixels per metre (T,), image axes (T, 2, 3)
    and viewing direction (T, 3) in the body model's world frame, fitted to the body model's own 3D site layout."""
    t, fs = clip["video_t"].astype(float), float(clip["fs"])
    world = clip["body_pos"].astype(float).transpose(1, 0, 2)
    image = kp.resample(tr["t"], kp.site_points(tr["xy"].astype(float)), t, 0.12)
    cam = kp.camera_axes(world, image, fs, 1.5, 0.25)
    if cam is None:
        return None
    scale, axes = cam
    x = np.linspace(-1, 1, len(t))
    seen = np.isfinite(image).all(2).sum(1) >= 6
    if seen.sum() < 0.3 * len(t):
        return None
    order = min(3, max(1, int((t[-1] - t[0]) / 3)))
    depth = np.polyval(np.polyfit(x[seen], 1.0 / scale[seen], order), x)   # distance changes slowly: keep a smooth trend
    forward = np.cross(axes[:, 0], axes[:, 1])
    forward /= np.linalg.norm(forward, axis=1, keepdims=True) + 1e-12
    return dict(scale=1.0 / np.clip(depth, 1e-6, None), axes=axes, forward=forward, seen=seen)


def to_clip(t_src, y, t_dst, max_gap=0.12):
    return sync.to_clip(t_src, y, t_dst, max_gap)


def despike(x, k=12.0):
    x = x.copy()
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) + 1e-12
    x[np.abs(x - med) > k * 1.4826 * mad] = np.nan
    return x


def roll(x, lag):
    """Delay a video-derived signal by lag samples (the recording's video-to-IMU clock offset); edges become NaN."""
    if not lag:
        return x
    x = np.roll(x.astype(float), lag, axis=0)
    if lag > 0:
        x[:lag] = np.nan
    else:
        x[lag:] = np.nan
    return x


def filled(x):
    x = np.array(x, float, copy=True)
    flat = x.reshape(len(x), -1)
    idx = np.arange(len(x))
    for a in range(flat.shape[1]):
        ok = np.isfinite(flat[:, a])
        flat[:, a] = np.interp(idx, idx[ok], flat[ok, a]) if ok.sum() > 1 else 0.0
    return flat.reshape(x.shape)


def highpass(x, fs, cut):
    return sosfiltfilt(butter(2, cut, btype="highpass", fs=fs, output="sos"), x - x.mean(axis=0), axis=0)


def lowpass(x, fs, cut, order=4):
    return sosfiltfilt(butter(order, cut, fs=fs, output="sos"), x, axis=0)


def ramp(valid, fs, seconds=0.2):
    """0/1 validity -> weight that fades in and out, so a view that appears or is lost is not a step."""
    w = valid.astype(float)
    n = int(seconds * fs)
    if n > 1:
        kernel = np.hanning(2 * n + 1)
        w = np.minimum(w, np.convolve(w, kernel / kernel.sum(), mode="same"))
        w = np.clip(2 * w - 1, 0, 1)
    return w


def quat(q):
    """Rotation (sensor to world) from the cache's wxyz quaternions; invalid rows become identity."""
    q = np.asarray(q, float)
    bad = ~np.isfinite(q).all(1) | (np.linalg.norm(q, axis=1) < 0.5)
    q = np.where(bad[:, None], np.array([1.0, 0, 0, 0]), q)
    return Rotation.from_quat(q[:, [1, 2, 3, 0]]), ~bad


def corr(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / den) if den > 1e-20 else np.nan


def person_table(table, values, keys):
    """Median within person, then mean over people, with a bootstrap interval over people."""
    people = table.groupby(keys + ["subject"], observed=True)[values].median().reset_index()
    rows = []
    rng = np.random.default_rng(20261225)
    for key, part in people.groupby(keys, observed=True):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row["people"] = len(part)
        for v in values:
            x = part[v].dropna().to_numpy()
            if not len(x):
                continue
            boot = rng.choice(x, (2000, len(x))).mean(1)
            row[v] = x.mean()
            row[v + "_lo"], row[v + "_hi"] = np.quantile(boot, [0.025, 0.975])
        rows.append(row)
    return pd.DataFrame(rows)
