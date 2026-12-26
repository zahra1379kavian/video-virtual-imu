"""Step A. Five-camera inventory for the moving-task clips, and a coarse clock offset for every camera from video alone.

A recording is one task of one participant. Each camera's task video has its own clock (cuts differ by up to
about 2 s); the study knows the offset to the reference camera only for part of the cameras. Here the offset of
every camera to the reference camera is estimated from the 2D keypoints: vertical speed of the shoulder centre and of the
pelvis in body lengths per second, 0.3-3 Hz, normalised cross-correlation over +-6 s on the whole task video.
Known offsets (the study's) are kept as a check, not used.
Outcome: the keypoint offsets are reliable in sit-to-stand only (95-100% within 0.15 s of the study's); in walking and
TUG they land a step or a stride away. Later steps do not use them: step C estimates the offsets from the tracks.

Output: private/checks/inventory.csv (one row per clip and camera), private/checks/coarse_offsets.csv.
No worn data is read.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

import tracks  # noqa: E402
import vimu  # noqa: E402

OUT = vimu.PRIVATE / "checks"
CAMERAS = ["ch1", "ch2", "ch3", "ch4", "ch5"]
FS, SPAN = 30.0, 180


def pose_folder(known_pose, camera):
    p = Path(known_pose)
    return p.parents[2] / camera / p.parent.name


def descriptor(folder):
    path = folder / "pose_clean.h5"
    if not path.is_file():
        return None
    with h5py.File(path) as h:
        t = h["timestamps"][:]
        xy = h["keypoints/clean_xy"][:, :17].astype(float)
        xy[h["track_id"][:] < 0] = np.nan
    sh, hip = np.nanmean(xy[:, [5, 6]], axis=1), np.nanmean(xy[:, [11, 12]], axis=1)
    ok = np.isfinite(xy[:, [5, 6, 11, 12]]).all((1, 2))
    size = np.linalg.norm(sh - hip, axis=1)
    grid = np.arange(0.0, t[-1], 1 / FS)
    if ok.sum() < 90:
        return dict(t=t, ok=ok, d=None, grid=grid)
    out = []
    pos = np.searchsorted(t[ok], grid).clip(1, ok.sum() - 1)
    near = (t[ok][pos] - t[ok][pos - 1] < 0.12) & (grid >= t[ok][0]) & (grid <= t[ok][-1])
    scale = np.interp(grid, t[ok], size[ok])
    sos = butter(2, [0.3, 3.0], btype="bandpass", fs=FS, output="sos")
    for p in (sh, hip):
        y = np.interp(grid, t[ok], p[ok, 1])
        v = sosfiltfilt(sos, np.gradient(y, 1 / FS) / scale)
        out.append(np.where(near, v, np.nan))
    return dict(t=t, ok=ok, d=np.array(out), grid=grid)


def ncc(a, b):
    """a(t) ~ b(t - lag): normalised cross-correlation of (k, Na) and (k, Nb) over lags, NaN-aware."""
    lags = np.arange(-SPAN, SPAN + 1)
    score = np.full(len(lags), np.nan)
    na, nb = a.shape[1], b.shape[1]
    for i, lag in enumerate(lags):
        lo, hi = max(0, lag), min(na, nb + lag)
        if hi - lo < 150:
            continue
        x, y = a[:, lo:hi], b[:, lo - lag:hi - lag]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 300:
            continue
        x, y = np.where(m, x, 0.0), np.where(m, y, 0.0)
        score[i] = np.sum(x * y) / np.sqrt(np.sum(x * x) * np.sum(y * y) + 1e-30)
    return lags, score


def recording(job):
    subject, task, reference, known_pose = job
    desc = {c: descriptor(pose_folder(known_pose, c)) for c in CAMERAS}
    rows = []
    ref = desc[reference]
    for c in CAMERAS:
        d = desc[c]
        row = dict(subject=subject, task=task, reference_camera=reference, camera=c, has_pose=d is not None,
                   coarse_offset_s=np.nan, coarse_peak=np.nan, coarse_second=np.nan,
                   seen_fraction=float(d["ok"].mean()) if d is not None else 0.0)
        if c == reference:
            row.update(coarse_offset_s=0.0, coarse_peak=1.0, coarse_second=0.0)
        elif d is not None and d["d"] is not None and ref is not None and ref["d"] is not None:
            lags, score = ncc(ref["d"], d["d"])
            if np.isfinite(score).any():
                k = int(np.nanargmax(score))
                far = np.abs(lags - lags[k]) > 6                      # best competing peak more than 0.2 s away
                row.update(coarse_offset_s=lags[k] / FS, coarse_peak=float(score[k]),
                           coarse_second=float(np.nanmax(np.where(far, score, np.nan))))
        rows.append(row)
    return rows, {c: (d["t"], d["ok"]) for c, d in desc.items() if d is not None}, (subject, task, reference)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cat = vimu.catalog()
    cat = cat[cat.task.ne("sway")].reset_index(drop=True)
    views = tracks.views()
    pose_of = views.drop_duplicates("clip_id").set_index("clip_id").pose.to_dict()
    cat["known_pose"] = cat.clip_id.map(pose_of)
    cat = cat[cat.known_pose.notna()]
    jobs = cat.drop_duplicates(["subject", "task", "reference_camera"])[["subject", "task", "reference_camera", "known_pose"]]
    jobs = [tuple(r) for r in jobs.itertuples(index=False)]
    offsets, vis = [], {}
    with ProcessPoolExecutor(24) as pool:
        for rows, seen, key in pool.map(recording, jobs):
            offsets.extend(rows)
            vis[key] = seen
    offsets = pd.DataFrame(offsets)
    known = views.merge(cat[["clip_id", "reference_camera"]], on="clip_id")
    known = known.groupby(["subject", "task", "reference_camera", "camera"]).agg(
        known_offset_s=("camera_offset_s", "median"), known_uncertainty_s=("clock_uncertainty_s", "median")).reset_index()
    offsets = offsets.merge(known, on=["subject", "task", "reference_camera", "camera"], how="left")
    offsets.to_csv(OUT / "coarse_offsets.csv", index=False)
    lookup = offsets.set_index(["subject", "task", "reference_camera", "camera"])
    rows = []
    for r in cat.itertuples(index=False):
        for c in CAMERAS:
            o = lookup.loc[(r.subject, r.task, r.reference_camera, c)]
            folder = pose_folder(r.known_pose, c)
            row = dict(clip_id=r.clip_id, subject=r.subject, task=r.task, camera=c, body_camera=r.camera,
                       reference_camera=r.reference_camera, start_s=r.paired_start_s, end_s=r.paired_end_s,
                       pose=str(folder / "pose_clean.h5"), known_offset_s=o.known_offset_s,
                       known_uncertainty_s=o.known_uncertainty_s, coarse_offset_s=o.coarse_offset_s,
                       coarse_peak=o.coarse_peak, coarse_second=o.coarse_second, torso_fraction=0.0, video="")
            seen = vis[(r.subject, r.task, r.reference_camera)].get(c)
            offset = o.known_offset_s if np.isfinite(o.known_offset_s) else o.coarse_offset_s
            if seen is not None and np.isfinite(offset):
                t, ok = seen
                inside = (t + offset >= r.paired_start_s) & (t + offset <= r.paired_end_s)
                row["torso_fraction"] = float(ok[inside].mean()) if inside.any() else 0.0
                meta = folder / "metadata.json"
                if meta.is_file():
                    row["video"] = json.loads(meta.read_text()).get("source_video", "")
            rows.append(row)
    inv = pd.DataFrame(rows)
    inv.to_csv(OUT / "inventory.csv", index=False)
    print(len(inv), "rows;", len(offsets), "recording-cameras")


if __name__ == "__main__":
    main()
