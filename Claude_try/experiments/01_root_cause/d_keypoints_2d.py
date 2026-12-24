"""Step 1d. Do the raw 2D keypoints hold trunk translation that the body model lost?

Walking clips, the body model's own camera. The vertical image coordinate of the hip centre
(and shoulder centre, head) is scaled to metres with the person's pixel height, differentiated
twice and compared with the worn sensor's vertical axis, band by band. The same comparison is
made for the body model's vertical axis. No fitting; correlation only (sign fixed by geometry:
image y points down, accelerometer z points up).
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import warnings

import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

import vimu

warnings.filterwarnings("ignore")
OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/01_root_cause"
BANDS = {"0.5-1.5": (0.5, 1.5), "1.5-3": (1.5, 3.0), "3-6": (3.0, 6.0), "0.5-6": (0.5, 6.0)}
POINTS = {"lumbar": ([11, 12], 0), "sternum": ([5, 6], 1), "forehead": ([0, 1, 2], 2)}


def r(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-30))


def one(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    pose = Path(row["pose"])
    raw = pose.with_name("pose_raw.h5")
    with h5py.File(pose) as h, h5py.File(raw) as g:
        t = h["timestamps"][:] + row["camera_offset_s"]          # camera clock -> reference clock
        index = np.flatnonzero((t > clip["video_t"][0] - 0.2) & (t < clip["video_t"][-1] + 0.2))
        if len(index) < 60:
            return []
        sl = slice(index[0], index[-1] + 1)
        t = t[sl]
        xy = g["keypoints/raw_xy"][sl].astype(float)
        conf = g["keypoints/quality_confidence"][sl]
        xy[h["track_id"][sl] < 0] = np.nan
    used = [0, 1, 2, 5, 6, 11, 12, 15, 16]
    good = np.isfinite(xy[:, used]).all(axis=(1, 2))
    if good.mean() < 0.9 or np.max(np.diff(t[good])) > 0.11 or t[good][0] > clip["video_t"][0] or t[good][-1] < clip["video_t"][-1]:
        return []
    t, xy, conf = t[good], xy[good], conf[good]
    # instantaneous pixel size of the person: shoulder centre to ankle centre, smoothed (about 0.8 of stature)
    span = np.linalg.norm(xy[:, [5, 6]].mean(1) - xy[:, [15, 16]].mean(1), axis=1)
    span = sosfiltfilt(butter(2, 0.5, fs=30, output="sos"), span)
    metres_per_px = 0.80 * float(row["height_m"]) / span
    rows = []
    for name, (points, site) in POINTS.items():
        y_px = xy[:, points, 1].mean(1)
        c = conf[:, points].min(1)
        if not (np.isfinite(y_px).all() and np.isfinite(metres_per_px).all()):
            continue
        y_m = CubicSpline(t, -y_px * metres_per_px)(clip["video_t"])      # up is positive
        worn, virt = clip["real_acc"][site][:, 2], clip["body_acc"][site][:, 2]
        ok = clip["real_valid"][site] & clip["body_valid"][site] & np.isfinite(worn) & np.isfinite(virt)
        s = vimu.longest(ok)
        if s.stop - s.start < 4 * fs:
            continue
        for label, (lo, hi) in BANDS.items():
            sos = butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
            pos = sosfiltfilt(sos, y_m[s])
            acc2d = np.gradient(np.gradient(pos, 1 / fs), 1 / fs)
            w, v = sosfiltfilt(sos, worn[s] - worn[s].mean()), sosfiltfilt(sos, virt[s] - virt[s].mean())
            edge = int(0.5 * fs)
            a, w, v = acc2d[edge:-edge], w[edge:-edge], v[edge:-edge]
            rows.append(dict(site=name, band=label, r_keypoint=r(a, w), r_body=r(v, w),
                             ratio_keypoint=a.std() / w.std(), ratio_body=v.std() / w.std(),
                             r_keypoint_body=r(a, v), confidence=float(np.median(c)), height_px=float(np.median(span) / 0.8)))
    return [x | dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"]) for x in rows]


if __name__ == "__main__":
    import followup
    import reconstruct_virtual_imus as m

    rows = followup.catalog()
    rows = rows[rows.cohort.eq("evaluation") & rows.task.isin(["walk", "tug"])]
    jobs = []
    for row in rows.to_dict("records"):
        _, frames = m.cameras(row)
        view = frames[frames.camera == row["camera"]]
        if len(view) != 1:
            continue
        jobs.append(dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"], height_m=row["height_m"],
                         pose=view.pose.iloc[0], camera_offset_s=float(view.camera_offset_s.iloc[0])))
    print("jobs", len(jobs), "of", len(rows))
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        table = pd.DataFrame([x for part in pool.map(one, jobs, chunksize=8) for x in part])
    table.to_pickle(vimu.PRIVATE / "01d_keypoints_2d.pkl")
    print("clips scored", table.clip_id.nunique(), "people", table.subject.nunique())
    summary = vimu.by_person(table, ["r_keypoint", "r_body", "ratio_keypoint", "ratio_body", "r_keypoint_body"], ["task", "site", "band"])
    summary.round(3).to_csv(OUT / "d_keypoints_2d_vertical.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(2).to_string())
