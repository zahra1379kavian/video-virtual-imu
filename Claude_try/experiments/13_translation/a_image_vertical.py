"""13a. Which image measurement holds the fast translation, and does sampling rate or resolution limit it?

For every sensor site, the vertical translational acceleration is taken from
  body     the body model's 3D site position (the report's method 1)
  kp_clean the study's cleaned keypoints (5 Hz low-pass; the body model's input for most walking clips)
  kp_raw   the raw keypoints on every frame
  lk30     Lucas-Kanade patch tracks at 30 Hz on the full-resolution video (cached by the study, never used)
  at10     AllTracker at 10 Hz on a 320-pixel crop (the tracks behind the report)
Image paths are converted to metres with the person's pixel size, differentiated twice, and compared band by band
with the worn sensor's vertical translational acceleration (worn specific force rotated to the world with the
worn orientation, minus gravity). No fitting of any kind; the sign follows from geometry (image y points down).
Only the body model's own camera is used, so `body` and the image measurements see the same frames.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

import tracks
import vimu

warnings.filterwarnings("ignore")
OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/13_translation"
BANDS = {"0.5-1.5": (0.5, 1.5), "1.5-3": (1.5, 3.0), "3-4.5": (3.0, 4.5), "4.5-6": (4.5, 6.0), "3-6": (3.0, 6.0), "0.5-6": (0.5, 6.0)}
G = 9.80665


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-30))


def to_clip(t_src, y, t_dst, max_gap=0.12):
    """Cubic interpolation of a path onto the clip's samples; NaN outside support or across gaps."""
    ok = np.isfinite(y)
    if ok.sum() < 30:
        return np.full(len(t_dst), np.nan)
    ts = t_src[ok]
    out = CubicSpline(ts, y[ok])(t_dst)
    pos = np.searchsorted(ts, t_dst).clip(1, len(ts) - 1)
    bad = (t_dst < ts[0]) | (t_dst > ts[-1]) | (ts[pos] - ts[pos - 1] > max_gap)
    out[bad] = np.nan
    return out


def one(job):
    row, view = job
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    t = clip["video_t"]
    view_id = f"{row['clip_id']}__{view['camera']}"
    lk, at = tracks.load_lk(view_id), tracks.load_at(view_id)
    kp = tracks.load_keypoints(view, t[0], t[-1])
    if lk is None or kp is None or "body_pos" not in clip:
        return []
    mpp_lk = tracks.metres_per_pixel(lk["xy"], row["height_m"])
    mpp_kp = tracks.metres_per_pixel(kp["body"], row["height_m"])
    if mpp_lk is None or mpp_kp is None:
        return []
    paths = {}                                               # vertical path in metres, up positive, on the clip's samples
    up_lk = -tracks.path_from_steps(lk["step"], mpp_lk)[:, :, 1]
    for name in ("raw", "clean"):
        step = np.diff(kp[name], axis=0, prepend=kp[name][:1])
        step[0] = 0.0
        paths["kp_" + name] = (kp["t"], -tracks.path_from_steps(step, mpp_kp)[:, :, 1])
    paths["lk30"] = (lk["t"], up_lk)
    if at is not None:
        mpp_at = np.interp(at["t"], lk["t"], mpp_lk)
        step = at["step"].copy()
        step[0] = 0.0
        paths["at10"] = (at["t"], -tracks.path_from_steps(step, mpp_at)[:, :, 1])
    rows = []
    for i, name in enumerate(vimu.NAMES):
        qr, ar = clip["real_quat"][i], clip["real_acc"][i]
        ok = clip["real_valid"][i] & clip["body_valid"][i] & np.isfinite(ar).all(1) & (np.linalg.norm(np.nan_to_num(qr), axis=1) > 0.5)
        ok &= np.isfinite(clip["body_pos"][i]).all(1)
        est = {"body": clip["body_pos"][i][:, 2].astype(float)}
        for key, (ts, p) in paths.items():
            est[key] = to_clip(ts, p[:, i], t, max_gap=0.25 if key == "at10" else 0.12)
        for key in ("kp_raw", "kp_clean", "lk30"):
            ok &= np.isfinite(est[key])
        sl = vimu.longest(ok)
        if sl.stop - sl.start < 4 * fs:
            continue
        has_at = "at10" in est and np.isfinite(est["at10"][sl]).all()
        worn = Rotation.from_quat(qr[sl][:, [1, 2, 3, 0]]).apply(ar[sl].astype(float))[:, 2] - G
        edge = int(0.5 * fs)
        for label, (lo, hi) in BANDS.items():
            sos = butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
            w = sosfiltfilt(sos, worn - worn.mean())[edge:-edge]
            item = dict(site=name, band=label, worn_rms=float(w.std()), seconds=(sl.stop - sl.start) / fs)
            accs = {}
            for key, p in est.items():
                if key == "at10" and not has_at:
                    continue
                pos = sosfiltfilt(sos, p[sl] - p[sl].mean())
                a = np.gradient(np.gradient(pos, 1 / fs), 1 / fs)[edge:-edge]
                accs[key] = a
                item["r_" + key], item["ratio_" + key] = corr(a, w), float(a.std() / (w.std() + 1e-30))
            item["r_lk30_body"] = corr(accs["lk30"], accs["body"])
            z = lambda v: v / (v.std() + 1e-30)
            item["r_mean_lk30_body"] = corr(z(accs["lk30"]) + z(accs["body"]), w)
            item["r_mean_lk30_kpraw"] = corr(z(accs["lk30"]) + z(accs["kp_raw"]), w)
            rows.append(item)
    return [x | dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"], kind=row["kind"], camera=view["camera"],
                     px_per_mm=float(1e-3 / np.median(mpp_lk))) for x in rows]


if __name__ == "__main__":
    cat = vimu.catalog("evaluation")
    cat = cat[cat.task.ne("sway")]
    main = tracks.views(main_only=True).set_index("clip_id")
    jobs = [(row, main.loc[row["clip_id"]].to_dict()) for row in cat.to_dict("records") if row["clip_id"] in main.index]
    print("jobs", len(jobs), "of", len(cat), flush=True)
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 24) as pool:
        table = pd.DataFrame([x for part in pool.map(one, jobs, chunksize=4) for x in part])
    table["group"] = table.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
    table.to_pickle(vimu.PRIVATE / "13a_image_vertical.pkl")
    print("clips", table.clip_id.nunique(), "people", table.subject.nunique())
    values = [c for c in table.columns if c.startswith(("r_", "ratio_"))] + ["worn_rms", "px_per_mm"]
    by_site = vimu.by_person(table, values, ["task", "site", "band"])
    by_site.round(3).to_csv(OUT / "a_image_vertical_by_site.csv", index=False)
    by_group = vimu.by_person(table, values, ["task", "group", "band"])
    by_group.round(3).to_csv(OUT / "a_image_vertical_by_group.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["r_body", "r_kp_clean", "r_kp_raw", "r_lk30", "r_at10", "r_mean_lk30_body", "r_mean_lk30_kpraw", "ratio_body", "ratio_kp_raw", "ratio_lk30", "ratio_at10", "r_lk30_body", "people"]
    for band in ("0.5-1.5", "1.5-3", "3-4.5", "4.5-6"):
        print(f"\n=== band {band} Hz")
        print(by_group[by_group.band.eq(band)].set_index(["task", "group"])[cols].round(2).to_string())
