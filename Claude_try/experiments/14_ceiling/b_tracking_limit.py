"""14b. What limits image tracking above 3 Hz: the tracker, or the difference between what a camera sees and what a
strapped sensor feels?

Vertical translational acceleration at three trunk sites (lumbar, sternum, forehead), walking, TUG and sit-to-stand,
from the 30 Hz full-resolution tracks and from the worn sensors, band by band:
    video - video   two tracked patches against each other     (high if the tracker is precise and the trunk moves as one)
    worn - worn     two worn sensors against each other         (how alike two points of the trunk really are)
    video - worn    a patch against the sensor at the same site, and against the sensor at the other site
If two patches agree with each other much better than a patch agrees with its sensor, tracker noise is not the limit.
No fitting. Body model's own camera.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "13_translation"))
from a_image_vertical import corr, to_clip
import tracks
import vimu

warnings.filterwarnings("ignore")
OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/14_ceiling"
BANDS = {"0.5-1.5": (0.5, 1.5), "1.5-3": (1.5, 3.0), "3-4.5": (3.0, 4.5), "4.5-6": (4.5, 6.0)}
PAIRS = [(0, 1), (1, 2), (0, 2)]
G = 9.80665


def one(job):
    row, view = job
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    t = clip["video_t"]
    lk = tracks.load_lk(f"{row['clip_id']}__{view['camera']}")
    if lk is None:
        return []
    mpp = tracks.metres_per_pixel(lk["xy"], row["height_m"])
    if mpp is None:
        return []
    up = -tracks.path_from_steps(lk["step"], mpp)[:, :, 1]
    est, worn, ok = {}, {}, np.ones(len(t), bool)
    for i in (0, 1, 2):
        q, a = clip["real_quat"][i], clip["real_acc"][i]
        est[i] = to_clip(lk["t"], up[:, i], t)
        ok &= clip["real_valid"][i] & np.isfinite(a).all(1) & np.isfinite(q).all(1) & np.isfinite(est[i])
        worn[i] = Rotation.from_quat(np.nan_to_num(q[:, [1, 2, 3, 0]], nan=0.5)).apply(np.nan_to_num(a.astype(float)))[:, 2] - G
    sl = vimu.longest(ok)
    if sl.stop - sl.start < 4 * fs:
        return []
    rows, edge = [], int(0.5 * fs)
    for label, (lo, hi) in BANDS.items():
        sos = butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
        v = {i: np.gradient(np.gradient(sosfiltfilt(sos, est[i][sl] - est[i][sl].mean()), 1 / fs), 1 / fs)[edge:-edge] for i in est}
        w = {i: sosfiltfilt(sos, worn[i][sl] - worn[i][sl].mean())[edge:-edge] for i in worn}
        for i, j in PAIRS:
            rows.append(dict(band=label, pair=f"{vimu.NAMES[i]}-{vimu.NAMES[j]}", video_video=corr(v[i], v[j]), worn_worn=corr(w[i], w[j]),
                             video_worn_same=(corr(v[i], w[i]) + corr(v[j], w[j])) / 2, video_worn_other=(corr(v[i], w[j]) + corr(v[j], w[i])) / 2,
                             video_mean_worn_mean=corr(v[i] + v[j], w[i] + w[j])))
    return [x | dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"]) for x in rows]


if __name__ == "__main__":
    cat = vimu.catalog("evaluation")
    cat = cat[cat.task.isin(["walk", "tug", "sit_to_stand"])]
    main = tracks.views(main_only=True).set_index("clip_id")
    jobs = [(row, main.loc[row["clip_id"]].to_dict()) for row in cat.to_dict("records") if row["clip_id"] in main.index]
    with ProcessPoolExecutor(14) as pool:
        table = pd.DataFrame([x for part in pool.map(one, jobs, chunksize=4) for x in part])
    values = ["video_video", "worn_worn", "video_worn_same", "video_worn_other", "video_mean_worn_mean"]
    s = vimu.by_person(table, values, ["task", "pair", "band"])
    s.round(3).to_csv(OUT / "b_tracking_limit.csv", index=False)
    pd.set_option("display.width", 250)
    print("clips", table.clip_id.nunique(), "people", table.subject.nunique())
    print(s.pivot_table(index=["task", "pair"], columns="band", values=values)[values].round(2).to_string())
