"""Step 1e. Is the body model's own leg pose a better source of trunk translation than its global track?

During single support the stance foot does not move, so the pelvis position follows from the stance
leg's joint angles alone (pelvis minus stance ankle), without the body model's regressed global
translation. We compare the vertical acceleration of the lumbar sensor from
  global   the body model's global trajectory (what the pipeline uses)
  stance   pelvis height above the lower ankle (joint angles only)
with the worn lumbar sensor's vertical axis, walking clips, by band. Correlation only.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

import splits
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/01_root_cause"
BANDS = {"0.5-1.5": (0.5, 1.5), "1.5-3": (1.5, 3.0), "3-6": (3.0, 6.0), "0.5-6": (0.5, 6.0)}
ANKLES = [7, 8]


def r(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b) + 1e-30))


def one(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    joints = clip["body_joints"].astype(float)              # (T, 22, 3), z up
    worn = clip["real_acc"][0][:, 2].astype(float)
    virt = clip["body_acc"][0][:, 2].astype(float)
    if len(worn) < 4 * fs:
        return []
    pelvis_z = joints[:, 0, 2]
    ankle_z = joints[:, ANKLES, 2]
    # soft minimum over the two ankles so the hand-over between stance legs is smooth
    w = np.exp(-(ankle_z - ankle_z.min(1, keepdims=True)) / 0.01)
    stance_z = pelvis_z - (w * ankle_z).sum(1) / w.sum(1)
    foot_slide = np.abs(np.gradient(ankle_z.min(1), 1 / fs))
    rows = []
    for label, (lo, hi) in BANDS.items():
        sos = butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
        acc = lambda p: np.gradient(np.gradient(sosfiltfilt(sos, p), 1 / fs), 1 / fs)
        w_f = sosfiltfilt(sos, worn - worn.mean())
        v_f = sosfiltfilt(sos, virt - virt.mean())
        edge = int(0.5 * fs)
        cut = lambda a: a[edge:-edge]
        g, s = cut(acc(pelvis_z)), cut(acc(stance_z))
        rows.append(dict(band=label, r_sensor=r(cut(v_f), cut(w_f)), r_global=r(g, cut(w_f)), r_stance=r(s, cut(w_f)),
                         r_mean=r(g / g.std() + s / s.std(), cut(w_f)),
                         ratio_global=g.std() / cut(w_f).std(), ratio_stance=s.std() / cut(w_f).std(), r_global_stance=r(g, s),
                         stance_ankle_speed=float(np.median(foot_slide))))
    return [x | dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"]) for x in rows]


if __name__ == "__main__":
    cat = vimu.catalog()
    split = splits.people()
    cat = cat[cat.subject.isin(split["explore"] + split["development"]) & cat.task.isin(["walk", "tug"])]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        table = pd.DataFrame([x for part in pool.map(one, cat.to_dict("records"), chunksize=8) for x in part])
    summary = vimu.by_person(table, ["r_sensor", "r_global", "r_stance", "r_mean", "ratio_global", "ratio_stance", "r_global_stance", "stance_ankle_speed"], ["task", "band"])
    summary.round(3).to_csv(OUT / "e_stance_leg_vertical.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(2).to_string())
