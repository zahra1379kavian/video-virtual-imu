"""13b. Track-anchored translation scored on three axes, and as a full accelerometer.

Translation in a gravity-aligned frame (as in 05a): vertical by plain correlation, horizontal after a cross-half
rotation about the vertical. The accelerometer is scored exactly like every other method (lib/vimu.waveform_rows).
Explore and development people only: settings are chosen here.

Variants
  body        the body model (report's method 1)
  kat         keypoint-anchored translation of experiment 05 (raw keypoints, 1 Hz cross-over, body camera)
  tat_x1      30 Hz full-resolution tracks, body camera, cross-over 1 Hz
  tat_x05     cross-over 0.5 Hz
  tat_x2      cross-over 2 Hz
  tat_all     all camera views, cross-over 1 Hz
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import keypoints as kp
import splits
import tat
import vimu

warnings.filterwarnings("ignore")
OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/13_translation"
G = np.array([0.0, 0.0, 9.80665])
BANDS = {"0.5-1.5": (0.5, 1.5), "1.5-3": (1.5, 3.0), "3-4.5": (3.0, 4.5), "4.5-6": (4.5, 6.0)}
SCORE_BANDS = dict(vimu.BANDS, b3_45=(3.0, 4.5), b45_6=(4.5, 6.0))
VARIANTS = {"tat_x1": (dict(crossover_hz=1.0), True), "tat_x05": (dict(crossover_hz=0.5), True),
            "tat_x2": (dict(crossover_hz=2.0), True), "tat_all": (dict(crossover_hz=1.0), False)}


def r(a, b):
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1e-30))


def horizontal_r(x, y):
    m = len(y) // 2
    halves = [slice(0, m), slice(m, len(y))]
    out = np.empty_like(x)
    for train, test in (halves, halves[::-1]):
        c = x[train].T @ y[train]
        angle = np.arctan2(c[0, 1] - c[1, 0], c[0, 0] + c[1, 1])
        rot = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        out[test] = x[test] @ rot
    return r(out, y)


def one(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    T = len(clip["t"])
    if T < 4 * fs or "body_pos" not in clip:
        return [], []
    pos = {"body": clip["body_pos"].astype(float)}
    support = {}
    try:
        pos["kat"] = kp.fuse(clip, row["clip_id"], dict(mode="pixel", crossover_hz=1.0, prior=0.15), only_main=True)["pos"]
    except Exception:
        pass
    for name, (params, main) in VARIANTS.items():
        try:
            out = tat.fuse(clip, row["clip_id"], params, only_main=main)
        except Exception as error:
            continue
        pos[name], support[name] = out["pos"], out["support"]
    axes_rows, wave_rows = [], []
    for i, site in enumerate(vimu.NAMES):
        q = clip["real_quat"][i]
        if not (np.isfinite(q).all() and clip["real_valid"][i].all() and np.isfinite(clip["real_acc"][i]).all()):
            continue
        worn = Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply(clip["real_acc"][i].astype(float)) - G
        acc = {name: np.gradient(np.gradient(p[i], 1 / fs, axis=0), 1 / fs, axis=0) for name, p in pos.items()}
        edge = int(0.5 * fs)
        for label, (lo, hi) in BANDS.items():
            w = vimu.band(worn, fs, lo, hi)[edge:-edge]
            for name, a in acc.items():
                v = vimu.band(a, fs, lo, hi)[edge:-edge]
                axes_rows.append(dict(site=site, band=label, variant=name, r_vertical=r(v[:, 2], w[:, 2]),
                                      r_horizontal=horizontal_r(v[:, :2], w[:, :2]),
                                      ratio_vertical=v[:, 2].std() / w[:, 2].std(),
                                      ratio_horizontal=np.sqrt(np.mean(v[:, :2] ** 2) / np.mean(w[:, :2] ** 2)),
                                      support=float(np.mean(support[name][i])) if name in support else 0.0))
    for name, p in pos.items():
        est = clip["body_acc"] if name == "body" else tat.accelerometer(clip, p)
        est = np.where(clip["body_valid"][:, :, None], est, np.nan)
        wave_rows += [x | dict(variant=name) for x in vimu.waveform_rows(clip, est, "acc", bands=SCORE_BANDS)]
    tag = dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"])
    return [x | tag for x in axes_rows], [x | tag for x in wave_rows]


if __name__ == "__main__":
    cat = vimu.catalog()
    split = splits.people()
    cat = cat[cat.subject.isin(split["explore"] + split["development"])]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 26) as pool:
        parts = list(pool.map(one, cat.to_dict("records"), chunksize=4))
    axes = pd.DataFrame([x for a, _ in parts for x in a])
    wave = pd.DataFrame([x for _, w in parts for x in w])
    group = dict(zip(vimu.NAMES, vimu.GROUP))
    axes["group"], wave["group"] = axes.site.map(group), wave.site.map(group)
    axes.to_pickle(vimu.PRIVATE / "13b_tat_axes.pkl")
    wave.to_pickle(vimu.PRIVATE / "13b_tat_wave.pkl")
    values = ["r_vertical", "r_horizontal", "ratio_vertical", "ratio_horizontal", "support"]
    s_axes = vimu.by_person(axes, values, ["task", "band", "group", "variant"])
    s_axes.round(3).to_csv(OUT / "b_tat_axes_by_group.csv", index=False)
    s_wave = vimu.by_person(wave, ["r", "r_fixed", "ratio"], ["task", "band", "group", "variant"])
    s_wave.round(3).to_csv(OUT / "b_tat_accelerometer_by_group.csv", index=False)
    pd.set_option("display.width", 260)
    order = ["body", "kat", "tat_x05", "tat_x1", "tat_x2", "tat_all"]
    for value in ("r_vertical", "r_horizontal"):
        print(f"\n=== translation, {value}")
        t = s_axes.pivot_table(index=["task", "group"], columns=["band", "variant"], values=value)
        for band in BANDS:
            print("-- band", band)
            print(t[band][[c for c in order if c in t[band].columns]].round(2).to_string())
    print("\n=== accelerometer in the sensor frame, r after cross-half rotation")
    t = s_wave.pivot_table(index=["task", "group"], columns=["band", "variant"], values="r")
    for band in ("full", "slow", "mid", "high", "b3_45", "b45_6"):
        print("-- band", band)
        print(t[band][[c for c in order if c in t[band].columns]].round(2).to_string())
    print("\n=== accelerometer amplitude ratio, full band")
    t = s_wave[s_wave.band.eq("full")].pivot_table(index=["task", "group"], columns="variant", values="ratio")
    print(t[[c for c in order if c in t.columns]].round(2).to_string())
