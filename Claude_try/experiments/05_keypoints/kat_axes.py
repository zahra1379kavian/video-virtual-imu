"""Experiment 05a. Does keypoint-anchored translation improve the translational acceleration, and on which axis?

Translation is compared in a gravity-aligned frame so that no rotation has to be fitted for the vertical
axis: worn translation = R_worn * specific force - g (vendor orientation), virtual translation = second
derivative of the site position. Vertical: plain correlation. Horizontal: correlation after a cross-half
rotation about the vertical (the two headings are unrelated).

Variants (no fitting to worn sensors anywhere):
  body          the body model's own track
  pixel_main    fast image motion of the body model's camera, pixels / scale
  metric_main   same camera, metric offset from the image centre (perspective drift removed)
  metric_all    all usable cameras
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import keypoints as kp
import splits
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/05_keypoints"
G = np.array([0.0, 0.0, 9.80665])
BANDS = {"0.3-1": (0.3, 1.0), "1-3": (1.0, 3.0), "3-6": (3.0, 6.0), "0.3-6": (0.3, 6.0)}
VARIANTS = {"pixel_main": dict(params=dict(mode="pixel"), only_main=True),
            "metric_main": dict(params=dict(mode="metric"), only_main=True),
            "metric_all": dict(params=dict(mode="metric"), only_main=False),
            "pixel_all": dict(params=dict(mode="pixel"), only_main=False)}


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
    if T < 4 * fs:
        return []
    tracks = {"body": clip["body_pos"].astype(float)}
    support = {}
    for name, kw in VARIANTS.items():
        out = kp.fuse(clip, row["clip_id"], **kw)
        tracks[name], support[name] = out["pos"], out["support"]
    rows = []
    for i, site in enumerate(vimu.NAMES):
        q = clip["real_quat"][i]
        if not (np.isfinite(q).all() and clip["real_valid"][i].all()):
            continue
        worn = Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply(clip["real_acc"][i].astype(float)) - G
        acc = {name: np.gradient(np.gradient(p[i], 1 / fs, axis=0), 1 / fs, axis=0) for name, p in tracks.items()}
        for label, (lo, hi) in BANDS.items():
            w = vimu.band(worn, fs, lo, hi)
            edge = int(0.5 * fs)
            for name, a in acc.items():
                v = vimu.band(a, fs, lo, hi)
                rows.append(dict(site=site, band=label, variant=name, r_vertical=r(v[edge:-edge, 2], w[edge:-edge, 2]),
                                 r_horizontal=horizontal_r(v[edge:-edge, :2], w[edge:-edge, :2]),
                                 ratio_vertical=v[edge:-edge, 2].std() / w[edge:-edge, 2].std(),
                                 ratio_horizontal=np.sqrt(np.mean(v[edge:-edge, :2] ** 2) / np.mean(w[edge:-edge, :2] ** 2)),
                                 views=float(np.mean(support[name][i])) if name in support else 0.0))
    return [x | dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"]) for x in rows]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cat = vimu.catalog()
    split = splits.people()
    cat = cat[cat.subject.isin(split["explore"] + split["development"])]
    if len(sys.argv) > 2:
        cat = cat.groupby("task", group_keys=False).apply(lambda g: g.sample(min(len(g), int(sys.argv[2])), random_state=0))
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        table = pd.DataFrame([x for part in pool.map(one, cat.to_dict("records"), chunksize=4) for x in part])
    table["group"] = table.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
    table.to_pickle(vimu.PRIVATE / "05a_kat_axes.pkl")
    values = ["r_vertical", "r_horizontal", "ratio_vertical", "ratio_horizontal", "views"]
    vimu.by_person(table, values, ["task", "band", "site", "variant"]).round(3).to_csv(OUT / "kat_axes_by_site.csv", index=False)
    summary = vimu.by_person(table, values, ["task", "band", "group", "variant"])
    summary.round(3).to_csv(OUT / "kat_axes_by_group.csv", index=False)
    pd.set_option("display.width", 250)
    for band in ("1-3", "0.3-1", "0.3-6"):
        print(f"\n=== band {band} Hz: r vertical | r horizontal | ratio vertical")
        s = summary[summary.band.eq(band)]
        print(pd.concat([s.pivot_table(index=["task", "group"], columns="variant", values=v).round(2) for v in ("r_vertical", "r_horizontal", "ratio_vertical")],
                        axis=1, keys=["r_vert", "r_horiz", "ratio_vert"]).to_string())
