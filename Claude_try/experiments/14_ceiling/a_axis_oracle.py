"""14a. Which axis of the translation holds the error? Oracle substitution, one axis at a time.

Everything is done with the WORN orientation, so only translation differs (the "perfect orientation" case of 01c).
The body model's translational acceleration (world frame, heading aligned to the worn world frame by a cross-half
rotation about the vertical) then gets one component replaced by the worn sensor's:
    vertical     along gravity
    lateral      horizontal, across the camera's viewing direction (seen in the image)
    depth        horizontal, along the camera's viewing direction (not seen by one camera)
    image plane  vertical and lateral together: what a perfect tracker in one camera could measure; scored with the
                 body model's depth component kept, and with that component removed above 1 Hz
and the result is scored against the worn accelerometer in the worn sensor frame (no further fitting).
Also reported, with no worn data: the body model's acceleration amplitude along each of these axes, next to the worn
amplitude vertically and horizontally. Diagnostic (uses worn data); body model's own camera only.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import tat
import vimu

warnings.filterwarnings("ignore")
OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/14_ceiling"
UP = np.array([0.0, 0.0, 9.80665])
BANDS = {"full": (0.1, 6.0), "0.1-1": (0.1, 1.0), "1-3": (1.0, 3.0), "3-6": (3.0, 6.0)}


def heading(x, y):
    """2x2 rotation Q minimising ||x Q - y|| for horizontal row vectors."""
    c = x.T @ y
    angle = np.arctan2(c[0, 1] - c[1, 0], c[0, 0] + c[1, 1])
    return np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])


def one(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    if "body_pos" not in clip or len(clip["t"]) < 4 * fs:
        return []
    axes = tat.main_camera(clip, row["clip_id"])
    if axes is None:
        return []
    view = np.cross(axes[:, 0], axes[:, 1])                       # camera viewing direction in the body model's world
    view[:, 2] = 0.0
    norm = np.linalg.norm(view, axis=1, keepdims=True)
    if np.median(norm) < 0.5:                                    # camera looks steeply down: no horizontal depth axis
        return []
    depth = (view / np.maximum(norm, 1e-6))[:, :2]               # horizontal unit vector, (T, 2)
    lateral = np.column_stack([-depth[:, 1], depth[:, 0]])
    rows = []
    for i, name in enumerate(vimu.NAMES):
        q, f = clip["real_quat"][i], clip["real_acc"][i].astype(float)
        ok = clip["real_valid"][i] & clip["body_valid"][i] & np.isfinite(f).all(1) & np.isfinite(q).all(1)
        if not ok.all():
            continue
        rot = Rotation.from_quat(q[:, [1, 2, 3, 0]])
        worn = rot.apply(f) - UP                                  # worn translation, worn world frame
        virt = np.gradient(np.gradient(clip["body_pos"][i].astype(float), 1 / fs, axis=0), 1 / fs, axis=0)
        wb, vb = vimu.band(worn, fs, 0.1, 6), vimu.band(virt, fs, 0.1, 6)
        m = len(wb) // 2
        halves = [slice(0, m), slice(m, len(wb))]
        worn_in_virtual = np.empty((len(wb), 2))                  # worn horizontal translation in the body model's heading
        for train, test in (halves, halves[::-1]):
            worn_in_virtual[test] = worn[test, :2] @ heading(vb[train, :2], wb[train, :2]).T
        back = lambda a, test, train: a[test] @ heading(vb[train, :2], wb[train, :2])
        mixes = {"video": virt.copy()}
        v = virt.copy(); v[:, 2] = worn[:, 2]; mixes["vertical"] = v
        for label, unit in (("lateral", lateral), ("depth", depth)):
            v = virt.copy()
            gap = np.einsum("ti,ti->t", worn_in_virtual - virt[:, :2], unit)
            v[:, :2] += gap[:, None] * unit
            mixes[label] = v
        v = virt.copy(); v[:, :2] = worn_in_virtual; mixes["lateral+depth"] = v
        # a perfect single camera: vertical and lateral from the worn sensor, depth from the body model ...
        gap = np.einsum("ti,ti->t", worn_in_virtual - virt[:, :2], lateral)
        v = virt.copy(); v[:, 2] = worn[:, 2]; v[:, :2] += gap[:, None] * lateral; mixes["image plane"] = v
        # ... or with the body model's depth component removed above 1 Hz (no information along the viewing direction)
        fast = vimu.band(virt, fs, 1.0, 60.0)
        cut = np.einsum("ti,ti->t", fast[:, :2], depth)
        w = v.copy(); w[:, :2] -= cut[:, None] * depth; mixes["image plane, no fast depth"] = w
        w = virt.copy(); w[:, :2] -= cut[:, None] * depth; mixes["video, no fast depth"] = w
        amp = {}
        for label, (lo, hi) in BANDS.items():
            vv, ww = vimu.band(virt, fs, lo, hi), vimu.band(worn, fs, lo, hi)
            amp[label] = dict(virt_vertical=vv[:, 2].std(), virt_lateral=np.einsum("ti,ti->t", vv[:, :2], lateral).std(),
                              virt_depth=np.einsum("ti,ti->t", vv[:, :2], depth).std(), worn_vertical=ww[:, 2].std(),
                              worn_horizontal=np.sqrt((ww[:, :2] ** 2).mean()))
        for mix, a in mixes.items():
            world = np.empty_like(a)
            world[:, 2] = a[:, 2]
            for train, test in (halves, halves[::-1]):
                world[test, :2] = back(a[:, :2], test, train)
            est = rot.inv().apply(world + UP)
            for label, (lo, hi) in BANDS.items():
                s = vimu.scores(vimu.band(est, fs, lo, hi), vimu.band(f, fs, lo, hi))
                rows.append(dict(site=name, band=label, oracle=mix, r=s["r"], ratio=s["ratio"], **amp[label]))
    return [x | dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"]) for x in rows]


if __name__ == "__main__":
    cat = vimu.catalog("evaluation")
    cat = cat[cat.task.ne("sway")]
    with ProcessPoolExecutor(14) as pool:
        table = pd.DataFrame([x for part in pool.map(one, cat.to_dict("records"), chunksize=4) for x in part])
    table["group"] = table.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
    table.to_pickle(vimu.PRIVATE / "14a_axis_oracle.pkl")
    print("clips", table.clip_id.nunique(), "people", table.subject.nunique())
    s = vimu.by_person(table, ["r", "ratio"], ["task", "band", "group", "oracle"])
    s.round(3).to_csv(OUT / "a_axis_oracle_by_group.csv", index=False)
    amp_cols = ["virt_vertical", "virt_lateral", "virt_depth", "worn_vertical", "worn_horizontal"]
    amp = vimu.by_person(table[table.oracle.eq("video")], amp_cols, ["task", "band", "group"])
    amp.round(3).to_csv(OUT / "a_axis_amplitude_by_group.csv", index=False)
    pd.set_option("display.width", 250)
    order = ["video", "video, no fast depth", "vertical", "lateral", "depth", "lateral+depth", "image plane", "image plane, no fast depth"]
    t = s.pivot_table(index=["task", "group"], columns=["band", "oracle"], values="r")
    for band in BANDS:
        print("=== accelerometer r with one worn translation component swapped in, band", band)
        print(t[band][order].round(2).to_string())
    for band in ("1-3", "3-6"):
        print("=== translational acceleration amplitude (m/s^2), band", band)
        print(amp[amp.band.eq(band)].set_index(["task", "group"])[amp_cols].round(2).to_string())
