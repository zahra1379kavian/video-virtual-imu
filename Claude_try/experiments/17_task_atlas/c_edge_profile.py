"""17c. How far into a clip does the larger error at its ends reach?

Accelerometer and gyroscope error of the body model after the mount rotation (`v4_c_mount`, worn frame, no fitting to
the clip, 0.1-6 Hz), as a share of the worn RMS of the whole clip, by distance from the nearer end of the clip.
Explore people, moving tasks, clips of at least 6 s; targets with the clock offset removed.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

import dataset
import splits
import stages
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/17_task_atlas"
EDGES = [0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]
DATA = None


def one(index):
    d = DATA[index]
    fs, n = d["fs"], len(d["y_dyn"])
    pred = stages.read_dyn("v4_c_mount", d["clip_id"])
    if pred is None or n < 6 * fs or d["task"] == "sway":
        return []
    t = np.minimum(np.arange(n), n - 1 - np.arange(n)) / fs
    rows = []
    for k, signal in enumerate(("acc", "gyr")):
        sl = slice(45 * k, 45 * k + 45)
        y, ok = vimu.band(d["y_dyn"][:, sl].astype(float), fs, 0.1, 6), d["mask"][:, sl]
        err = (vimu.band(pred[:, sl], fs, 0.1, 6) - y) ** 2 * ok
        scale = (y ** 2 * ok).sum() / max(ok.sum(), 1)
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            m = (t >= lo) & (t < hi)
            if ok[m].sum():
                rows.append(dict(signal=signal, distance=f"{lo:g}-{hi:g} s", error=float(np.sqrt(err[m].sum() / ok[m].sum() / scale))))
        m = t >= 3.0
        if ok[m].sum():
            rows.append(dict(signal=signal, distance="beyond 3 s", error=float(np.sqrt(err[m].sum() / ok[m].sum() / scale))))
    return [r | dict(clip_id=d["clip_id"], subject=d["subject"], task=d["task"]) for r in rows]


if __name__ == "__main__":
    DATA = [d for d in dataset.load() if d["subject"] in splits.people()["explore"]]
    with ProcessPoolExecutor(8) as pool:
        table = pd.DataFrame([r for part in pool.map(one, range(len(DATA)), chunksize=8) for r in part])
    s = vimu.by_person(table, ["error"], ["signal", "task", "distance"])
    s.round(3).to_csv(OUT / "c_edge_profile.csv", index=False)
    order = [f"{lo:g}-{hi:g} s" for lo, hi in zip(EDGES[:-1], EDGES[1:])] + ["beyond 3 s"]
    pd.set_option("display.width", 200)
    print(s.pivot_table(index=["signal", "task"], columns="distance", values="error")[order].round(2).to_string())
