"""17b. Do the spectral stages damage the ends of a clip?

Error against the worn signal (0.1-6 Hz, worn frame, no fitting) in the first and last second of each clip, divided
by the error in the rest of the clip, for the signals before and after each spectral stage of the frozen recipe.
A ratio near that of the mounted input means the stage is neutral; a larger ratio means it adds error at the ends.
With a second argument the same is done for another set of method names (to check the corrected stages).
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import dataset
import splits
import stages
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/17_task_atlas"
METHODS = (sys.argv[1] if len(sys.argv) > 1 else "c_mount,c_mount_eq2,tr_v2,tr_v2_eq2,tr_v2_ts,hyb5").split(",")
TAG = sys.argv[2] if len(sys.argv) > 2 else "frozen"
DATA = None


def one(index):
    d = DATA[index]
    fs = d["fs"]
    n = len(d["y_dyn"])
    if n < 5 * fs:
        return []
    y = vimu.band(d["y_dyn"][:, :45].astype(float), fs, 0.1, 6)
    edge = np.zeros(n, bool)
    edge[: int(fs)] = True
    edge[-int(fs):] = True
    ok = d["mask"][:, :45]
    rows = []
    for name in METHODS:
        pred = stages.read_dyn(name, d["clip_id"])
        if pred is None:
            continue
        err = (vimu.band(pred[:, :45], fs, 0.1, 6) - y) ** 2 * ok
        scale = (y ** 2 * ok).sum() / max(ok.sum(), 1)
        e_edge = err[edge].sum() / max(ok[edge].sum(), 1)
        e_mid = err[~edge].sum() / max(ok[~edge].sum(), 1)
        rows.append(dict(method=name, clip_id=d["clip_id"], subject=d["subject"], task=d["task"], seconds=n / fs,
                         edge_error=np.sqrt(e_edge / scale), middle_error=np.sqrt(e_mid / scale), ratio=np.sqrt(e_edge / max(e_mid, 1e-30))))
    return rows


if __name__ == "__main__":
    DATA = [d for d in dataset.load() if d["subject"] in splits.people()["explore"]]
    with ProcessPoolExecutor(10) as pool:
        table = pd.DataFrame([r for part in pool.map(one, range(len(DATA)), chunksize=8) for r in part])
    s = vimu.by_person(table, ["edge_error", "middle_error", "ratio"], ["task", "method"])
    s.round(3).to_csv(OUT / f"b_edge_artefact_{TAG}.csv", index=False)
    pd.set_option("display.width", 250)
    for v in ("ratio", "edge_error", "middle_error"):
        print(f"=== accelerometer, {v} (error as a share of worn RMS; edge = first and last second)")
        print(s.pivot_table(index="task", columns="method", values=v)[METHODS].round(2).to_string())
