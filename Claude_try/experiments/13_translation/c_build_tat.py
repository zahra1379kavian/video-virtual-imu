"""13c. Track-anchored translation as an input channel for every clip.

Output: private/<name>.pkl, {clip_id: (T, 45) translational acceleration of each site in its virtual sensor frame,
0.1-6 Hz}, the same layout as the keypoint channel of experiment 05. No worn data is read.

  tat_all_x1    30 Hz full-resolution tracks of every camera view, cross-over 1 Hz (chosen in 13b on explore people)
  tat_main_x1   the body model's own camera only (ablation: what a second view adds)
  timg_all_x1   only what the tracks measured above 1 Hz (no body-model content, zero along unobserved directions)
"""
from concurrent.futures import ProcessPoolExecutor
import pickle
import sys

import numpy as np

import dataset
import keypoints as kp
import tat
import vimu

SETS = {"tat_all_x1": (dict(crossover_hz=1.0), False), "tat_main_x1": (dict(crossover_hz=1.0), True),
        "timg_all_x1": (dict(crossover_hz=1.0), False)}       # the tracked part alone: zero where nothing is observed


def one(job):
    name, clip_id = job
    params, main = SETS[name]
    clip = vimu.load(clip_id)
    fs = float(clip["fs"])
    try:
        out = tat.fuse(clip, clip_id, params, only_main=main, image_only=name.startswith("timg"))
        lin = kp.linear_acceleration(out["pos"], clip["body_quat"], fs)
        seen = float(np.mean(out["support"] > 0.5))
    except Exception:                               # no usable tracks: the channel repeats the body model (or is zero)
        lin = kp.linear_acceleration(clip["body_pos"].astype(float), clip["body_quat"], fs)
        lin = lin * (0.0 if name.startswith("timg") else 1.0)
        seen = 0.0
    return clip_id, dataset.flat(lin).astype(np.float32), seen


if __name__ == "__main__":
    cat = vimu.catalog()
    for name in (sys.argv[1].split(",") if len(sys.argv) > 1 else SETS):
        with ProcessPoolExecutor(26) as pool:
            results = list(pool.map(one, [(name, c) for c in cat.clip_id], chunksize=8))
        with (vimu.PRIVATE / f"{name}.pkl").open("wb") as f:
            pickle.dump({cid: x for cid, x, _ in results}, f, protocol=5)
        seen = np.array([s for _, _, s in results])
        print(name, "clips", len(results), "| share of site-samples with track support: median", np.median(seen).round(2),
              "| clips without support", int((seen == 0).sum()), flush=True)
