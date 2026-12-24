"""Experiment 05b. Keypoint-anchored translation as an extra input channel for every clip.

Settings follow 05a: only the body model's own camera, pixel mode, and a 1 Hz cross-over, because below 1 Hz the
keypoint track is worse than the body model in every moving task. Output: private/kat_v1.pkl,
{clip_id: (T, 45) translational acceleration of each site in its virtual sensor frame, 0.1-6 Hz}.
No worn data is read.
"""
from concurrent.futures import ProcessPoolExecutor
import pickle
import sys

import numpy as np

import dataset
import keypoints as kp
import vimu

PARAMS = dict(mode="pixel", crossover_hz=1.0, prior=0.15)
FILE = vimu.PRIVATE / "kat_v1.pkl"


def one(clip_id):
    clip = vimu.load(clip_id)
    fs = float(clip["fs"])
    try:
        out = kp.fuse(clip, clip_id, PARAMS, only_main=True)
        lin = kp.linear_acceleration(out["pos"], clip["body_quat"], fs)
        seen = float(np.mean(out["support"] > 0.5))
    except Exception as error:                      # no usable keypoints: fall back to the body model's own track
        lin = kp.linear_acceleration(clip["body_pos"].astype(float), clip["body_quat"], fs)
        seen = 0.0
    return clip_id, dataset.flat(lin).astype(np.float32), seen


if __name__ == "__main__":
    cat = vimu.catalog()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 20) as pool:
        results = list(pool.map(one, cat.clip_id.tolist(), chunksize=8))
    with FILE.open("wb") as f:
        pickle.dump({cid: x for cid, x, _ in results}, f, protocol=5)
    seen = np.array([s for _, _, s in results])
    print("clips", len(results), "| share of site-samples with keypoint support: median", np.median(seen).round(2), "| clips without support", int((seen == 0).sum()))
