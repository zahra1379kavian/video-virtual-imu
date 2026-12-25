"""15b. A second version of the routed signal: standing clips rebuilt from 30 Hz full-resolution tracks.

For standing clips the routed block becomes the inverted-pendulum signal of lib/sway.py (Lucas-Kanade tracks of every
frame at full resolution, all camera views, displacement 0.1-6 Hz, gravity AND translation term, no fitted gain).
Sites without track support keep the study's routed signal (feet: static). Moving tasks are unchanged.

Writes private/dataset_v3.pkl (same layout as dataset_v2; use with CLAUDE_TRY_DATASET=dataset_v3) and
private/pred/rout2/<clip>.npz with `raw` (T, 90) unfiltered signals for scoring by name. No worn data is read.
"""
from concurrent.futures import ProcessPoolExecutor
import pickle
import warnings

import numpy as np

import dataset
import sway
import vimu

warnings.filterwarnings("ignore")
BAND = (0.1, 6.0)
import sys
# second argument "denoise": version 3 of the routed block, with the per-clip noise share from disagreement between
# camera views (lib/sway.displacement) -> private/dataset_v5.pkl (from dataset_v4, so targets stay synchronised) and pred/rout3
DENOISE = len(sys.argv) > 1 and sys.argv[1] == "denoise"


def one(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    acc, gyr = clip["rout_acc"].astype(float).copy(), clip["rout_gyr"].astype(float).copy()
    replaced = 0
    if row["task"] == "sway":
        try:
            disp, used = sway.displacement(row["clip_id"], row["height_m"], clip["video_t"].astype(float), "lk30", BAND, denoise=DENOISE)
            a, g = sway.pendulum(clip, disp, True)
            for i in range(15):
                ok = np.isfinite(a[i]).all(1) & np.isfinite(g[i]).all(1)
                if i in sway.FEET or ok.mean() < 0.999:
                    continue
                acc[i], gyr[i] = a[i], g[i]
                replaced += 1
        except Exception as error:
            pass
    raw = [dataset.flat(np.nan_to_num(acc)), dataset.flat(np.nan_to_num(gyr))]
    dyn = np.concatenate([vimu.band(x, fs, dataset.LO, dataset.HI) for x in raw], axis=1).astype(np.float32)
    mean = np.concatenate([x.mean(axis=0) for x in raw]).astype(np.float32)
    return row["clip_id"], dyn, mean, replaced, acc.astype(np.float32), gyr.astype(np.float32)


if __name__ == "__main__":
    cat = vimu.catalog()
    with dataset.FILE.with_name("dataset_v4.pkl" if DENOISE else "dataset_v2.pkl").open("rb") as f:
        data = pickle.load(f)
    with ProcessPoolExecutor(24) as pool:
        out = {r[0]: r[1:] for r in pool.map(one, cat.to_dict("records"), chunksize=8)}
    folder = vimu.PRIVATE / ("pred/rout3" if DENOISE else "pred/rout2")
    folder.mkdir(parents=True, exist_ok=True)
    counts = []
    for d in data:
        dyn, mean, replaced, acc, gyr = out[d["clip_id"]]
        assert dyn.shape == d["x_dyn"][:, 90:].shape
        d["x_dyn"] = np.concatenate([d["x_dyn"][:, :90], dyn], axis=1)
        d["x_mean"] = np.concatenate([d["x_mean"][:90], mean])
        if d["task"] == "sway":
            counts.append(replaced)
        np.savez_compressed(folder / f"{d['clip_id']}.npz", acc=acc, gyr=gyr, dyn=dyn)
    with dataset.FILE.with_name("dataset_v5.pkl" if DENOISE else "dataset_v3.pkl").open("wb") as f:
        pickle.dump(data, f, protocol=5)
    print("standing clips", len(counts), "| sites rebuilt per clip: median", np.median(counts), "min", np.min(counts),
          "| clips with none rebuilt", int(np.sum(np.array(counts) == 0)))
