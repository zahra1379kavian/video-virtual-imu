"""Model-ready arrays for the learned translator and its linear controls.

One entry per clip, on the worn sensor's 128 Hz samples:
  x_dyn   (T, 180)  0.1-6 Hz part of body acc, body gyro, routed acc, routed gyro (15 sites x 3 axes each)
  x_grav  (T, 45)   gravity direction in each virtual sensor's frame (unit vectors from the body model)
  y_dyn   (T, 90)   worn acc and gyro above 0.1 Hz and below 12 Hz: the training target. It is wider than the
                    0.1-6 Hz scoring band so that the scorer filters estimate and worn signal the same way.
  x_mean  (180,)    clip mean of the four virtual signals (the part below the band, used for the offset)
  mask    (T, 90)   worn and virtual samples both valid
Channel order inside each block is site-major: site 0 xyz, site 1 xyz, ...
Only filtering happens here; every statistic used for scaling is computed later from training people.
"""
from concurrent.futures import ProcessPoolExecutor
import pickle

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

import vimu

UP = np.array([0.0, 0.0, 1.0])
LO, HI = 0.1, 6.0
HI_TARGET = 12.0
import os
# dataset_v2: the report's routed export as the second input block. dataset_v3 (experiments/15_sway/b_build_rout2.py):
# the same with the standing clips' block rebuilt from 30 Hz full-resolution tracks. Select with CLAUDE_TRY_DATASET.
FILE = vimu.PRIVATE / (os.environ.get("CLAUDE_TRY_DATASET", "dataset_v2") + ".pkl")


def target_band(x, fs):
    """Order-2 high-pass at 0.1 Hz (as in the scoring band) and an order-4 low-pass at 12 Hz, both zero phase."""
    x = np.asarray(x, float)
    x = sosfiltfilt(butter(2, LO, btype="highpass", fs=fs, output="sos"), x - x.mean(axis=0), axis=0)
    return sosfiltfilt(butter(4, HI_TARGET, btype="lowpass", fs=fs, output="sos"), x, axis=0)


def flat(a):                      # (15, T, 3) -> (T, 45)
    return np.ascontiguousarray(a.transpose(1, 0, 2).reshape(a.shape[1], -1))


def unflat(a):                    # (T, 45) -> (15, T, 3)
    return a.reshape(a.shape[0], 15, 3).transpose(1, 0, 2)


def build(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    raw = [flat(clip[key]) for key in ("body_acc", "body_gyr", "rout_acc", "rout_gyr")]
    parts = [vimu.band(item, fs, LO, HI) for item in raw]
    quat = clip["body_quat"]
    grav = np.stack([Rotation.from_quat(q[:, [1, 2, 3, 0]]).inv().apply(UP) for q in quat])
    y = np.concatenate([target_band(flat(clip[key]), fs) for key in ("real_acc", "real_gyr")], axis=1)
    ok = clip["real_valid"] & clip["body_valid"]                     # (15, T)
    mask = np.repeat(ok.T, 3, axis=1)                                 # (T, 45)
    return dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"], condition=row["condition"],
                cohort=row["cohort"], fs=fs,
                x_mean=np.concatenate([item.mean(axis=0) for item in raw]).astype(np.float32),
                x_dyn=np.concatenate(parts, axis=1).astype(np.float32), x_grav=flat(grav).astype(np.float32),
                y_dyn=y.astype(np.float32), mask=np.concatenate([mask, mask], axis=1))


def load(workers=16):
    if FILE.exists():
        with FILE.open("rb") as f:
            return pickle.load(f)
    cat = vimu.catalog()
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(build, cat.to_dict("records"), chunksize=8))
    with FILE.open("wb") as f:
        pickle.dump(data, f, protocol=5)
    return data


if __name__ == "__main__":
    data = load()
    print(len(data), "clips;", sum(len(d["y_dyn"]) for d in data) / 128 / 60, "minutes")
    print({k: (v.shape, v.dtype) for k, v in data[0].items() if hasattr(v, "shape")})
    print("valid share", np.mean([d["mask"].mean() for d in data]))
