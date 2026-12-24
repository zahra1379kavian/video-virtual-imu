"""12f. Training pairs with the clock offset removed.

dataset_v4 = dataset_v3 with each clip's worn target advanced by its recording's video-to-sensor offset
(private/sync_table.csv), so that inputs and targets are aligned to within a sample. A network trained on
misaligned pairs can only learn the average over the offsets, which removes fast content (an offset spread of
57 ms attenuates a 4.5 Hz component to about a quarter). At inference nothing is shifted: outputs are on the video
clock. Use with CLAUDE_TRY_DATASET=dataset_v4 and score with CLAUDE_TRY_SYNC=1.
"""
import pickle

import numpy as np

import dataset
import sync

if __name__ == "__main__":
    with dataset.FILE.with_name("dataset_v3.pkl").open("rb") as f:
        data = pickle.load(f)
    lags = []
    for d in data:
        lag = sync.lag_samples(d["clip_id"], d["fs"])
        lags.append(lag)
        if lag == 0:
            continue
        y, m = np.zeros_like(d["y_dyn"]), np.zeros_like(d["mask"])
        if lag > 0:
            y[:-lag], m[:-lag] = d["y_dyn"][lag:], d["mask"][lag:]
        else:
            y[-lag:], m[-lag:] = d["y_dyn"][:lag], d["mask"][:lag]
        d["y_dyn"], d["mask"] = y, m
    with dataset.FILE.with_name("dataset_v4.pkl").open("wb") as f:
        pickle.dump(data, f, protocol=5)
    lags = np.array(lags)
    print("clips", len(data), "| shifted", int((lags != 0).sum()), "| offset samples: median |lag|", np.median(np.abs(lags)), "max", np.abs(lags).max())
