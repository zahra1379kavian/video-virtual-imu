"""Generate out-of-fold predictions. Sensor data and predictions stay in private scratch space."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from compare_gait import OUT, SEED, folds, walks
from prepare import SIDES
from temporal import decode, fit_predict, labels, offset_control, shifted

REPEATS = 3


def train_events(data, device, directory):
    settings = []
    for k, train_ids, test_ids in folds(data):
        path = directory / f"events{k}.pkl"
        if path.exists():
            settings.append(pickle.loads(path.read_bytes())[0])
            continue
        train = [w for w in data if w["person"] in train_ids]
        test = [i for i, w in enumerate(data) if w["person"] in test_ids]
        print(
            f"Fold {k}, {len(train)} training and {len(test)} held-out walks",
            flush=True,
        )
        offsets = offset_control(train)
        row = {
            "fold": k,
            "training": len(train),
            "test": len(test),
            "tc_ms": 1000 * offsets[0],
            "ic_ms": 1000 * offsets[1],
        }
        settings.append(row)
        preds = {
            i: {
                "offset": {
                    s: shifted(
                        data[i]["current"][s], offsets, data[i]["fs"], len(data[i]["t"])
                    )
                    for s in SIDES
                }
            }
            for i in test
        }
        train_x = [w["x"][s] for w in train for s in SIDES]
        train_y = [labels(len(w["t"]), w["ref"][s]) for w in train for s in SIDES]
        index = [(i, s) for i in test for s in SIDES]
        test_x = [data[i]["x"][s] for i, s in index]
        for name in ("frame", "gru"):
            total = [np.zeros(len(x)) for x in test_x]
            for repeat in range(REPEATS):
                prob = fit_predict(
                    train_x,
                    train_y,
                    test_x,
                    name == "gru",
                    SEED + k + 100 * repeat,
                    device,
                )
                for j, ((i, s), p) in enumerate(zip(index, prob, strict=True)):
                    total[j] += p / REPEATS
                    w = data[i]
                    preds[i].setdefault(f"{name}{repeat + 1}", {})[s] = decode(
                        p, w["t"], w["fs"]
                    )
            for (i, s), p in zip(index, total, strict=True):
                w = data[i]
                preds[i].setdefault(name, {})[s] = decode(p, w["t"], w["fs"])
        temp = path.with_suffix(".part")
        temp.write_bytes(pickle.dumps((row, preds)))
        temp.replace(path)
    pd.DataFrame(settings).to_csv(OUT / "offsets.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print("torch", torch.__version__, "device", args.device)
    if args.device.startswith("cuda"):
        print(torch.cuda.get_device_name(args.device))
    train_events(walks(args.directory), args.device, args.directory)
