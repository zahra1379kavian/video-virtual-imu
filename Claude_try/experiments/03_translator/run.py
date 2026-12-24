"""Experiment 03. Participant-held-out training of the kinematics-to-IMU translator.

Each explore fold's people are predicted by a network trained on the other explore folds plus the
development people. Predictions go to private/pred/<name>/; the run's settings and scores go to
tables/03_translator/<name>.json and .csv. With --confirm the frozen recipe is trained on all
explore and development people and the confirmation people are predicted (run this once, at the end).
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import dataset
import score
import splits
import translator
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/03_translator"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--config", default="{}")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--monitor", action="store_true", help="print held-out loss while training (explore folds only)")
    args = parser.parse_args()
    config = json.loads(args.config)
    device = f"cuda:{args.gpu}"
    OUT.mkdir(parents=True, exist_ok=True)
    folder = score.PRED / args.name
    folder.mkdir(parents=True, exist_ok=True)
    data = dataset.load()
    split = splits.people()
    by_role = {role: [d for d in data if d["subject"] in members] for role, members in split.items()}
    start = time.time()
    log = lambda text: print(f"[{args.name} {time.time() - start:6.0f}s] {text}", flush=True)
    if args.confirm:
        plans = [("confirm", by_role["explore"] + by_role["development"], by_role["confirm"])]
    else:
        plans = []
        for fold, (train_people, test_people) in enumerate(splits.folds(split["explore"])):
            if str(fold) not in args.folds.split(","):
                continue
            train = [d for d in by_role["explore"] if d["subject"] in train_people] + by_role["development"]
            plans.append((f"fold{fold}", train, [d for d in by_role["explore"] if d["subject"] in test_people]))
    for label, train, test in plans:
        monitor = None
        if args.monitor:
            def monitor(model, scales, test=test):
                model.eval()
                errs, corr = {}, {}
                for d in test:
                    pred = translator.predict(model, scales, d, config, device)
                    k = translator.TASKS.index(d["task"])
                    e = (((pred - d["y_dyn"]) / scales.y[k]) ** 2 * d["mask"]).sum() / d["mask"].sum()
                    errs.setdefault(d["task"], []).append(e)
                    a, b = pred.reshape(len(pred), 30, 3), d["y_dyn"].reshape(len(pred), 30, 3)
                    r = (a * b).sum((0, 2)) / np.sqrt((a * a).sum((0, 2)) * (b * b).sum((0, 2)) + 1e-30)
                    corr.setdefault(d["task"], []).append([r[:15].mean(), r[15:].mean()])
                model.train()
                return "held-out mse/r_acc/r_gyr " + " ".join(
                    f"{t[:4]} {np.mean(errs[t]):.2f}/{np.mean(corr[t], 0)[0]:.2f}/{np.mean(corr[t], 0)[1]:.2f}" for t in errs)
        model, scales = translator.train(train, config, device, log=lambda s: log(f"{label} {s}"), monitor=monitor)
        for d in test:
            pred = translator.predict(model, scales, d, config, device)
            np.savez_compressed(folder / f"{d['clip_id']}.npz", dyn=pred.astype(np.float32))
        torch.save(dict(model=model.state_dict(), scales_x=scales.x, scales_y=scales.y, config=config), folder / f"{label}.pt")
        log(f"{label}: trained on {len(train)} clips, predicted {len(test)}")
    roles = ("confirm",) if args.confirm else ("explore",)
    table = score.score(args.name, roles, force=True)
    (OUT / f"{args.name}.json").write_text(json.dumps(dict(name=args.name, config=config, folds=args.folds, roles=roles), indent=1))
    rows = []
    for band in vimu.BANDS:
        s = score.summary(table, band=band)
        rows.append(s.assign(band=band))
    pd.concat(rows).round(4).to_csv(OUT / f"{args.name}__{'_'.join(roles)}.csv", index=False)
    pd.set_option("display.width", 250)
    print(score.summary(table).round(3).to_string())


if __name__ == "__main__":
    main()
