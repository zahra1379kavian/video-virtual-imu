"""Experiment 19, step 1. The second-round recipe (18_recipe_v2/FROZEN_V2.md) for all 40 people, in 8 participant folds.

Every person's signals come from mount rotations, a translator and gains fitted on the other 35 people (gains: the
other folds' held-out predictions), exactly as in experiment 11 (same folds). Differences from the first round:
  inputs      standing clips rebuilt from 30 Hz full-resolution tracks; track-anchored translation channel
  training    worn targets advanced by the recording's clock offset (dataset_v4). Nothing is shifted at inference.
  stages      spectral stages on an extended clip; in standing only the clip mean is taken from the body model
Written to private/pred/a40v2_<name>/ for the standing options named in STANDING. Fall labels are never read here.
Run with: source Claude_try/env.sh; source Claude_try/experiments/18_recipe_v2/env_v2.sh
"""
import argparse
import json
import pickle
import time

import numpy as np
from scipy.signal import butter, sosfiltfilt

import dataset
import splits
import stages
import translator
import vimu

CONFIG = {"width": 96, "dilations": [1, 2, 4, 8, 16, 32], "dropout": 0.3, "weight_decay": 0.05, "mirror": 0.5,
          "steps": 800, "lr": 0.001, "noise": 0.1, "site_drop": 0.15, "log_every": 400,
          "inputs": ["body", "rout", "grav", "x:tat_all_x1", "task"]}
FOLDS = 8
STANDING = ["oe", "x"]      # recommended: report's standing signal, mounted and equalised | alternative: that below 0.5 Hz + weighted 30 Hz pendulum


def fold_plans(data):
    everyone = sorted({d["subject"] for d in data})
    order = np.random.default_rng(splits.SEED + 2).permutation(len(everyone))
    parts = [sorted(everyone[i] for i in order[j::FOLDS]) for j in range(FOLDS)]
    return [(f"fold{j}", [d for d in data if d["subject"] not in part], [d for d in data if d["subject"] in part]) for j, part in enumerate(parts)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--standing", default=",".join(STANDING))
    args = parser.parse_args()
    assert stages.PADDED and dataset.FILE.name == "dataset_v4.pkl", "source env_v2.sh first"
    start = time.time()
    log = lambda text: print(f"[a40v2 {time.time() - start:5.0f}s] {text}", flush=True)
    data = dataset.load()
    with dataset.FILE.with_name("dataset_v2.pkl").open("rb") as f:
        old = {d["clip_id"]: d["x_dyn"] for d in pickle.load(f)}
    # the report's routed signal as a second view of each clip: same targets, first-round input block
    first = {d["clip_id"]: dict(d, x_dyn=old[d["clip_id"]]) for d in data}
    plans = fold_plans(data)
    fold_of, mounts, held = {}, {}, {"r2": {}, "o": {}, "tr": {}}
    for label, train, test in plans:
        mounts[label] = stages.fit_mounts(train)
        m_r2 = stages.fit_mounts(train, "rout")
        m_o = stages.fit_mounts([first[d["clip_id"]] for d in train], "rout")
        model, scales = translator.train(train, CONFIG, f"cuda:{args.gpu}", log=lambda s: log(f"{label} {s}"))
        for d in test:
            c = d["clip_id"]
            fold_of[c] = label
            held["r2"][c] = stages.mounted(d, m_r2, "rout")
            held["o"][c] = stages.mounted(first[c], m_o, "rout")
            held["tr"][c] = translator.predict(model, scales, d, CONFIG, f"cuda:{args.gpu}").astype(float)
        log(f"{label}: fitted on {len({d['subject'] for d in train})} people, predicted {len({d['subject'] for d in test})}")
    items = {d["clip_id"]: d for d in data}
    names = args.standing.split(",")
    for label, _, test in plans:
        pairs = {k: [(items[c]["task"], pred, items[c]["y_dyn"].astype(float), items[c]["fs"]) for c, pred in held[k].items() if fold_of[c] != label]
                 for k in ("r2", "tr", "o")}
        g_r2, g_tr, w_r2 = stages.fit_gains(pairs["r2"]), stages.fit_gains(pairs["tr"]), stages.fit_wiener(pairs["r2"])
        g_o = stages.fit_gains(pairs["o"])
        for d in test:
            c, fs, k = d["clip_id"], d["fs"], stages.TASKS.index(d["task"])
            r2_eq = stages.equalise(held["r2"][c], g_r2[k], fs)
            tr_eq = stages.equalise(held["tr"][c], g_tr[k], fs)
            clip = vimu.load(c)
            if d["task"] != "sway":
                shaped = stages.transplant(tr_eq, r2_eq, fs)
                out = {name: np.concatenate([shaped[:, :45], r2_eq[:, 45:]], axis=1) for name in names}
            else:
                sos = butter(2, 0.5, fs=fs, output="sos")
                fast = stages.equalise(held["r2"][c], w_r2[k], fs)
                options = {"o": held["o"][c], "oe": stages.equalise(held["o"][c], g_o[k], fs), "re": r2_eq,
                           "hyb5": stages.transplant_broadband(tr_eq, r2_eq, fs),
                           "x": sosfiltfilt(sos, held["o"][c], axis=0) + fast - sosfiltfilt(sos, fast, axis=0)}
                out = {name: options[name] for name in names}
            for name, dyn in out.items():
                stages.write("a40v2_" + name, c, dyn, stages.assemble(clip, d["task"], dyn, mounts[label]))
        log(f"{label}: wrote {len(test)} clips")
    people = {label: sorted({d["subject"] for d in test}) for label, _, test in plans}
    for name in names:
        (stages.PRED / f"a40v2_{name}" / "folds.json").write_text(json.dumps(dict(config=CONFIG, people=people, standing=name), indent=1))


if __name__ == "__main__":
    main()
