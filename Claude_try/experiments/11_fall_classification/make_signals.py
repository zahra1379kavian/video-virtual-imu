"""Experiment 11, step 1. The frozen recipe (08_confirm/FROZEN.md) for people outside the earlier runs.

  --scheme all40        8 participant folds over all 40 people. Every person's signals come from mount rotations, a
                        translator and gains fitted on the other 35 people (gains: the other folds' held-out predictions).
                        Written to private/pred/a40_<method>/.
  --scheme development  the 5 development people only, from a fit on the 35 evaluation people; gains from the explore
                        people's held-out predictions, as for the confirmation people. Written to private/pred/dev_<method>/.
  --scheme check        the confirmation plan with the stored translator output: must reproduce private/pred/<method>/
                        (tests that this script follows the frozen recipe). Nothing is written.

Methods written: r_mount, r_mount_eq2 (calibration only), tr_v2 (translator alone), tr_v2_eq2, hyb5 (recommended).
Fall labels are never read here.
"""
import argparse
import json
import time

import numpy as np

import dataset
import splits
import stages
import translator
import vimu

CONFIG = {"width": 96, "dilations": [1, 2, 4, 8, 16, 32], "dropout": 0.3, "weight_decay": 0.05, "mirror": 0.5,
          "steps": 800, "lr": 0.001, "noise": 0.1, "site_drop": 0.15, "log_every": 400}
METHODS = ["r_mount", "r_mount_eq2", "tr_v2", "tr_v2_eq2", "hyb5"]
FOLDS = 8


def fold_plans(data, scheme):
    split = splits.people()
    of = lambda members: [d for d in data if d["subject"] in members]
    if scheme == "development":
        return [("development", of(split["explore"] + split["confirm"]), of(split["development"]))]
    if scheme == "check":
        return [("confirm", of(split["explore"] + split["development"]), of(split["confirm"]))]
    everyone = sorted({d["subject"] for d in data})
    order = np.random.default_rng(splits.SEED + 2).permutation(len(everyone))
    parts = [sorted(everyone[i] for i in order[j::FOLDS]) for j in range(FOLDS)]
    return [(f"fold{j}", [d for d in data if d["subject"] not in part], of(part)) for j, part in enumerate(parts)]


def explore_pairs(data, method):
    """Held-out predictions of the explore people from the earlier runs, for the gains of people outside them."""
    members = splits.people()["explore"]
    pairs = []
    for d in data:
        if d["subject"] in members:
            pairs.append((d["task"], stages.read_dyn(method, d["clip_id"]), d["y_dyn"].astype(float), d["fs"]))
    return pairs


def hybrid(task, translated, calibrated, fs):
    """Step 4 of the frozen recipe, from the equalised translator output and the calibrated routed signal."""
    standing = task == "sway"
    shaped = (stages.transplant_broadband if standing else stages.transplant)(translated, calibrated, fs)
    gyro = shaped if standing else calibrated
    return np.concatenate([shaped[:, :45], gyro[:, 45:]], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", required=True, choices=["all40", "development", "check"])
    parser.add_argument("--gpu", default="1")
    args = parser.parse_args()
    start = time.time()
    log = lambda text: print(f"[{args.scheme} {time.time() - start:5.0f}s] {text}", flush=True)
    data = dataset.load()
    plans = fold_plans(data, args.scheme)
    prefix = {"all40": "a40_", "development": "dev_", "check": ""}[args.scheme]
    fold_of, mounts, held = {}, {}, {"r_mount": {}, "tr_v2": {}}
    for label, train, test in plans:
        mounts[label] = stages.fit_mounts(train)
        routed_mounts = stages.fit_mounts(train, "rout")
        if args.scheme != "check":
            model, scales = translator.train(train, CONFIG, f"cuda:{args.gpu}", log=lambda s: log(f"{label} {s}"))
        for d in test:
            fold_of[d["clip_id"]] = label
            held["r_mount"][d["clip_id"]] = stages.mounted(d, routed_mounts, "rout")
            if args.scheme == "check":
                held["tr_v2"][d["clip_id"]] = stages.read_dyn("tr_v2", d["clip_id"])
            else:
                held["tr_v2"][d["clip_id"]] = translator.predict(model, scales, d, CONFIG, f"cuda:{args.gpu}").astype(float)
        log(f"{label}: fitted on {len({d['subject'] for d in train})} people, predicted {len({d['subject'] for d in test})}")
    items = {d["clip_id"]: d for d in data}
    worst = dict.fromkeys(METHODS, 0.0)
    for label, _, test in plans:
        gains = {}
        for name in held:
            if args.scheme == "all40":
                pairs = [(items[c]["task"], pred, items[c]["y_dyn"].astype(float), items[c]["fs"])
                         for c, pred in held[name].items() if fold_of[c] != label]
            else:
                pairs = explore_pairs(data, name)
            gains[name] = stages.fit_gains(pairs)
        for d in test:
            k = stages.TASKS.index(d["task"])
            out = {"r_mount": held["r_mount"][d["clip_id"]], "tr_v2": held["tr_v2"][d["clip_id"]]}
            out["r_mount_eq2"] = stages.equalise(out["r_mount"], gains["r_mount"][k], d["fs"])
            out["tr_v2_eq2"] = stages.equalise(out["tr_v2"], gains["tr_v2"][k], d["fs"])
            out["hyb5"] = hybrid(d["task"], out["tr_v2_eq2"], out["r_mount_eq2"], d["fs"])
            clip = vimu.load(d["clip_id"])
            for name in METHODS:
                full = stages.assemble(clip, d["task"], out[name], mounts[label])
                if args.scheme == "check":
                    with np.load(stages.PRED / name / f"{d['clip_id']}.npz") as f:
                        worst[name] = max(worst[name], float(np.abs(f["dyn"] - out[name].astype(np.float32)).max()),
                                          float(np.abs(f["acc"] - full[0]).max()), float(np.abs(f["gyr"] - full[1]).max()))
                else:
                    stages.write(prefix + name, d["clip_id"], out[name], full)
        log(f"{label}: wrote {len(test)} clips")
    if args.scheme == "check":
        print("largest absolute difference to the stored confirmation signals:", json.dumps(worst))
        assert max(worst.values()) < 1e-4
    else:
        people = {label: sorted({d["subject"] for d in test}) for label, _, test in plans}
        (stages.PRED / f"{prefix}hyb5" / "folds.json").write_text(json.dumps(dict(scheme=args.scheme, config=CONFIG, people=people), indent=1))


if __name__ == "__main__":
    main()
