"""Experiment 04. Controls that a learned model has to beat: smoothing, mounting and linear filters.

All are fitted on training people only (explore folds, development people always in training) and
applied to held-out people. None of them can add motion information that is not already in the
body-model signal of the sites it reads; they only rotate, smooth, rescale and linearly mix it.

  c_mount        body signal rotated by one mount rotation per site and task
  c_smooth       c_mount, then a zero-phase low-pass whose cut-off is chosen per task, site group and
                 signal to minimise held-in squared error (pure smoothing)
  c_gain         c_smooth, then one gain per task, site and signal (smoothing + amplitude correction)
  c_wiener_site  linear filter from the same site's body acc and gyro (and routed signals) over
                 +-0.5 s to the worn signal, ridge-regularised (smoothing, rescaling, axis mixing, and
                 a fixed delay, all per frequency)
  c_wiener_all   a linear filter from every site's body acc and gyro (90 channels, 9 lags over +-0.5 s):
                 linear use of whole-body context
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

import dataset
import score
import splits
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/04_controls"
TASKS = vimu.TASKS
CUTS = [0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 99.0]
DEC = 4
TAPS = 16                         # +-16 samples at 32 Hz = +-0.5 s


def nearest_rotation(m):
    left, _, right = np.linalg.svd(m)
    left[:, -1] *= np.sign(np.linalg.det(left @ right))
    return left @ right


def fit_mounts(train):
    """(task, site) -> rotation taking body axes to worn axes; acc and gyro pooled, each clip normalised."""
    total = np.zeros((len(TASKS), 15, 3, 3))
    for d in train:
        k = TASKS.index(d["task"])
        for s in range(15):
            for offset in (0, 45):
                x = d["x_dyn"][:, offset + 3 * s: offset + 3 * s + 3].astype(float)
                y = d["y_dyn"][:, offset + 3 * s: offset + 3 * s + 3].astype(float)
                total[k, s] += x.T @ y / np.sqrt((x * x).sum() * (y * y).sum() + 1e-30)
    return np.array([[nearest_rotation(total[k, s]) for s in range(15)] for k in range(len(TASKS))])


def mounted(d, mounts):
    """Body acc and gyro (T, 90) rotated into the worn frame."""
    k = TASKS.index(d["task"])
    x = d["x_dyn"][:, :90].astype(float).reshape(len(d["x_dyn"]), 2, 15, 3)
    return np.einsum("tgsi,sij->tgsj", x, mounts[k]).reshape(len(x), 90)


def lowpass(x, cut, fs=128.0):
    return x if cut > 50 else sosfiltfilt(butter(4, cut, fs=fs, output="sos"), x, axis=0)


def fit_smooth(train, mounts):
    """Cut-off per (task, group, signal) minimising squared error, and gain per (task, site, signal) after it."""
    groups = sorted(set(vimu.GROUP))
    err = np.zeros((len(TASKS), len(groups), 2, len(CUTS)))
    for d in train:
        k = TASKS.index(d["task"])
        x = mounted(d, mounts)
        for c, cut in enumerate(CUTS):
            e = ((lowpass(x, cut) - d["y_dyn"]) ** 2).mean(0).reshape(2, 15, 3).sum(2)
            scale = (d["y_dyn"].astype(float) ** 2).mean(0).reshape(2, 15, 3).sum(2)
            for g, name in enumerate(groups):
                sites = [i for i, v in enumerate(vimu.GROUP) if v == name]
                err[k, g, :, c] += (e[:, sites] / scale[:, sites]).mean(1)
    best = np.array(CUTS)[err.argmin(3)]                       # (task, group, signal)
    cuts = np.array([[[best[k, groups.index(vimu.GROUP[s]), sig] for s in range(15)] for sig in range(2)] for k in range(len(TASKS))])
    num, den = np.zeros((len(TASKS), 2, 15)), np.zeros((len(TASKS), 2, 15))
    for d in train:
        k = TASKS.index(d["task"])
        x = smoothed(d, mounts, cuts)
        num[k] += (x * d["y_dyn"]).sum(0).reshape(2, 15, 3).sum(2)
        den[k] += (x * x).sum(0).reshape(2, 15, 3).sum(2)
    return cuts, num / np.maximum(den, 1e-30)


def smoothed(d, mounts, cuts):
    k = TASKS.index(d["task"])
    x = mounted(d, mounts)
    out = np.empty_like(x)
    for sig in range(2):
        for s in range(15):
            sl = slice(45 * sig + 3 * s, 45 * sig + 3 * s + 3)
            out[:, sl] = lowpass(x[:, sl], cuts[k, sig, s])
    return out


def lagged(x, stride=1):
    """(N, C) at 32 Hz -> (N, C * taps): lags -TAPS..TAPS in steps of `stride`, zero padding at the ends."""
    n, c = x.shape
    padded = np.zeros((n + 2 * TAPS, c), x.dtype)
    padded[TAPS:TAPS + n] = x
    return np.concatenate([padded[j:j + n] for j in range(0, 2 * TAPS + 1, stride)], axis=1)


def design(d, scale, columns):
    # the whole-body filter reads 90 body channels at 9 lags (every 0.125 s); the per-site one 12 channels at 33
    stride = 4 if len(columns) > 12 else 1
    return lagged((d["x_dyn"][::DEC][:, columns] / scale).astype(np.float32), stride)


def fit_wiener(train, per_site):
    """Ridge FIR per task. Returns {task: (input scale, columns per output block, weights)}."""
    models = {}
    for k, task in enumerate(TASKS):
        group = [d for d in train if d["task"] == task]
        scale_all = np.sqrt(np.mean(np.concatenate([d["x_dyn"][::DEC] for d in group]) ** 2, axis=0)) + 1e-8
        blocks = []
        for s in (range(15) if per_site else [None]):
            if per_site:      # own site: body acc, body gyro, routed acc, routed gyro
                cols = np.concatenate([np.arange(3 * s, 3 * s + 3) + off for off in (0, 45, 90, 135)])
                outs = np.concatenate([np.arange(3 * s, 3 * s + 3), 45 + np.arange(3 * s, 3 * s + 3)])
            else:             # every site's body acc and gyro
                cols, outs = np.arange(90), np.arange(90)
            xtx, xty, yy = 0.0, 0.0, 0.0
            people = {}
            for d in group:
                a = design(d, scale_all[cols], cols).astype(np.float64)
                b = d["y_dyn"][::DEC][:, outs].astype(np.float64)
                people.setdefault(d["subject"], []).append((a.T @ a, a.T @ b))
            subjects = sorted(people)
            sums = {p: (sum(v[0] for v in people[p]), sum(v[1] for v in people[p])) for p in subjects}
            xtx, xty = sum(v[0] for v in sums.values()), sum(v[1] for v in sums.values())
            # ridge strength by leave-people-out on the training set (3 groups)
            base = np.trace(xtx) / len(xtx)
            alphas = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
            errs = np.zeros(len(alphas))
            for part in range(3):
                held = subjects[part::3]
                a_in = xtx - sum(sums[p][0] for p in held)
                b_in = xty - sum(sums[p][1] for p in held)
                a_out, b_out = sum(sums[p][0] for p in held), sum(sums[p][1] for p in held)
                for j, alpha in enumerate(alphas):
                    w = np.linalg.solve(a_in + alpha * base * np.eye(len(a_in)), b_in)
                    errs[j] += np.sum(w * (a_out @ w)) - 2 * np.sum(w * b_out)       # held-out squared error up to a constant
            alpha = alphas[int(errs.argmin())]
            w = np.linalg.solve(xtx + alpha * base * np.eye(len(xtx)), xty)
            blocks.append((cols, outs, w.astype(np.float32), alpha))
        models[task] = (scale_all, blocks)
    return models


def apply_wiener(d, models):
    scale_all, blocks = models[d["task"]]
    n = len(d["x_dyn"])
    low = np.zeros((len(d["x_dyn"][::DEC]), 90), np.float32)
    for cols, outs, w, _ in blocks:
        low[:, outs] = design(d, scale_all[cols], cols) @ w
    return resample_poly(low, DEC, 1, axis=0)[:n]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", default="c_mount,c_smooth,c_gain,c_wiener_site,c_wiener_all")
    args = parser.parse_args()
    methods = args.methods.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    data = dataset.load()
    split = splits.people()
    by_role = {role: [d for d in data if d["subject"] in members] for role, members in split.items()}
    for m in methods:
        (score.PRED / m).mkdir(parents=True, exist_ok=True)
    settings = []
    for fold, (train_people, test_people) in enumerate(splits.folds(split["explore"])):
        train = [d for d in by_role["explore"] if d["subject"] in train_people] + by_role["development"]
        test = [d for d in by_role["explore"] if d["subject"] in test_people]
        mounts = fit_mounts(train)
        cuts, gains = fit_smooth(train, mounts) if {"c_smooth", "c_gain"} & set(methods) else (None, None)
        w_site = fit_wiener(train, True) if "c_wiener_site" in methods else None
        w_all = fit_wiener(train, False) if "c_wiener_all" in methods else None
        for d in test:
            k = TASKS.index(d["task"])
            out = {}
            if "c_mount" in methods:
                out["c_mount"] = mounted(d, mounts)
            if cuts is not None:
                sm = smoothed(d, mounts, cuts)
                out["c_smooth"] = sm
                out["c_gain"] = sm * np.repeat(gains[k].reshape(-1), 3)
            if w_site:
                out["c_wiener_site"] = apply_wiener(d, w_site)
            if w_all:
                out["c_wiener_all"] = apply_wiener(d, w_all)
            for m, value in out.items():
                if m in methods:
                    np.savez_compressed(score.PRED / m / f"{d['clip_id']}.npz", dyn=value.astype(np.float32))
        if cuts is not None:
            for k, task in enumerate(TASKS):
                for sig, signal in enumerate(("acc", "gyr")):
                    for s in (0, 3, 7, 11):
                        settings.append(dict(fold=fold, task=task, signal=signal, site=vimu.NAMES[s], cutoff_hz=cuts[k, sig, s], gain=gains[k, sig, s]))
        if w_all:
            for task, (_, blocks) in w_all.items():
                settings.append(dict(fold=fold, task=task, signal="all", site="wiener_all", cutoff_hz=np.nan, gain=blocks[0][3]))
        print("fold", fold, "done", flush=True)
    pd.DataFrame(settings).to_csv(OUT / "fitted_settings.csv", index=False)
    for m in methods:
        score.score(m, force=True)
    pd.set_option("display.width", 260)
    for band in ("full", "slow", "mid", "high"):
        print(f"\n=== {band}")
        print(score.compare(["body", *methods], band=band).round(2).to_string())


if __name__ == "__main__":
    main()
