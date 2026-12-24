"""13d. How much can the 30 Hz tracks add to the accelerometer on top of the learned translator? A linear probe.

For every task, site and frequency band (0.1-1, 1-3, 3-6 Hz) a ridge filter (9 lags over +-0.125 s) predicts the worn
accelerometer from one of five input sets; the three band predictions are summed. Participant-held-out, the same five
explore folds as the translator; the translator's own outputs are its held-out predictions.

  body          body-model accelerometer and gyroscope of the site
  body+timg     + what the tracks measured above 1 Hz (image-only track acceleration, 13c)
  tr            the translator's output for the site (a linear re-fit: shows what filtering alone does)
  tr+timg       + image-only track acceleration
  tr+tat        + fused track-anchored acceleration (tracks in the image plane, body model elsewhere)

If `tr+timg` beats `tr`, the tracks hold information the translator did not have (or did not use).
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

import dataset
import splits
import stages
import translator
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/13_translation"
LAGS = np.arange(-16, 17, 4)
BANDS = [(0.1, 1.0), (1.0, 3.0), (3.0, 6.0)]
SETS = {"body": ["acc", "gyr"], "body+timg": ["acc", "gyr", "timg"], "tr": ["tr"], "tr+timg": ["tr", "timg"], "tr+tat": ["tr", "tat"]}
CHANNELS = ["acc", "gyr", "tr", "timg", "tat"]
SCORE = dict(vimu.BANDS, b3_45=(3.0, 4.5), b45_6=(4.5, 6.0))
DATA = None


def lagged(x):
    """(T, C) -> (T, C * lags), zero padded."""
    out = np.zeros((len(x), x.shape[1] * len(LAGS)))
    for k, lag in enumerate(LAGS):
        sl = slice(k * x.shape[1], (k + 1) * x.shape[1])
        if lag >= 0:
            out[lag:, sl] = x[: len(x) - lag]
        else:
            out[:lag, sl] = x[-lag:]
    return out


def inputs(d):
    pred = stages.read_dyn("tr_v2", d["clip_id"])
    if pred is None:
        return None
    return dict(acc=d["x_dyn"][:, :45].astype(float), gyr=d["x_dyn"][:, 45:90].astype(float), tr=pred[:, :45],
                timg=translator.extra("timg_all_x1", d["clip_id"]).astype(float), tat=translator.extra("tat_all_x1", d["clip_id"]).astype(float))


def design(d, x, site, band):
    cols = [vimu.band(x[c][:, 3 * site: 3 * site + 3], d["fs"], *band) for c in CHANNELS]
    return lagged(np.concatenate(cols, axis=1))


def moments(index):
    d = DATA[index]
    x = inputs(d)
    if x is None:
        return None
    out = {}
    for site in range(15):
        ok = d["mask"][:, 3 * site]
        if ok.sum() < 2.5 * d["fs"]:
            continue
        for b, band in enumerate(BANDS):
            X = design(d, x, site, band)[ok]
            y = vimu.band(d["y_dyn"][:, 3 * site: 3 * site + 3].astype(float), d["fs"], *band)[ok]
            out[site, b] = (X.T @ X, X.T @ y)
    return index, out


def columns(names):
    idx = []
    for k in range(len(LAGS)):
        for name in names:
            c = CHANNELS.index(name)
            idx += list(range(k * 15 + 3 * c, k * 15 + 3 * c + 3))
    return np.array(idx)


def predict(job):
    index, weights = job
    d = DATA[index]
    x = inputs(d)
    clip = vimu.load(d["clip_id"])
    rows = []
    for name in SETS:
        est = np.full((15, len(d["y_dyn"]), 3), np.nan)
        for site in range(15):
            if (site, 0, name) not in weights:
                continue
            est[site] = sum(design(d, x, site, band)[:, columns(SETS[name])] @ weights[site, b, name] for b, band in enumerate(BANDS))
        est = np.where(clip["body_valid"][:, :, None], est, np.nan)
        rows += [r | dict(variant=name) for r in vimu.waveform_rows(clip, est, "acc", bands=SCORE)]
    return [r | dict(clip_id=d["clip_id"], subject=d["subject"], task=d["task"]) for r in rows]


if __name__ == "__main__":
    DATA = [d for d in dataset.load() if d["subject"] in splits.people()["explore"]]
    with ProcessPoolExecutor(26) as pool:
        got = [g for g in pool.map(moments, range(len(DATA)), chunksize=4) if g]
    folds = splits.folds(splits.people()["explore"])
    jobs = []
    for train_people, test_people in folds:
        total = {}
        for index, out in got:
            d = DATA[index]
            if d["subject"] not in train_people:
                continue
            for (site, b), (xtx, xty) in out.items():
                a = total.setdefault((d["task"], site, b), [0, 0])
                a[0], a[1] = a[0] + xtx, a[1] + xty
        weights = {}
        for (task, site, b), (xtx, xty) in total.items():
            for name, chans in SETS.items():
                c = columns(chans)
                A = xtx[np.ix_(c, c)]
                w = np.linalg.solve(A + 1e-3 * np.trace(A) / len(A) * np.eye(len(A)), xty[c])
                weights.setdefault(task, {})[site, b, name] = w
        jobs += [(index, weights.get(DATA[index]["task"], {})) for index, _ in got if DATA[index]["subject"] in test_people]
    with ProcessPoolExecutor(26) as pool:
        table = pd.DataFrame([r for part in pool.map(predict, jobs, chunksize=4) for r in part])
    table["group"] = table.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
    table.to_pickle(vimu.PRIVATE / "13d_linear_probe.pkl")
    s = vimu.by_person(table, ["r", "ratio"], ["task", "band", "group", "variant"])
    s.round(3).to_csv(OUT / "d_linear_probe_by_group.csv", index=False)
    pd.set_option("display.width", 250)
    t = s.pivot_table(index=["task", "group"], columns=["band", "variant"], values="r")
    for band in ("full", "mid", "high", "b3_45", "b45_6"):
        print("=== accelerometer r, band", band)
        print(t[band][list(SETS)].round(2).to_string())
