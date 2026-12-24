"""Score a method's saved predictions against the worn sensors, the same way for every method.

A method is a folder private/pred/<name>/ with one <clip_id>.npz per clip holding
  dyn  (T, 90)  accelerometer (45) then gyroscope (45), site-major, on the clip's own samples.
'body' and 'rout' are read from the cache instead (the report's method 1 and its routed export).
The scorer filters estimate and worn signal with the same 0.1-6 Hz band and reports, per band:
  r, rmse, ratio   after the report's cross-half rotation (comparable with the report)
  r_fixed, rmse_fixed   with no fitting to the test clip.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import dataset
import splits
import vimu

import os

PRED = vimu.PRIVATE / "pred"
SCORES = vimu.PRIVATE / "scores"
# CLAUDE_TRY_SYNC=1: before scoring, delay every estimate by its recording's video-to-sensor clock offset
# (lib/sync.py, experiment 12d-e). The offset comes from the tracks, is the same for every method, and is stored
# under a separate name so that uncorrected and corrected scores are never mixed.
SYNC = os.environ.get("CLAUDE_TRY_SYNC", "0") == "1"
BANDS = dict(vimu.BANDS, b3_45=(3.0, 4.5), b45_6=(4.5, 6.0)) if SYNC else vimu.BANDS


def estimate(name, clip, clip_id):
    if name in ("body", "rout"):
        return clip[f"{name}_acc"], clip[f"{name}_gyr"]
    path = PRED / name / f"{clip_id}.npz"
    if not path.exists():
        return None
    with np.load(path) as data:
        if "acc" in data.files:
            # Assembled full signals: the scorer's band-pass then acts once, exactly as on the worn signal.
            # (Scoring the stored dynamic part would high-pass it a second time at 0.1 Hz, which costs
            # slow movements such as a 360-degree turn a few hundredths of correlation.)
            return data["acc"].astype(float), data["gyr"].astype(float)
        dyn = data["dyn"].astype(float)
    return dataset.unflat(dyn[:, :45]), dataset.unflat(dyn[:, 45:])


def one(job):
    name, row = job
    clip = vimu.load(row["clip_id"])
    est = estimate(name, clip, row["clip_id"])
    if est is None:
        return []
    rows = []
    lag = 0
    if SYNC:
        import sync
        lag = sync.lag_samples(row["clip_id"], float(clip["fs"]))
    for signal, values in zip(("acc", "gyr"), est):
        for item in vimu.waveform_rows(clip, values, signal, bands=BANDS, lag=lag):
            rows.append(item | dict(method=name, clip_id=row["clip_id"], subject=row["subject"], task=row["task"],
                                    condition=row["condition"], role=row["role"]))
    return rows


def score(name, roles=("explore",), workers=20, force=False):
    SCORES.mkdir(exist_ok=True)
    out = SCORES / f"{name}__{'_'.join(roles)}{'__sync' if SYNC else ''}.pkl"
    if out.exists() and not force:
        return pd.read_pickle(out)
    cat = vimu.catalog()
    split = splits.people()
    cat["role"] = cat.subject.map(lambda s: splits.role(s, split))
    jobs = [(name, row) for row in cat[cat.role.isin(roles)].to_dict("records")]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for part in pool.map(one, jobs, chunksize=8) for r in part]
    table = pd.DataFrame(rows)
    if len(table):
        table["nrmse"] = table.rmse / table.worn
        table["nrmse_fixed"] = table.rmse_fixed / table.worn
        table["group"] = table.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
        table.to_pickle(out)
    return table


def summary(table, keys=("task", "signal"), band="full", values=("r", "r_fixed", "ratio", "nrmse", "nrmse_fixed")):
    t = table[table.band.eq(band)] if band else table
    return vimu.by_person(t, list(values), ["method", *keys])


def compare(names, roles=("explore",), band="full", keys=("task", "signal"), values=("r", "r_fixed", "ratio", "nrmse")):
    """Side-by-side table on the clips, sites and signals that every method has."""
    tables = [score(n, roles) for n in names]
    index = ["clip_id", "site", "signal", "band"]
    common = None
    for t in tables:
        ids = set(map(tuple, t[index].to_numpy()))
        common = ids if common is None else common & ids
    merged = pd.concat([t[[tuple(v) in common for v in t[index].to_numpy()]] for t in tables], ignore_index=True)
    s = summary(merged, keys, band, values)
    return s.pivot_table(index=list(keys), columns="method", values=list(values))[[(v, n) for v in values for n in names]]


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    names = sys.argv[1].split(",")
    roles = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("explore",)
    for band in ("full", "slow", "mid", "high"):
        print(f"\n=== {band}")
        print(compare(names, roles, band).round(2).to_string())
