"""12b. Is the 3-6 Hz failure made by the 6 Hz low-pass or by the way position is differentiated?

The body model's raw 30 frame/s motion is re-simulated with
  cut-off      3, 6 (the study's setting), 10, 13 Hz, and no low-pass at all
  derivative   second difference on the 128 Hz spline (study), second difference on the 30 Hz frames,
               Savitzky-Golay second derivative on the 30 Hz frames (7 frames, cubic; no other filter)
and every variant is scored against the worn sensors in 0.1-1, 1-3, 3-6 and 6-12 Hz.
Nothing is fitted. If filtering or differentiation were the cause, some variant would restore agreement at 3-6 Hz.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter

import resim
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/12_frequency"
BANDS = dict(vimu.BANDS, vhigh=(6.0, 12.0))
CUTS = {"cut3": 3.0, "cut6": 6.0, "cut10": 10.0, "cut13": 13.0, "nofilter": None}


def native_derivative(clip, scheme):
    """Accelerometer with the second derivative taken on the 30 Hz frames, then splined to 128 Hz."""
    cutoff = None if scheme == "sg30" else 6.0
    low = resim.kinematics(clip, cutoff, native=True)
    high = resim.kinematics(clip, cutoff)
    fs30 = low["fs"]
    if scheme == "fd30":
        lin = resim.second_difference(low["pos"], fs30)
    else:
        lin = savgol_filter(low["pos"], 7, 3, deriv=2, delta=1 / fs30, axis=1)
    lin = CubicSpline(clip["mot_times"], lin, axis=1)(high["target"])
    acc = np.stack([high["ori"][s].inv().apply(lin[s] - resim.G) for s in range(15)])
    return acc[:, high["cut"]]


def one(row):
    clip = vimu.load(row["clip_id"])
    rows = []
    variants = {}
    for name, cutoff in CUTS.items():
        sim = resim.simulate(clip, cutoff)
        variants[name] = (sim["acc"], sim["gyr"])
    for scheme in ("fd30", "sg30"):
        variants[scheme] = (native_derivative(clip, scheme), None)
    variants["cached"] = (clip["body_acc"], clip["body_gyr"])
    for name, (acc, gyr) in variants.items():
        for signal, est in (("acc", acc), ("gyr", gyr)):
            if est is None:
                continue
            est = np.where(clip["body_valid"][:, :, None], est, np.nan)
            for item in vimu.waveform_rows(clip, est, signal, bands=BANDS):
                rows.append(item | dict(variant=name, clip_id=row["clip_id"], subject=row["subject"], task=row["task"]))
    return rows


if __name__ == "__main__":
    cat = vimu.catalog("evaluation")
    good = pd.read_csv(vimu.PRIVATE / "12_resim_check.csv")
    cat = cat[cat.clip_id.isin(good[good.reproduced].clip_id)]
    with ProcessPoolExecutor(28) as pool:
        table = pd.DataFrame([r for part in pool.map(one, cat.to_dict("records"), chunksize=4) for r in part])
    table["group"] = table.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
    table.to_pickle(vimu.PRIVATE / "12b_filter_differentiation.pkl")
    by_group = vimu.by_person(table, ["r", "ratio", "r_fixed"], ["variant", "task", "signal", "band", "group"])
    by_group.round(4).to_csv(OUT / "b_filter_differentiation_by_group.csv", index=False)
    mean = by_group.groupby(["variant", "task", "signal", "band"], observed=True)[["r", "ratio"]].mean().reset_index()
    mean.round(4).to_csv(OUT / "b_filter_differentiation.csv", index=False)
    pd.set_option("display.width", 250)
    order = ["cached", "cut3", "cut6", "cut10", "cut13", "nofilter", "fd30", "sg30"]
    for signal in ("acc", "gyr"):
        for value in ("r", "ratio"):
            t = mean[mean.signal.eq(signal)].pivot_table(index=["task", "band"], columns="variant", values=value)
            print(f"\n=== {signal} {value}")
            print(t[[c for c in order if c in t.columns]].reindex(["slow", "mid", "high", "vhigh"], level=1).round(2).to_string())
