"""Agreement across people of plain signal descriptors at all 15 sites.

The study's clinical extractor concentrates on the lumbar and leg sensors. This complements it with the same eleven
descriptors used for classification (classify.py), for every site, signal and task: log RMS per axis and of the
magnitude, log RMS in 0.1-1, 1-3 and 3-6 Hz, log jerk RMS, spectral centroid, dominant frequency and regularity.
Windows are averaged within person; ICC(A,1) and Pearson r are computed across people (at least 10).
It asks one question: does a person who moves more, faster or more regularly than others on the worn sensor also do
so on the virtual sensor?
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

import classify
import dataset
import features as F
import splits
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/06_features"
NAMES = ["rms_x", "rms_y", "rms_z", "rms_magnitude", "rms_0.1-1Hz", "rms_1-3Hz", "rms_3-6Hz", "jerk_rms", "spectral_centroid", "dominant_frequency", "regularity"]
KIND = {"rms_x": "axis amplitude", "rms_y": "axis amplitude", "rms_z": "axis amplitude", "rms_magnitude": "amplitude", "rms_0.1-1Hz": "amplitude by band",
        "rms_1-3Hz": "amplitude by band", "rms_3-6Hz": "amplitude by band", "jerk_rms": "jerk", "spectral_centroid": "frequency", "dominant_frequency": "frequency",
        "regularity": "regularity"}


def person_table(rows):
    """Mean descriptor per person and task: DataFrame index (subject, task), columns = 30 x 11 values."""
    frame = pd.DataFrame([dict(subject=r["subject"], task=r["task"], clip_id=r["clip_id"], f=r["feats"].mean(0).reshape(-1)) for r in rows])
    return frame


def agreement(methods, roles=("explore",)):
    data = dataset.load()
    split = splits.people()
    people = [p for role in roles for p in split[role]]
    if "confirm" in roles:
        pool = [d for d in data if d["subject"] in people + split["explore"] + split["development"]]
    else:
        pool = [d for d in data if d["subject"] in people]
    worn = person_table([r for r in classify.load_features("worn", pool) if r["subject"] in people]).set_index("clip_id")
    out = []
    for name in methods:
        virt = person_table([r for r in classify.load_features(name, pool) if r["subject"] in people]).set_index("clip_id")
        common = worn.index.intersection(virt.index)
        for task, ids in worn.loc[common].groupby("task").groups.items():
            a = pd.DataFrame(np.stack(worn.loc[ids, "f"].to_numpy()), index=worn.loc[ids, "subject"]).groupby(level=0).mean()
            b = pd.DataFrame(np.stack(virt.loc[ids, "f"].to_numpy()), index=virt.loc[ids, "subject"]).groupby(level=0).mean()
            if len(a) < 10:
                continue
            av, bv = a.to_numpy(), b.loc[a.index].to_numpy()
            for col in range(av.shape[1]):
                unit, k = divmod(col, 11)
                signal, site = divmod(unit, 15)
                out.append(dict(method=name, task=task, signal=("acc", "gyr")[signal], site=vimu.NAMES[site], group=vimu.GROUP[site],
                                descriptor=NAMES[k], kind=KIND[NAMES[k]], people=len(a), icc=F.icc(av[:, col], bv[:, col]),
                                pearson=np.corrcoef(av[:, col], bv[:, col])[0, 1] if np.ptp(bv[:, col]) > 0 else np.nan,
                                spearman=F.rank_r(av[:, col], bv[:, col]),
                                bias=float(np.mean(bv[:, col] - av[:, col]))))
    return pd.DataFrame(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods")
    parser.add_argument("--roles", default="explore")
    parser.add_argument("--tag", default="explore")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    methods = args.methods.split(",")
    table = agreement(methods, tuple(args.roles.split(",")))
    table.round(4).to_csv(OUT / f"site_descriptors_{args.tag}.csv", index=False)
    pd.set_option("display.width", 250)
    for value in ("icc", "pearson"):
        print(f"\nmedian {value} over 15 sites x 2 signals, by task and kind of descriptor")
        print(table.groupby(["task", "kind", "method"])[value].median().unstack()[methods].round(2).to_string())
    print("\nmedian over everything")
    print(table.groupby("method")[["icc", "pearson"]].median().reindex(methods).round(3).to_string())
    print("\nmedian ICC by signal and site group")
    print(table.groupby(["signal", "group", "method"]).icc.median().unstack()[methods].round(2).to_string())
