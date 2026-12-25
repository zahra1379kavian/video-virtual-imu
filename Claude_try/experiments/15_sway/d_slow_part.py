"""15d. What the assembly step of the first round did to standing signals.

`stages.assemble` builds a full signal as (body model's part below 0.1 Hz) + (method's part above 0.1 Hz). For the
report's routed standing signal after the mount rotation (first round, `r_mount`), explore people, this compares
  routed, as exported           the study's file
  dynamic part only             `r_mount` without anything below 0.1 Hz
  assembled (first round)       `r_mount` as scored and passed to the feature extractor in round one
  body model's slow part        what assembly added
on waveform agreement (lumbar and all sites, scored with the clock offset removed) and on how well people are ranked by
the lumbar horizontal SD after the extractor's 3.5 Hz low-pass. No fitting.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import spearmanr

import dataset
import splits
import stages
import sync
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/15_sway"

if __name__ == "__main__":
    people = splits.people()["explore"]
    cat = vimu.catalog()
    cat = cat[cat.subject.isin(people) & cat.task.eq("sway")]
    rows, feat = [], []
    for row in cat.to_dict("records"):
        clip = vimu.load(row["clip_id"])
        fs = float(clip["fs"])
        path = stages.PRED / "r_mount" / f"{row['clip_id']}.npz"
        if not path.exists():
            continue
        with np.load(path) as f:
            dyn = dataset.unflat(f["dyn"][:, :45].astype(float))
            assembled = f["acc"].astype(float)                       # as stored by round one
        k = stages.TASKS.index("sway")
        mounts = None
        old = np.stack([stages.slow_part(clip["body_acc"][s].astype(float), fs) for s in range(15)])    # slow part, nominal frame
        est = {"routed, as exported": clip["rout_acc"].astype(float), "dynamic part only": dyn,
               "body model's slow part": old - old.mean(1, keepdims=True), "assembled (first round)": assembled}
        lag = sync.lag_samples(row["clip_id"], fs)
        low = lambda x: sosfiltfilt(butter(4, 3.5, fs=fs, output="sos"), x[:, :2] - x[:, :2].mean(0), axis=0)
        sd = {name: float(np.hypot(*low(x[0]).std(0))) for name, x in est.items()}
        sd["worn"] = float(np.hypot(*low(clip["real_acc"][0].astype(float)).std(0)))
        feat.append(sd | dict(subject=row["subject"], condition=row["condition"]))
        for name, x in est.items():
            for r in vimu.waveform_rows(clip, x, "acc", bands={"full": (0.1, 6.0), "0.1-0.5": (0.1, 0.5)}, lag=lag):
                rows.append(r | dict(method=name, subject=row["subject"]))
    wave = vimu.by_person(pd.DataFrame(rows), ["r"], ["method", "band"]).pivot_table(index="method", columns="band", values="r")
    f = pd.DataFrame(feat).groupby(["condition", "subject"]).mean(numeric_only=True)
    rank = pd.DataFrame({cond: {m: spearmanr(g["worn"], g[m])[0] for m in g.columns if m != "worn"} for cond, g in f.groupby(level="condition")})
    size = f.groupby(level="condition").median().T
    out = wave.join(rank.add_prefix("rank_agreement_"), how="outer").join(size.add_prefix("median_sd_"), how="outer")
    out.round(3).to_csv(OUT / "d_slow_part.csv")
    pd.set_option("display.width", 220)
    print(out.round(3).to_string())
