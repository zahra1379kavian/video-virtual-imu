"""15e. Does a signal show the known effect of closing the eyes on standing sway, person by person?

Removing vision increases sway. The worn lumbar sensor shows it within people; a virtual signal that measures sway
should show the same. For every evaluation person with both conditions: sway size = horizontal SD of the lumbar
accelerometer after the extractor's 3.5 Hz low-pass (as in 15c), and the within-person ratio eyes closed / eyes open.
Reported per signal: median ratio with a participant-bootstrap interval, share of people with more sway eyes closed,
Wilcoxon signed-rank p for the log ratio, agreement with the worn ratio (Spearman, and share with the same direction).
No fitting; reads the per-clip table of 15c (run that first). Signals as named in 15c.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/15_sway"
NAMES = {"worn": "Worn lumbar sensor", "body": "Body model alone (GVHMR + WIMUSim)", "rout": "Report's pipeline (10 Hz tracks)",
         "at10_grav": "10 Hz tracks, pendulum, no fitted gain", "lk30_full": "30 Hz full-resolution tracks, pendulum",
         "fuse_grav": "10 Hz below 0.5 Hz + 30 Hz above, gravity term"}

if __name__ == "__main__":
    t = pd.read_pickle(vimu.PRIVATE / "15c_magnitude.pkl")
    t = t[t.band.eq("lp3.5")]
    p = t.groupby(["method", "subject", "condition"]).total.mean().unstack("condition").dropna()
    p["log_ratio"] = np.log(p.eyes_closed / p.eyes_open)
    worn = p.loc["worn"]
    rng = np.random.default_rng(20261224)
    rows = []
    for method, label in NAMES.items():
        v = p.loc[method].reindex(worn.index).dropna()
        w = worn.loc[v.index]
        x = v.log_ratio.to_numpy()
        boot = np.exp(np.median(x[rng.integers(len(x), size=(4000, len(x)))], axis=1))
        rows.append(dict(signal=label, people=len(x), median_ratio=float(np.exp(np.median(x))), ratio_low=float(np.quantile(boot, .025)),
                         ratio_high=float(np.quantile(boot, .975)), share_more_sway_eyes_closed=float((x > 0).mean()), wilcoxon_p=float(wilcoxon(x)[1]),
                         spearman_with_worn_ratio=np.nan if method == "worn" else float(spearmanr(w.log_ratio, v.log_ratio)[0]),
                         share_same_direction_as_worn=np.nan if method == "worn" else float((np.sign(w.log_ratio) == np.sign(v.log_ratio)).mean())))
    out = pd.DataFrame(rows)
    out.round(3).to_csv(OUT / "e_eyes_closed_effect.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(2).to_string(index=False))
