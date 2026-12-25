"""19a. Is the fall-classification gap between virtual and worn sensors what measurement error predicts?

If a measure separates fallers from non-fallers by d standard deviations on the worn sensor (AUC = Phi(d / sqrt 2)), and the
virtual measure agrees with the worn one across people with correlation rho, the virtual measure separates the groups
by rho * d: AUC_virtual = Phi(rho * Phi^-1(AUC_worn)) (normal model; Faraggi 2000 gives the general treatment).
rho is taken as the median Spearman correlation, across people, between worn and virtual values of the measures the
worn-sensor fall model itself selected (experiment 11, agreement.py: computed without fall labels).
Inputs are the stored tables of experiment 11; no label is read here. The same formula, inverted, gives the agreement
that would be needed to come within 0.03 of the worn AUC.
"""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(os.environ["CLAUDE_TRY"])
SETS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["rout", "a40_hyb5"]
TABLE = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "tables/11_fall"
NAMES = {"walking": "6-min walk", "turn_360": "360-degree turn", "sit_to_stand": "5x sit-to-stand", "tug": "TUG",
         "sway_eyes_open": "Sway, eyes open", "sway_eyes_closed": "Sway, eyes closed"}

if __name__ == "__main__":
    auc = pd.read_csv(TABLE / "auc_by_test.csv")
    agree = pd.read_csv(TABLE / "feature_ranking_agreement.csv")
    auc = auc[auc.label.eq("prior2") & auc.task.ne("mean")]
    rows = []
    for arm in ("features", "embedding+features"):
        a = auc[auc.arm.eq(arm)].set_index("task")
        for task, label in NAMES.items():
            worn = a.loc[task, "worn"]
            z = norm.ppf(np.clip(worn, 0.5, 0.999))
            needed = norm.ppf(max(worn - 0.03, 0.5)) / z if z > 0 else np.nan
            for name in SETS:
                rho = agree[(agree.task.eq(task)) & agree.set.eq(name) & agree.measures.eq("picked")].median_spearman
                if not len(rho) or name not in a.columns:
                    continue
                rows.append(dict(model=arm, test=label, signals=name, worn_auc=worn, virtual_auc=a.loc[task, name],
                                 rank_agreement=float(rho.iloc[0]), predicted_auc=float(norm.cdf(rho.iloc[0] * z)),
                                 agreement_needed=needed))
    out = pd.DataFrame(rows)
    out["gap_observed"] = out.worn_auc - out.virtual_auc
    out["gap_predicted"] = out.worn_auc - out.predicted_auc
    out.round(3).to_csv(ROOT / "tables/19_fall_v2/a_attenuation.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(2).to_string(index=False))
    for arm, g in out.groupby("model"):
        for name, h in g.groupby("signals"):
            print(f"{arm:20s} {name:10s} mean worn AUC {h.worn_auc.mean():.3f} | virtual {h.virtual_auc.mean():.3f} | predicted from agreement {h.predicted_auc.mean():.3f}"
                  f" | r(observed, predicted) over tests {np.corrcoef(h.virtual_auc, h.predicted_auc)[0, 1]:.2f}")
