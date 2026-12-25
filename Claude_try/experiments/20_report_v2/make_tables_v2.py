"""Summary tables of the second round for one group of people (argument: explore or confirm).

Reads private/scores (all with the clock offset removed) and tables/18_recipe_v2/<role>/, writes
tables/18_recipe_v2/summary_<role>.md and paired differences with participant-bootstrap intervals to
tables/18_recipe_v2/<role>/paired_differences.csv. Run with env_v2.sh sourced.
"""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import score
import vimu

ROLE = sys.argv[1] if len(sys.argv) > 1 else "confirm"
ROOT = Path(os.environ["CLAUDE_TRY"]) / "tables/18_recipe_v2"
D = ROOT / ROLE
NEW, OLD, REPORT = "v4a_s_oe", "hyb5", "rout"
NAMES = {"body": "Body model", "rout": "Routed export (report)", "hyb5": "Round-one hybrid", "v4_cal": "Round-two calibration only",
         "tr_v4a": "Translator, min. error", "v4a_hyb5": "Round-one logic, new inputs", "v4a_s_oe": "**Round two (recommended)**",
         "v4a_s_x": "Round two, alternative standing"}
TASKS = {"walk": "Walking", "tug": "Timed Up and Go", "turn_360": "360° turn", "sit_to_stand": "Sit-to-stand", "sway": "Standing sway"}
BANDS = {"full": "0.1–6 Hz", "slow": "0.1–1 Hz", "mid": "1–3 Hz", "high": "3–6 Hz"}
SEED = 20261224


def person_table(name):
    t = score.score(name, (ROLE,))
    return t.groupby(["task", "signal", "band", "subject"])[["r", "r_fixed", "ratio"]].median()


def paired(a, b, draws=4000):
    """Mean difference a - b across people with a 95% participant-bootstrap interval, per task, signal and band."""
    rng = np.random.default_rng(SEED)
    rows = []
    d = (a - b).dropna()
    for key, g in d.groupby(level=["task", "signal", "band"]):
        v = g.r.to_numpy()
        pick = rng.integers(len(v), size=(draws, len(v)))
        lo, hi = np.quantile(v[pick].mean(1), [0.025, 0.975])
        rows.append(dict(zip(["task", "signal", "band"], key)) | dict(difference=v.mean(), lower=lo, upper=hi, people=len(v)))
    return pd.DataFrame(rows)


def cell(x, lo=None, hi=None):
    return f"{x:.2f}" if lo is None else f"{x:+.2f} [{lo:.2f}, {hi:.2f}]"


def md(frame):
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] + ["---:"] * (len(cols) - 1)) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.to_numpy()]
    return "\n".join(lines)


if __name__ == "__main__":
    assert score.SYNC
    methods = [m for m in NAMES if (score.SCORES / f"{m}__{ROLE}__sync.pkl").exists()]
    people = {m: person_table(m) for m in methods}
    diff_old = paired(people[NEW], people[OLD]).assign(against=OLD)
    diff_rep = paired(people[NEW], people[REPORT]).assign(against=REPORT)
    pd.concat([diff_old, diff_rep]).round(4).to_csv(D / "paired_differences.csv", index=False)
    mean = {m: p.groupby(level=["task", "signal", "band"]).mean() for m, p in people.items()}
    out = [f"# Second round: {ROLE} people\n", "All scores with the recording's clock offset removed (the same offset for every method). "
           "r after the report's per-clip axis alignment unless stated; mean over people of each person's median clip and site.\n"]
    for signal, label in (("acc", "Accelerometer"), ("gyr", "Gyroscope")):
        rows = []
        for task, tname in TASKS.items():
            g = lambda m, band="full", col="r": mean[m].loc[(task, signal, band), col]
            a = diff_old[(diff_old.task == task) & (diff_old.signal == signal) & (diff_old.band == "full")].iloc[0]
            b = diff_rep[(diff_rep.task == task) & (diff_rep.signal == signal) & (diff_rep.band == "full")].iloc[0]
            rows.append([tname, cell(g(REPORT)), cell(g(OLD)), cell(g(NEW)), cell(a.difference, a.lower, a.upper), cell(b.difference, b.lower, b.upper),
                         cell(g(NEW, col="r_fixed")), cell(g(NEW, col="ratio"))])
        out += [f"## {label}, 0.1–6 Hz\n", md(pd.DataFrame(rows, columns=["Task", "Report's export", "Round one", "Round two", "Round two − round one [95% CI]",
                                                                           "Round two − export [95% CI]", "Round two, no fitting to the clip", "Amplitude ratio"])), ""]
    rows = []
    for task, tname in TASKS.items():
        for signal in ("acc", "gyr"):
            row = [tname, "accelerometer" if signal == "acc" else "gyroscope"]
            for band in ("slow", "mid", "high"):
                row += [f"{mean[REPORT].loc[(task, signal, band), 'r']:.2f} / {mean[OLD].loc[(task, signal, band), 'r']:.2f} / {mean[NEW].loc[(task, signal, band), 'r']:.2f}"]
            a = diff_old[(diff_old.task == task) & (diff_old.signal == signal) & (diff_old.band == "high")].iloc[0]
            rows.append(row + [cell(a.difference, a.lower, a.upper)])
    out += ["## By band: export / round one / round two\n", md(pd.DataFrame(rows, columns=["Task", "Signal", "0.1–1 Hz", "1–3 Hz", "3–6 Hz", "3–6 Hz: round two − round one [95% CI]"])), ""]
    rows = [[NAMES[m]] + [cell(mean[m].loc[(task, "acc", "full"), "r"]) for task in TASKS] + [cell(mean[m].loc[(task, "gyr", "full"), "r"]) for task in TASKS] for m in methods]
    out += ["## Every method scored (r, 0.1–6 Hz)\n", md(pd.DataFrame(rows, columns=["Method"] + [f"acc {t}" for t in TASKS.values()] + [f"gyr {t}" for t in TASKS.values()])), ""]
    if (D / "site_descriptors.csv").exists():
        desc = pd.read_csv(D / "site_descriptors.csv")
        t = desc.groupby("method")[["icc", "pearson", "spearman"]].median().reindex(methods)
        bt = desc.groupby(["task", "method"])[["icc", "spearman"]].median().unstack("task")
        rows = [[NAMES[m], cell(t.loc[m, "icc"]), cell(t.loc[m, "pearson"]), cell(t.loc[m, "spearman"]), cell(bt.loc[m, ("icc", "sway")]), cell(bt.loc[m, ("spearman", "sway")])] for m in methods]
        out += ["## Plain descriptors at 15 sites (median over descriptors)\n",
                md(pd.DataFrame(rows, columns=["Method", "ICC", "Pearson", "Spearman", "ICC, standing", "Spearman, standing"])), ""]
    if (D / "clinical_features.csv").exists():
        c = pd.read_csv(D / "clinical_features.csv", low_memory=False)
        c["cell"] = np.where(c.task.eq("sway"), "sway " + c.condition.str.replace("eyes_", ""), c.task)
        overall = c.groupby("method")[["icc", "pearson", "spearman"]].median().reindex(methods)
        by = c.groupby(["cell", "method"])[["icc", "spearman"]].median().unstack("cell")
        cells = ["walk", "tug", "turn_360", "sit_to_stand", "sway open", "sway closed"]
        rows = [[NAMES[m], cell(overall.loc[m, "icc"]), cell(overall.loc[m, "spearman"])] + [f"{by.loc[m, ('icc', k)]:.2f} / {by.loc[m, ('spearman', k)]:.2f}" for k in cells] for m in methods]
        out += ["## The report's clinical features: median ICC and Spearman across people (by task: ICC / Spearman)\n",
                md(pd.DataFrame(rows, columns=["Method", "ICC", "Spearman"] + cells)), ""]
        fam = c[c.task.eq("sway")].groupby(["family", "condition", "method"]).spearman.median().unstack("method")
        keep = [k for k in fam.index if k[0] in ("Sway magnitude", "Sway frequency & shape", "Speed & range", "Sway complexity")]
        rows = [[f"{k[0]}, {k[1].replace('eyes_', 'eyes ')}"] + [cell(fam.loc[k, m]) for m in methods] for k in keep]
        out += ["## Standing: ranking of people (Spearman) by feature family\n", md(pd.DataFrame(rows, columns=["Family"] + [NAMES[m] for m in methods])), ""]
        if (D / "clinical_bootstrap.csv").exists():
            boot = pd.read_csv(D / "clinical_bootstrap.csv")
            b = boot[boot.cell.eq("all tasks")].set_index("method").reindex(methods)
            rows = [[NAMES[m], f"{b.loc[m, 'median_icc']:.2f} [{b.loc[m, 'icc_lower']:.2f}, {b.loc[m, 'icc_upper']:.2f}]",
                     cell(b.loc[m, "minus_reference"], b.loc[m, "diff_lower"], b.loc[m, "diff_upper"])] for m in methods]
            out += ["## Clinical features: median ICC with participant-bootstrap interval, and difference from the export\n",
                    md(pd.DataFrame(rows, columns=["Method", "Median ICC [95% CI]", "Minus export [95% CI]"])), ""]
    if (D / "classification.csv").exists():
        k = pd.read_csv(D / "classification.csv")
        t = k[k.label.eq("task")].pivot_table(index=["sites", "method"], columns="direction", values="value")
        rows = [[sites, NAMES[m]] + [cell(t.loc[(sites, m), dcol]) for dcol in ("worn -> worn", "worn -> virtual", "virtual -> worn", "virtual -> virtual")]
                for sites in ("all 15 sites", "lumbar", "wrist (right)") for m in methods if (sites, m) in t.index]
        out += ["## Task recognition (balanced accuracy)\n", md(pd.DataFrame(rows, columns=["Sensors", "Method", "worn → worn", "worn → virtual", "virtual → worn", "virtual → virtual"])), ""]
        e = k[k.label.eq("eyes")].pivot_table(index=["sites", "method"], columns="direction", values="value")
        rows = [[sites, NAMES[m]] + [cell(e.loc[(sites, m), dcol]) for dcol in ("worn -> worn", "worn -> virtual", "virtual -> worn", "virtual -> virtual")]
                for sites in ("all 15 sites", "lumbar") for m in methods if (sites, m) in e.index]
        out += ["## Eyes open against closed in standing (ROC AUC)\n", md(pd.DataFrame(rows, columns=["Sensors", "Method", "worn → worn", "worn → virtual", "virtual → worn", "virtual → virtual"])), ""]
    (ROOT / f"summary_{ROLE}.md").write_text("\n".join(out))
    print("\n".join(out))
