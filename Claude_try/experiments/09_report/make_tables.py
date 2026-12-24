"""Markdown summary tables for the README, written from tables/08_final/<group>/ so no number is typed by hand."""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(os.environ["CLAUDE_TRY"])
GROUP = sys.argv[1] if len(sys.argv) > 1 else "confirm"
REC = sys.argv[2] if len(sys.argv) > 2 else "hyb5"
T = ROOT / f"tables/08_final/{GROUP}"
NAMES = {"body": "Body model", "rout": "Routed export", "r_mount": "Frame only", "r_mount_eq2": "Calibration only", "tr_v2": "Translator, min. error",
         "hyb2_eq2": "Hybrid 2", "hyb3": "Hybrid 3", "hyb4": "Hybrid 4", REC: "**Hybrid (recommended)**"}
MAIN = ["body", "rout", "r_mount_eq2", "tr_v2", REC]
TASKS = [("walk", "Walking"), ("tug", "Timed Up and Go"), ("turn_360", "360° turn"), ("sit_to_stand", "Sit-to-stand"), ("sway", "Standing sway")]
out = []


def table(header, rows):
    out.append("| " + " | ".join(header) + " |")
    out.append("|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|")
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    out.append("")


w = pd.read_csv(T / "waveform.csv")
full = w[w.band.eq("full")]
for signal, label in (("acc", "Accelerometer"), ("gyr", "Gyroscope")):
    for value, what in (("r", "correlation after per-clip axis alignment"), ("r_fixed", "correlation with no fitting to the clip"), ("ratio", "virtual / worn amplitude"), ("nrmse", "error / worn RMS")):
        out.append(f"**{label}, {what}** (0.1–6 Hz, {GROUP} people)\n")
        rows = []
        for task, name in TASKS:
            t = full[(full.signal == signal) & (full.task == task)].set_index("method")
            cells = [f"{t.loc[m, value]:.2f}" for m in MAIN]
            if value in ("r", "r_fixed"):
                key = "r_minus_reference" if value == "r" else "r_fixed_minus_reference"
                lo, hi = ("r_diff_lower", "r_diff_upper") if value == "r" else ("r_fixed_diff_lower", "r_fixed_diff_upper")
                cells.append(f"{t.loc[REC, key]:+.2f} [{t.loc[REC, lo]:+.2f}, {t.loc[REC, hi]:+.2f}]")
            rows.append([name, *cells])
        header = ["Task", *[NAMES[m] for m in MAIN]] + (["Hybrid − routed [95% CI]"] if value in ("r", "r_fixed") else [])
        table(header, rows)

out.append(f"**Correlation by frequency band, {GROUP} people** (mean over the five tasks)\n")
rows = []
for signal, label in (("acc", "Accelerometer"), ("gyr", "Gyroscope")):
    for band, bl in (("slow", "0.1–1 Hz"), ("mid", "1–3 Hz"), ("high", "3–6 Hz")):
        t = w[(w.signal == signal) & (w.band == band)].groupby("method")[["r", "ratio"]].mean()
        rows.append([f"{label}, {bl}", *[f"{t.loc[m, 'r']:.2f} ({t.loc[m, 'ratio']:.2f})" for m in MAIN]])
table(["Signal and band: r (amplitude ratio)", *[NAMES[m] for m in MAIN]], rows)

d = pd.read_csv(T / "site_descriptors.csv")
out.append(f"**Signal descriptors at 15 sites, agreement across people** ({GROUP} people; median over 11 descriptors × 30 site-signals × 5 tasks)\n")
g = d.groupby("method")[["icc", "pearson"]].median()
by = d.groupby(["method", "kind"]).icc.median().unstack()
kinds = ["amplitude", "amplitude by band", "axis amplitude", "jerk", "frequency", "regularity"]
table(["Method", "ICC(A,1)", "Pearson r", *[f"ICC: {k}" for k in kinds]],
      [[NAMES[m], f"{g.loc[m, 'icc']:.2f}", f"{g.loc[m, 'pearson']:.2f}", *[f"{by.loc[m, k]:.2f}" for k in kinds]] for m in MAIN])

b = pd.read_csv(T / "clinical_bootstrap.csv")
o = pd.read_csv(T / "clinical_overall.csv").set_index("method")
out.append(f"**The report's clinical features, agreement across people** ({GROUP} people; {int(o.features.iloc[0])} features with at least 10 people)\n")
rows = []
for m in MAIN:
    r = b[(b.method == m) & (b.cell == "all tasks")].iloc[0]
    rows.append([NAMES[m], f"{r.median_icc:.2f} [{r.icc_lower:.2f}, {r.icc_upper:.2f}]", f"{r.minus_reference:+.2f} [{r.diff_lower:+.2f}, {r.diff_upper:+.2f}]",
                 f"{o.loc[m, 'pearson']:.2f}", f"{100 * o.loc[m, 'share_icc_at_least_0_5']:.0f}%"])
table(["Method", "Median ICC(A,1) [95% CI]", "Minus routed [95% CI]", "Median Pearson r", "Features with ICC ≥ 0.5"], rows)
cells = [("walk", "Walking"), ("tug", "Timed Up and Go"), ("turn_360", "360° turn"), ("sit_to_stand", "Sit-to-stand"), ("sway open", "Sway, eyes open"), ("sway closed", "Sway, eyes closed")]
rows = []
for cell, name in cells:
    line = [name]
    for m in MAIN:
        r = b[(b.method == m) & (b.cell == cell)]
        line.append(f"{r.median_icc.iloc[0]:.2f}" if len(r) else "—")
    r = b[(b.method == REC) & (b.cell == cell)]
    line.append(f"{r.minus_reference.iloc[0]:+.2f} [{r.diff_lower.iloc[0]:+.2f}, {r.diff_upper.iloc[0]:+.2f}]" if len(r) else "—")
    rows.append(line)
table(["Median ICC by task", *[NAMES[m] for m in MAIN], "Hybrid − routed [95% CI]"], rows)
f = pd.read_csv(T / "clinical_by_family.csv")
sway = f[f.family.isin(["Sway magnitude", "Sway frequency & shape"])]
rows = [[f"{fam}, {cell.replace('sway ', 'eyes ')}", *[f"{sway[(sway.family == fam) & (sway.cell == cell) & (sway.method == m)].icc.iloc[0]:.2f}" for m in MAIN]]
        for fam in ("Sway magnitude", "Sway frequency & shape") for cell in ("sway open", "sway closed") if len(sway[(sway.family == fam) & (sway.cell == cell)])]
if rows:
    table(["Sway families, median ICC", *[NAMES[m] for m in MAIN]], rows)

c = pd.read_csv(T / "classification.csv")
out.append(f"**Task recognition, balanced accuracy [95% CI]** ({GROUP} people; chance 0.20)\n")
rows = []
for sites in ("all 15 sites", "legs and feet", "lumbar", "wrist (right)"):
    ref = c[(c.label == "task") & (c.sites == sites) & (c.direction == "worn -> worn")].iloc[0]
    for direction, dl in (("worn -> virtual", "worn → virtual"), ("virtual -> worn", "virtual → worn")):
        t = c[(c.label == "task") & (c.sites == sites) & (c.direction == direction)].set_index("method")
        rows.append([f"{sites}, {dl}", f"{ref.value:.2f}", *[f"{t.loc[m, 'value']:.2f} [{t.loc[m, 'lower']:.2f}, {t.loc[m, 'upper']:.2f}]" for m in MAIN]])
table(["Sensors, train → test", "Worn → worn", *[NAMES[m] for m in MAIN]], rows)
out.append(f"**Eyes open against eyes closed, ROC AUC [95% CI]** ({GROUP} people; chance 0.50)\n")
rows = []
for sites in ("all 15 sites", "lumbar"):
    ref = c[(c.label == "eyes") & (c.sites == sites) & (c.direction == "worn -> worn")].iloc[0]
    for direction, dl in (("worn -> virtual", "worn → virtual"), ("virtual -> worn", "virtual → worn")):
        t = c[(c.label == "eyes") & (c.sites == sites) & (c.direction == direction)].set_index("method")
        rows.append([f"{sites}, {dl}", f"{ref.value:.2f} [{ref.lower:.2f}, {ref.upper:.2f}]", *[f"{t.loc[m, 'value']:.2f} [{t.loc[m, 'lower']:.2f}, {t.loc[m, 'upper']:.2f}]" for m in MAIN]])
table(["Sensors, train → test", "Worn → worn", *[NAMES[m] for m in MAIN]], rows)

others = [m for m in ("r_mount", "hyb2_eq2", "hyb3", "hyb4") if m in set(full.method)]
if others:
    out.append(f"**The other variants that were scored** ({GROUP} people)\n")
    rows = []
    for m in others + [REC]:
        acc = full[(full.signal == "acc") & (full.method == m)].set_index("task").r
        ct = c[(c.label == "task") & (c.sites == "all 15 sites") & (c.method == m)].set_index("direction").value
        ci = b[(b.method == m) & (b.cell == "all tasks")].median_icc.iloc[0]
        rows.append([NAMES[m], f"{acc['walk']:.2f}", f"{acc['sway']:.2f}", f"{d[d.method == m].icc.median():.2f}", f"{d[d.method == m].pearson.median():.2f}", f"{ci:.2f}",
                     f"{ct['virtual -> worn']:.2f}", f"{ct['worn -> virtual']:.2f}"])
    table(["Method", "Acc. r, walking", "Acc. r, sway", "Descriptor ICC", "Descriptor Pearson", "Clinical ICC", "Task, virtual → worn", "Task, worn → virtual"], rows)

path = T.parent / f"summary_{GROUP}.md"
path.write_text("\n".join(out))
print("wrote", path)
