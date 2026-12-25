"""Figures 15-17 (second round): results on the confirmation people and the fall-classification comparison."""
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "09_report"))
import style

ROOT = Path(os.environ["CLAUDE_TRY"])
T, F = ROOT / "tables", ROOT / "figures"
ROLE = sys.argv[1] if len(sys.argv) > 1 else "confirm"
style.setup()
note = lambda fig, text, y=-0.02: fig.text(0.01, y, text, fontsize=7.5, color=style.MUTED, va="top")
title = lambda fig, text: fig.suptitle(text, x=0.01, y=1.0, ha="left", fontsize=11, fontweight="bold")
METHODS = [("rout", "Routed export (report)", style.SERIES[3]), ("hyb5", "Round-one hybrid", style.NEUTRAL), ("v4a_s_oe", "Round two", style.SERIES[0])]
people = "12 confirmation people (second use)" if ROLE == "confirm" else "23 explore people, participant-held-out folds"

# ---- Figure 15: waveform agreement by band
w = pd.read_csv(T / f"18_recipe_v2/{ROLE}/waveform.csv")
fig, axes = plt.subplots(2, 5, figsize=(13.2, 5.6), sharey=True)
for row, (signal, sname) in enumerate((("acc", "Accelerometer"), ("gyr", "Gyroscope"))):
    for ax, task in zip(axes[row], style.TASK_ORDER):
        x = np.arange(3)
        for k, (m, label, color) in enumerate(METHODS):
            v = [w[(w.task == task) & (w.signal == signal) & (w.band == b) & (w.method == m)].r.iloc[0] for b in ("slow", "mid", "high")]
            bars = ax.bar(x + (k - 1) * 0.27, v, 0.25, color=color, label=label, edgecolor="white", linewidth=1)
            if k == 2:
                style.bar_labels(ax, bars, size=6.5)
        ax.set_xticks(x, ["0.1–1", "1–3", "3–6"])
        ax.set_ylim(0, 1.0)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{style.TASK_LABEL[task]}" if row == 0 else "", fontsize=9.5)
        if row == 1:
            ax.set_xlabel("Band (Hz)")
    axes[row, 0].set_ylabel(f"{sname}: correlation with worn")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="upper right", bbox_to_anchor=(0.995, 1.0), fontsize=8)
title(fig, "Second round: the accelerometer gains are at 1–6 Hz; the gyroscope is unchanged")
note(fig, f"{people}. Every method is scored with the recording's clock offset removed. Values are printed for round two.\n"
          "Mean over people of each person's median clip and site, all 15 sites.")
fig.tight_layout(rect=(0, 0, 1, 0.95))
style.save(fig, F / f"fig15_waveform_by_band_{ROLE}.png")

# ---- Figure 16: standing, three views of the same four signals
c = pd.read_csv(T / f"18_recipe_v2/{ROLE}/clinical_features.csv", low_memory=False)
c = c[c.task.eq("sway")]
fam = c.groupby(["family", "condition", "method"]).spearman.median()
four = METHODS + [("v4a_s_x", "Round two, alternative standing signal", style.SERIES[2])]
fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
ax = axes[0]
x = np.arange(3)
for k, (m, label, color) in enumerate(four):
    v = [w[(w.task == "sway") & (w.signal == "acc") & (w.band == b) & (w.method == m)].r.iloc[0] for b in ("full", "slow", "mid")]
    bars = ax.bar(x + (k - 1.5) * 0.2, v, 0.19, color=color, label=label, edgecolor="white", linewidth=0.8)
    style.bar_labels(ax, bars, size=6.2)
ax.set_xticks(x, ["0.1–6 Hz", "0.1–1 Hz", "1–3 Hz"])
ax.set_ylim(0, 0.7)
ax.grid(axis="x", visible=False)
ax.set_ylabel("Accelerometer correlation with worn")
ax.set_title("Waveform")
for ax, family, name in ((axes[1], "Sway magnitude", "Ranking of people: sway magnitude"), (axes[2], "Sway frequency & shape", "Ranking of people: sway frequency and shape")):
    x = np.arange(2)
    for k, (m, label, color) in enumerate(four):
        v = [fam.loc[(family, cond, m)] for cond in ("eyes_open", "eyes_closed")]
        bars = ax.bar(x + (k - 1.5) * 0.2, v, 0.19, color=color, label=label, edgecolor="white", linewidth=0.8)
        style.bar_labels(ax, bars, size=6.2)
    ax.set_xticks(x, ["Eyes open", "Eyes closed"])
    ax.set_ylim(0, 1.0)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Median Spearman across people")
    ax.set_title(name)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=4, loc="upper right", bbox_to_anchor=(0.995, 1.0), fontsize=8)
title(fig, "Standing sway")
note(fig, f"{people}. Features: the report's own extractor and families. Ranking is what a classifier trained and tested on one kind of signal can use.")
fig.tight_layout(rect=(0, 0, 1, 0.93))
style.save(fig, F / f"fig16_standing_{ROLE}.png")

# ---- Figure 17: fall-history classification by test (only when experiment 19 has finished)
auc_file = T / "19_fall_v2/auc_by_test.csv"
if auc_file.exists():
    a = pd.read_csv(auc_file)
    a = a[a.label.eq("prior2") & a.arm.eq("embedding+features")].set_index("task")
    att = pd.read_csv(T / "19_fall_v2/a_attenuation.csv")
    att = att[att.model.eq("features")]
    tests = [("walking", "6-min walk"), ("turn_360", "360° turn"), ("sit_to_stand", "5× sit-to-stand"), ("tug", "TUG"), ("sway_eyes_open", "Sway,\neyes open"),
             ("sway_eyes_closed", "Sway,\neyes closed"), ("mean", "Mean of\nsix tests")]
    sets = [("worn", "Worn sensors", style.INK), ("rout", "Routed export (report)", style.SERIES[3]), ("a40_hyb5", "Round-one hybrid", style.NEUTRAL),
            ("a40v2_oe", "Round two", style.SERIES[0]), ("a40v2_x", "Round two, alternative standing", style.SERIES[2])]
    sets = [s for s in sets if s[0] in a.columns]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.0), gridspec_kw=dict(width_ratios=[1.75, 1]))
    ax = axes[0]
    x = np.arange(len(tests))
    width = 0.8 / len(sets)
    for k, (m, label, color) in enumerate(sets):
        bars = ax.bar(x + (k - (len(sets) - 1) / 2) * width, [a.loc[t, m] for t, _ in tests], width * 0.94, color=color, label=label, edgecolor="white", linewidth=0.6)
        if m in ("worn", "a40v2_oe"):
            style.bar_labels(ax, bars, size=6)
    ax.axhline(0.5, color=style.MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_xticks(x, [n for _, n in tests], fontsize=8)
    ax.set_ylim(0.3, 1.0)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Held-out AUC, two or more falls in the previous year")
    ax.set_title("Encoder + features model, by test")
    ax.legend(fontsize=7.5, ncol=3, loc="upper left")
    ax = axes[1]
    g = att[att.signals.eq("rout")]
    ax.plot([0.4, 1], [0.4, 1], color=style.GRID, lw=1)
    ax.scatter(g.predicted_auc, g.virtual_auc, s=38, color=style.SERIES[3], zorder=3)
    for r in g.itertuples():
        ax.annotate(r.test, (r.predicted_auc, r.virtual_auc), xytext=(5, 3), textcoords="offset points", fontsize=7, color=style.MUTED)
    ax.set_xlim(0.45, 0.95)
    ax.set_ylim(0.4, 0.95)
    ax.set_xlabel("AUC predicted from rank agreement with worn measures")
    ax.set_ylabel("AUC observed with the routed export")
    ax.set_title("The gap is what measurement error predicts")
    ax.text(0.03, 0.95, f"features model, r = {np.corrcoef(g.predicted_auc, g.virtual_auc)[0, 1]:.2f}", transform=ax.transAxes, fontsize=8, va="top", color=style.MUTED)
    title(fig, "Fall history: no signal set reaches the worn sensors; the gap follows from how well each test's measures rank people")
    note(fig, "6 cases among 37–40 people: the standard error of one AUC is about 0.1. Left: the project's analysis, unchanged, on each set of signals (experiments 11 and 19).\n"
              "Right: AUC_virtual = Φ(ρ·Φ⁻¹(AUC_worn)), ρ = median Spearman across people of the measures the worn-sensor model selected (no labels used for ρ).")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    style.save(fig, F / "fig17_fall_history.png")
