"""Figure 10: fall classification by signal source, from tables/11_fall/ (experiment 11)."""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style

ROOT = Path(os.environ["CLAUDE_TRY"])
T, F = ROOT / "tables/11_fall", ROOT / "figures"
TESTS = [("walking", "Six-minute walk"), ("turn_360", "360° turn"), ("sit_to_stand", "Five sit-to-stands"), ("tug", "Timed Up and Go"),
         ("sway_eyes_open", "Sway, eyes open"), ("sway_eyes_closed", "Sway, eyes closed"), ("mean", "Mean of six tests")]
SOURCES = [("worn", "Worn sensors", style.INK, "D"), ("rout", "Routed export (existing figure)", style.SERIES[3], "o"),
           ("a40_r_mount_eq2", "Calibration only", style.SERIES[1], "o"), ("a40_hyb5", "Recommended pipeline", style.SERIES[0], "o")]
style.setup()

auc = pd.read_csv(T / "auc_by_test.csv")
auc = auc[auc.label.eq("prior2") & auc.arm.eq("embedding+features")].set_index("task")
diff = pd.read_csv(T / "differences.csv")
diff = diff[diff.label.eq("prior2") & diff.model.eq("fpf") & diff.against.eq("rout")].set_index("set")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.6, 4.5), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.86))
y = np.arange(len(TESTS))[::-1].astype(float)
y[-1] -= 0.45                                             # set the mean apart
for row, (key, _) in zip(y, TESTS):
    values = [auc.loc[key, s] for s, *_ in SOURCES]
    ax.fill_betweenx([row - 0.3, row + 0.3], min(values), max(values), color=style.GRID, alpha=0.55, lw=0, zorder=1)
for (s, name, colour, marker), shift in zip(SOURCES, (0.21, 0.07, -0.07, -0.21)):   # small vertical steps keep equal values visible
    values = [auc.loc[key, s] for key, _ in TESTS]
    ax.scatter(values, y + shift, s=52 if marker == "o" else 42, color=colour, marker=marker, edgecolor="white", linewidth=1.0, zorder=3, label=name)
for row, (key, _) in zip(y, TESTS):
    ax.text(1.02, row, f"{auc.loc[key, 'worn']:.2f}   {auc.loc[key, 'rout']:.2f}   {auc.loc[key, 'a40_hyb5']:.2f}", va="center", ha="left",
            fontsize=8, color=style.INK, transform=ax.get_yaxis_transform(), fontweight="bold" if key == "mean" else "normal")
ax.text(1.02, y[0] + 0.72, "worn  routed  recom.", va="center", ha="left", fontsize=7, color=style.MUTED, transform=ax.get_yaxis_transform())
ax.axvline(0.5, color=style.MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
ax.text(0.495, y[0] + 0.5, "chance", ha="right", va="top", fontsize=7, color=style.MUTED)
ax.set_yticks(y, [name for _, name in TESTS])
ax.set_xlim(0.3, 1.0)
ax.set_ylim(y[-1] - 0.6, y[0] + 0.6)
ax.set_xlabel("Held-out AUC (leave-pair-out)")
ax.grid(axis="y", visible=False)
ax.set_title("Two or more falls in the previous year, sensors only", fontsize=9.5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=8, handletextpad=0.2, columnspacing=1.2)

rows = [("worn", "Worn sensors", style.INK), ("a40_hyb5", "Recommended pipeline", style.SERIES[0]), ("delivered_hyb5", "Recommended, as exported", style.SERIES[0]),
        ("a40_r_mount_eq2", "Calibration only", style.SERIES[1]), ("a40_tr_v2", "Translator alone", style.SERIES[2]), ("body", "Body model", style.NEUTRAL)]
rows = [r for r in rows if r[0] in diff.index]
yy = np.arange(len(rows))[::-1]
for row, (key, name, colour) in zip(yy, rows):
    d = diff.loc[key]
    bx.barh(row, d.shuffled_high - d.shuffled_low, left=d.shuffled_low, height=0.62, color=style.GRID, zorder=1)
    bx.plot([d.ci_low, d.ci_high], [row, row], color=colour, lw=1.6, zorder=2)
    bx.scatter([d.difference], [row], s=58, color=colour, edgecolor="white", linewidth=1.2, zorder=3)
    bx.text(1.02, row, f"{d.difference:+.3f}", va="center", ha="left", fontsize=8, transform=bx.get_yaxis_transform())
bx.axvline(0, color=style.MUTED, lw=0.8, zorder=0)
bx.set_xlim(-0.21, 0.21)
bx.set_yticks(yy, [name for _, name, _ in rows])
bx.set_ylim(-0.6, len(rows) - 0.4)
bx.set_xlabel("Mean AUC minus the routed export's")
bx.grid(axis="y", visible=False)
bx.set_title("Difference to the routed export", fontsize=9.5)
fig.suptitle("Fall classification with the new signals: no improvement shown", x=0.01, y=1.02, ha="left", fontsize=11, fontweight="bold")
fig.text(0.01, -0.12, "Same code, people and models as the existing figure (6 cases among 37 to 40 people). Right: line = interval from resampling people; "
         "grey = differences that arise with shuffled labels (central 95%).", fontsize=7.5, color=style.MUTED)
style.save(fig, F / "fig10_fall_classification.png")
