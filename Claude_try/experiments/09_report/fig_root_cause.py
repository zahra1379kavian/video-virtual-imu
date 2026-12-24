"""Figures 1-3: where the existing body-model signal loses agreement, and how far any model could go."""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style

ROOT = Path(os.environ["CLAUDE_TRY"])
T, F = ROOT / "tables/01_root_cause", ROOT / "figures"
style.setup()

# Figure 1: correlation and amplitude by frequency band, body model, every task
a = pd.read_csv(T / "a_baseline_by_group.csv")
a = a[a.source.eq("body")]
people = a.groupby(["task", "signal", "band"])[["r", "ratio"]].mean().reset_index()      # mean over the four site groups
bands, labels = ["slow", "mid", "high"], ["0.1–1 Hz", "1–3 Hz", "3–6 Hz"]
fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.6), sharex=True)
for col, (signal, name) in enumerate((("acc", "Accelerometer"), ("gyr", "Gyroscope"))):
    for row, (value, ylabel) in enumerate((("r", "Correlation with worn sensor"), ("ratio", "Virtual / worn amplitude"))):
        ax = axes[row, col]
        x = np.arange(len(style.TASK_ORDER))
        for k, band in enumerate(bands):
            v = [people[(people.task == t) & (people.signal == signal) & (people.band == band)][value].iloc[0] for t in style.TASK_ORDER]
            bars = ax.bar(x + (k - 1) * 0.26, v, 0.24, color=style.BLUES[k + 1], label=labels[k], edgecolor="white", linewidth=1)
            style.bar_labels(ax, bars, dy=0.01 if value == "r" else 0.03, size=6.5)
        if value == "ratio":
            ax.axhline(1, color=style.MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
            ax.set_ylim(0, 2.6)
        else:
            ax.set_ylim(-0.05, 1.0)
        ax.set_xticks(x, [style.TASK_LABEL[t].replace(" ", "\n", 1) if len(style.TASK_LABEL[t]) > 9 else style.TASK_LABEL[t] for t in style.TASK_ORDER])
        ax.grid(axis="x", visible=False)
        if col == 0:
            ax.set_ylabel(ylabel)
        if row == 0:
            ax.set_title(name)
handles, names = axes[0, 0].get_legend_handles_labels()
fig.suptitle("Body-model virtual IMU against worn IMU: agreement is confined to slow motion", x=0.01, y=1.0, ha="left", fontsize=11, fontweight="bold")
fig.legend(handles, names, title="Frequency band", ncol=3, loc="upper right", bbox_to_anchor=(0.995, 1.005), fontsize=8, title_fontsize=8)
fig.text(0.01, -0.02, "Mean over four site groups of each person's median clip, 35 evaluation people. Correlation after the report's cross-half rotation.\n"
         "Dashed line: virtual and worn amplitude equal.", fontsize=7.5, color=style.MUTED, va="top")
fig.tight_layout(rect=(0, 0, 1, 0.95))
style.save(fig, F / "fig1_band_agreement.png")

# Figure 2: which component of the accelerometer is wrong (walking and sit-to-stand, by site group)
c = pd.read_csv(T / "c_gravity_translation_by_group.csv")
c = c[c.band.eq("full")]
groups, glabel = ["trunk", "arm", "leg", "foot"], ["Trunk,\nhead", "Arms,\nhands", "Thighs,\nshanks", "Feet"]
series = [("r_full", "Virtual signal as is"), ("r_perfect_orientation", "Worn orientation, video translation"), ("r_perfect_translation", "Video orientation, worn translation")]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), sharey=True)
for ax, task in zip(axes, ("walk", "turn_360", "sit_to_stand")):
    x = np.arange(len(groups))
    for k, (key, name) in enumerate(series):
        v = [c[(c.task == task) & (c.group == g)][key].iloc[0] for g in groups]
        bars = ax.bar(x + (k - 1) * 0.27, v, 0.25, color=style.SERIES[k], label=name, edgecolor="white", linewidth=1)
        if k != 1:                                   # label the starting point and the worn-translation bar only
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2 - (0.06 if k == 0 else 0), bar.get_height() + 0.015, f"{bar.get_height():.2f}",
                        ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, glabel)
    ax.set_title(style.TASK_LABEL[task])
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Accelerometer correlation with worn")
handles, names = axes[0].get_legend_handles_labels()
fig.suptitle("Swapping in one worn component at a time: translation, not orientation, is what the video gets wrong", x=0.01, y=1.0, ha="left", fontsize=11, fontweight="bold")
fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=3, fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.9))
style.save(fig, F / "fig2_gravity_translation.png")

# Figure 3: ladder for the trunk accelerometer in walking
base = c[(c.task == "walk") & (c.group == "trunk")].iloc[0]
tmpl = pd.read_csv(T / "f_phase_template_walk.csv")
tm = lambda name: tmpl[(tmpl.variant == name) & (tmpl.signal == "acc") & (tmpl.group == "trunk")].r.iloc[0]
final = ROOT / "tables/08_final/explore/waveform_by_site.csv"
rows = [("Body model as is", base.r_full, "method")]
if final.exists():
    w = pd.read_csv(final)
    w = w[(w.task == "walk") & (w.signal == "acc") & w.site.isin(["lumbar", "sternum", "forehead"])]
    got = w.groupby("method").r.mean()
    for key, name in (("r_mount_eq2", "Frame and spectrum calibration only"), ("tr_v2", "Learned translator (all 15 sites)")):
        if key in got:
            rows.append((name, got[key], "method"))
rows += [("Average-gait template, phase from video", tm("population template, video phase"), "method"),
         ("Average-gait template, phase from worn shanks", tm("population template, worn phase"), "ceiling"),
         ("Person's own template, phase from worn shanks", tm("personal template, worn phase"), "ceiling"),
         ("Video orientation with worn translation", base.r_perfect_translation, "ceiling")]
fig, ax = plt.subplots(figsize=(7.6, 0.42 * len(rows) + 1.2))
y = np.arange(len(rows))[::-1]
colors = [style.SERIES[0] if kind == "method" else style.NEUTRAL for _, _, kind in rows]
bars = ax.barh(y, [v for _, v, _ in rows], 0.62, color=colors, edgecolor="white", linewidth=1)
for yi, (_, v, _) in zip(y, rows):
    ax.text(v + 0.012, yi, f"{v:.2f}", va="center", fontsize=8)
ax.set_yticks(y, [n for n, _, _ in rows])
ax.set_xlim(0, 1.05)
ax.set_xlabel("Correlation with the worn accelerometer, 0.1–6 Hz (trunk and head sites, walking)")
ax.grid(axis="y", visible=False)
handles = [plt.Rectangle((0, 0), 1, 1, color=style.SERIES[0]), plt.Rectangle((0, 0), 1, 1, color=style.NEUTRAL)]
ax.legend(handles, ["Uses the test person's video only", "Ceiling: uses the test person's worn sensors"], loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=8)
ax.set_title("How far can a model go without measuring translation better?", pad=26)
fig.tight_layout()
style.save(fig, F / "fig3_ceiling_ladder.png")
