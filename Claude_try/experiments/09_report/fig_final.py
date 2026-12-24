"""Figures 4-7: the pipelines side by side, from tables/08_final/<group>/ (group = explore or confirm)."""
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import style

ROOT = Path(os.environ["CLAUDE_TRY"])
GROUP = sys.argv[1] if len(sys.argv) > 1 else "confirm"
RECOMMENDED = sys.argv[2] if len(sys.argv) > 2 else "hyb5"
T, F = ROOT / f"tables/08_final/{GROUP}", ROOT / "figures"
METHODS = [("body", "Body model (report, method 1)"), ("rout", "Routed export (report)"),
           ("r_mount_eq2", "Calibration only: frame + spectrum"), (RECOMMENDED, "Hybrid (recommended)")]
COLOR = dict(zip([m for m, _ in METHODS], [style.NEUTRAL, style.SERIES[3], style.SERIES[1], style.SERIES[0]]))
PEOPLE = {"confirm": "12 confirmation people, scored once", "explore": "23 explore people, participant-held-out folds"}[GROUP]
style.setup()


def grouped(ax, table, value, tasks, ylim, label_fmt="{:.2f}"):
    x = np.arange(len(tasks))
    width = 0.8 / len(METHODS)
    for k, (key, name) in enumerate(METHODS):
        v = [table[(table.task == t) & (table.method == key)][value].mean() for t in tasks]
        bars = ax.bar(x + (k - (len(METHODS) - 1) / 2) * width, v, width * 0.92, color=COLOR[key], label=name, edgecolor="white", linewidth=0.8)
        if key in ("body", RECOMMENDED):
            for bar in bars:
                if np.isfinite(bar.get_height()):
                    ax.text(bar.get_x() + bar.get_width() / 2, max(bar.get_height(), 0) + 0.012 * (ylim[1] - ylim[0]) * 1.2, label_fmt.format(bar.get_height()),
                            ha="center", va="bottom", fontsize=6.5)
    short = {"walk": "Walking", "tug": "TUG", "turn_360": "360°\nturn", "sit_to_stand": "Sit-to-\nstand", "sway": "Sway"}
    ax.set_xticks(x, [short[t] for t in tasks])
    ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)


# Figure 4: waveform agreement
w = pd.read_csv(T / "waveform.csv")
full = w[w.band.eq("full")]
fig, axes = plt.subplots(2, 3, figsize=(11.5, 5.8))
for row, (signal, name) in enumerate((("acc", "Accelerometer"), ("gyr", "Gyroscope"))):
    t = full[full.signal.eq(signal)]
    for col, (value, title, ylim) in enumerate((("r", "correlation, axes aligned per clip", (0, 1)), ("r_fixed", "correlation, no fitting to the clip", (-0.25, 1)),
                                                ("ratio", "virtual / worn amplitude", (0, 2.1)))):
        ax = axes[row, col]
        grouped(ax, t, value, style.TASK_ORDER, ylim)
        ax.set_title(f"{name}: {title}", fontsize=9)
        if value == "ratio":
            ax.axhline(1, color=style.MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
        if value == "r_fixed":
            ax.axhline(0, color=style.MUTED, lw=0.6, zorder=0)
handles, names = axes[0, 0].get_legend_handles_labels()
fig.suptitle("Waveform agreement with worn sensors, 0.1–6 Hz, all 15 sites", x=0.01, y=1.0, ha="left", fontsize=11, fontweight="bold")
fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.005, 0.965), ncol=4, fontsize=8)
fig.text(0.01, -0.01, f"Mean over people of each person's median clip and site. {PEOPLE}. Values are printed for the body model and the hybrid.", fontsize=7.5, color=style.MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.93))
style.save(fig, F / f"fig4_waveform_{GROUP}.png")

# Figure 5: amplitude by band in walking (the spectral side of the mismatch)
bands, blabel = ["slow", "mid", "high"], ["0.1–1 Hz", "1–3 Hz", "3–6 Hz"]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
for ax, (signal, name) in zip(axes, (("acc", "Accelerometer"), ("gyr", "Gyroscope"))):
    t = w[(w.signal == signal) & (w.task == "walk")]
    x = np.arange(len(bands))
    width = 0.8 / len(METHODS)
    for k, (key, label) in enumerate(METHODS):
        v = [t[(t.band == b) & (t.method == key)].ratio.mean() for b in bands]
        bars = ax.bar(x + (k - (len(METHODS) - 1) / 2) * width, v, width * 0.92, color=COLOR[key], label=label, edgecolor="white", linewidth=0.8)
        if key in ("body", RECOMMENDED):
            style.bar_labels(ax, bars, dy=0.03, size=7)
    ax.axhline(1, color=style.MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax.set_xticks(x, blabel)
    ax.set_title(f"{name}, walking")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Virtual / worn amplitude")
handles, names = axes[0].get_legend_handles_labels()
fig.suptitle("Amplitude by frequency band in walking", x=0.01, y=1.0, ha="left", fontsize=11, fontweight="bold")
fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=4, fontsize=7.5)
fig.text(0.01, -0.02, f"{PEOPLE}. Dashed line: equal amplitude.", fontsize=7.5, color=style.MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.88))
style.save(fig, F / f"fig5_amplitude_by_band_{GROUP}.png")

# Figure 6: classification transfer
c = pd.read_csv(T / "classification.csv")
task = c[c.label.eq("task")]
sets = ["all 15 sites", "legs and feet", "lumbar", "wrist (right)"]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
for ax, direction, title in zip(axes, ("worn -> virtual", "virtual -> worn"), ("Trained on worn sensors, tested on virtual", "Trained on virtual, tested on worn sensors")):
    x = np.arange(len(sets))
    width = 0.8 / len(METHODS)
    for k, (key, label) in enumerate(METHODS):
        t = task[(task.direction == direction) & (task.method == key)].set_index("sites").reindex(sets)
        bars = ax.bar(x + (k - (len(METHODS) - 1) / 2) * width, t.value, width * 0.92, color=COLOR[key], label=label, edgecolor="white", linewidth=0.8)
        ax.errorbar(x + (k - (len(METHODS) - 1) / 2) * width, t.value, yerr=[t.value - t.lower, t.upper - t.value], fmt="none", ecolor=style.INK, elinewidth=0.6, capsize=0)
        if key in ("body", RECOMMENDED):
            for xi, v, hi in zip(x + (k - (len(METHODS) - 1) / 2) * width, t.value, t.upper):
                ax.text(xi, hi + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    ref = task[(task.direction == "worn -> worn") & (task.method == METHODS[0][0])].set_index("sites").reindex(sets).value
    for xi, v in zip(x, ref):
        ax.plot([xi - 0.44, xi + 0.44], [v, v], color=style.INK, lw=1.2)
    ax.text(x[-1] + 0.46, ref.iloc[-1], "worn on\nworn", fontsize=7, va="center", ha="left", color=style.INK)
    ax.set_xticks(x, [s.replace(" (right)", "") for s in sets])
    ax.set_title(title, fontsize=9.5)
    ax.set_ylim(0, 1.08)
    ax.set_xlim(-0.85, len(sets) - 0.25)
    ax.axhline(0.2, color=style.MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax.grid(axis="x", visible=False)
axes[0].text(-0.83, 0.215, "chance", fontsize=7, color=style.MUTED, va="bottom")
axes[0].set_ylabel("Balanced accuracy, five tasks")
handles, names = axes[0].get_legend_handles_labels()
fig.suptitle("Task recognition across worn and virtual signals", x=0.01, y=1.0, ha="left", fontsize=11, fontweight="bold")
fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=4, fontsize=8)
fig.text(0.01, -0.02, f"{PEOPLE}. Whiskers: 95% intervals from participant resamples. Black line: worn-trained, worn-tested with the same features.", fontsize=7.5, color=style.MUTED)
fig.tight_layout(rect=(0, 0, 0.97, 0.9))
style.save(fig, F / f"fig6_classification_{GROUP}.png")

# Figure 7: agreement across people
d = pd.read_csv(T / "site_descriptors.csv")
cl = pd.read_csv(T / "clinical_by_task.csv")
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
for ax, value, title in zip(axes[:2], ("icc", "pearson"), ("Signal descriptors, 15 sites: ICC(A,1)", "Signal descriptors, 15 sites: Pearson r")):
    grouped(ax, d.groupby(["task", "method"])[value].median().reset_index(), value, style.TASK_ORDER, (0, 1))
    ax.set_title(title, fontsize=9.5)
cells = ["walk", "tug", "turn_360", "sit_to_stand", "sway open", "sway closed"]
cl = cl.rename(columns={"cell": "task"})
x = np.arange(len(cells))
width = 0.8 / len(METHODS)
for k, (key, label) in enumerate(METHODS):
    v = [cl[(cl.task == t) & (cl.method == key)].icc.mean() for t in cells]
    bars = axes[2].bar(x + (k - (len(METHODS) - 1) / 2) * width, v, width * 0.92, color=COLOR[key], edgecolor="white", linewidth=0.8)
    if key in ("body", RECOMMENDED):
        style.bar_labels(axes[2], bars, dy=0.012, size=6.5)
axes[2].set_xticks(x, ["Walking", "TUG", "360°\nturn", "Sit-to-\nstand", "Sway,\nopen", "Sway,\nclosed"])
axes[2].set_ylim(0, 1)
axes[2].grid(axis="x", visible=False)
axes[2].set_title("The report's clinical features: median ICC(A,1)", fontsize=9.5)
axes[0].set_ylabel("Median agreement across people")
handles, names = axes[0].get_legend_handles_labels()
fig.suptitle("Do people who differ on the worn sensors differ the same way on the virtual ones?", x=0.01, y=1.0, ha="left", fontsize=11, fontweight="bold")
fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.005, 0.95), ncol=4, fontsize=8)
fig.text(0.01, -0.02, f"{PEOPLE}. ICC rewards equal values; Pearson r only the ordering of people.", fontsize=7.5, color=style.MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.9))
style.save(fig, F / f"fig7_agreement_across_people_{GROUP}.png")
