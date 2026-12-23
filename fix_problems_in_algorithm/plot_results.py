"""Render PNG figures using only the aggregate tables."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
TABLES = HERE / "tables"
BLUE, RED, INK = "#14678A", "#B44C20", "#182E3A"
FONT = "Times New Roman"


def setup():
    OUT.mkdir(exist_ok=True)
    for weight in ("normal", "bold"):
        font = font_manager.findfont(
            font_manager.FontProperties(family=FONT, weight=weight), fallback_to_default=False
        )
        assert font_manager.get_font(font).family_name == FONT
    mpl.rcParams.update(
        {
            "font.family": FONT,
            "font.size": 13,
            "text.color": INK,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 14,
            "axes.edgecolor": "#9AABB5",
            "axes.labelcolor": INK,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 12,
            "ytick.labelsize": 13,
            "legend.frameon": False,
            "legend.fontsize": 13,
            "savefig.dpi": 230,
            "savefig.pad_inches": 0.045,
            "savefig.bbox": "tight",
        }
    )


def changes():
    paired = pd.read_csv(TABLES / "paired_changes.csv")
    endpoints = [
        "Mean frequency",
        "AP RMS",
        "ML RMS",
        "Sway area",
        "Jerk cost",
        "Sway magnitude",
        "Sway frequency & shape",
        "Sway complexity",
    ]
    labels = endpoints[:5] + ["Magnitude (67)", "Frequency & shape (68)", "Complexity (52)"]
    y = np.r_[np.arange(3), np.arange(3, 8) + 0.45][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.9), sharey=True)
    fig.subplots_adjust(wspace=0.055, top=0.85, left=0.23, right=0.99, bottom=0.15)
    for ax, cond in zip(axes, ["eyes_open", "eyes_closed"]):
        ax.axvline(0, color="#50606A", lw=1, zorder=0)
        ax.axhline(2.72, color="#BECBD1", lw=0.85)
        ax.grid(axis="x", color="#E3E9EB", lw=0.65)
        ax.set_axisbelow(True)
        for method, label, color, marker, dy in (
            ("analytic_unit", "Physics with unit gains", BLUE, "o", 0.155),
            ("joint", "Physics with joint calibration", RED, "D", -0.155),
        ):
            data = (
                paired[
                    (paired.method == method)
                    & (paired.condition == cond)
                    & paired.metric.isin(["icc", "median_icc"])
                ]
                .set_index("endpoint")
                .loc[endpoints]
            )
            ax.hlines(y + dy, data.vs_legacy_low, data.vs_legacy_high, color=color, linewidth=1.75)
            ax.scatter(
                data.vs_legacy,
                y + dy,
                color=color,
                marker=marker,
                label=label,
                s=38,
                edgecolor="white",
                linewidth=0.65,
                zorder=3,
            )
        ax.set(
            yticks=y,
            yticklabels=labels,
            ylim=(-0.48, 7.93),
            xlim=(-0.68, 0.84),
            xticks=np.arange(-0.6, 0.81, 0.2),
        )
        ax.tick_params(axis="y", length=0, pad=6)
        ax.spines["left"].set_visible(False)
        ax.set_title(cond.replace("_", " ").capitalize(), pad=4)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.57, 1.02),
        handletextpad=0.15,
        columnspacing=1.3,
    )
    fig.supxlabel("Change in ICC(A,1) from original tilt", x=0.61, y=0.012, fontsize=14)
    fig.savefig(OUT / "changes.png")
    plt.close(fig)


def bands():
    data = pd.read_csv(TABLES / "band_agreement.csv")
    sub = data[(data.sensor == 6360) & (data.method == "joint") & (data.condition == "pooled")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharey=True)
    fig.subplots_adjust(wspace=0.055, top=0.78, left=0.09, right=0.99, bottom=0.2)
    for ax, signal in zip(axes, ("Accelerometer", "Gyroscope")):
        ax.grid(axis="y", color="#DFE6E9", lw=0.7)
        ax.axhline(0, color="#50606A", lw=0.9)
        for axis, label, color, marker, dx in (
            ("AP", "Forward–backward motion", BLUE, "o", -0.09),
            ("ML", "Side-to-side motion", RED, "D", 0.09),
        ):
            frame = sub[(sub.signal == signal) & (sub.motion_axis == axis)].sort_values("lo_hz")
            center = frame.mean_signed_r.to_numpy()
            ax.errorbar(
                np.arange(4) + dx,
                center,
                yerr=[center - frame.lower, frame.upper - center],
                marker=marker,
                markersize=6,
                color=color,
                capsize=3,
                lw=1.5,
                ls="none",
                label=label,
            )
        ax.set(
            xticks=range(4),
            xticklabels=["0.1–0.5", "0.5–1", "1–1.5", "1.5–2"],
            xlim=(-0.48, 3.48),
            ylim=(-0.115, 0.76),
            yticks=[0, 0.2, 0.4, 0.6],
        )
        ax.set_title(signal, pad=4)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.54, 1.02),
        handletextpad=0.15,
        columnspacing=1.3,
    )
    axes[0].set_ylabel("Signed agreement")
    fig.supxlabel("Frequency band (Hz)", x=0.54, y=0.007, fontsize=14)
    fig.savefig(OUT / "band_agreement.png")
    plt.close(fig)


if __name__ == "__main__":
    setup()
    changes()
    bands()
