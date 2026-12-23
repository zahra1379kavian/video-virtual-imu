"""Compare method 4 with the archived report on matched lumbar features."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from study_paths import REPOSITORY


def draw(directory):
    keys = ["feature", "condition"]
    old, new = [
        pd.read_csv(root / "tables/lumbar_sway_agreement.csv").set_index(keys).sort_index()
        for root in (REPOSITORY / "results", directory)
    ]
    pd.testing.assert_frame_equal(old[["people", "body"]], new[["people", "body"]])
    features = {
        "sway_extended_lumbar_acceleration_spectral_30_planar": "Mean frequency",
        "sway_acceleration_rms_AP": "AP RMS",
        "sway_acceleration_rms_ML": "ML RMS",
        "sway_acceleration_ellipse_95_area": "Sway area",
        "sway_jerk_cost": "Jerk cost",
    }
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    ink, copper, teal = "#192d42", "#aa4c26", "#006b6d"
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13, "text.color": ink})
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), sharey=True)
    fig.subplots_adjust(left=0.157, right=0.988, bottom=0.26, top=0.84, wspace=0.11)
    rows = np.arange(len(features))[::-1]
    for ax, condition in zip(axes, ("eyes_open", "eyes_closed")):
        before, after = [
            df.xs(condition, level="condition").loc[list(features)].tilt.to_numpy()
            for df in (old, new)
        ]
        ax.set_title(condition.replace("_", " ").capitalize(), weight="bold", fontsize=16, pad=8)
        ax.hlines(rows, before, after, lw=2, color="#9daeb9")
        ax.scatter(before, rows, label="Original", marker="o", s=65, edgecolor=copper,
                   facecolor="white", linewidth=1.7, zorder=3)
        ax.scatter(after, rows, label="Corrected", marker="D", s=42, color=teal, zorder=4)
        for y, a, b in zip(rows, before, after):
            for v, color, left in [(a, copper, a < b), (b, teal, b <= a)]:
                ax.annotate(f"{v:.2f}", (v, y), xytext=(-9 if left else 9, 0),
                            textcoords="offset points", va="center",
                            ha="right" if left else "left", color=color)
        ax.set(xlim=(-0.06, 1.01), ylim=(-0.42, 4.42))
        ax.set_yticks(rows, list(features.values()))
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.grid(axis="x", color="#e1e7eb", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=ink, pad=5)
        ax.spines[:].set_visible(False)
    fig.supxlabel("Lumbar sway agreement with worn IMUs, ICC(A,1)", y=0.085, fontsize=15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, -0.035), handletextpad=0.2)
    fig.savefig(directory / "figures/sway_before_after.png", dpi=350,
                bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    draw(parser.parse_args().results)
