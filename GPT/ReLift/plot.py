"""Draw the two movement controls and the effects on lumbar standing error."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
INK = "#18304a"
BLUE = "#1c6696"
TEAL = "#087864"
GRAY = "#778390"


def style(ax, title, labels, unit):
    ax.set_title(title, fontsize=16, loc="left", pad=8)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.55, -0.45)
    ax.grid(axis="x", color="#e4e8ec", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel(unit, labelpad=6)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    for spine in ax.spines.values():
        spine.set_visible(False)


def movement(ax, data, key, title):
    rows = data.query(
        "task == @key and scope == 'all' and signal == 'Accelerometer' and control == 'routed'"
    )
    values = rows.set_index("method").estimate
    style(
        ax,
        title,
        ["Current body", "Track candidate", "Fill gaps", "Mask edges + fill", "Low-pass filter"],
        "Acceleration RMSE (m/s²)",
    )
    scores = [rows.baseline.iloc[0], *values[["tracks", "linear", "margin", "lowpass"]]]
    ax.set_xlim(0, 5.35)
    for y, (val, color) in enumerate(zip(scores, [INK, GRAY, BLUE, TEAL, GRAY])):
        ax.barh(y, val, height=0.55, color=color)
        ax.text(val + 0.06, y, f"{val:.2f}", va="center", fontsize=13)


def standing(ax, data, key, title, unit):
    table = data.query("metric == @key and control == 'current' and scope == 'lumbar'")
    rows = table.set_index("method").loc[["visibility", "linear", "repair", "smooth"]]
    style(ax, title, ["Visibility", "Fill gaps", "Learned repair", "Gaussian filter"], unit)
    ax.axvline(0, color=INK, lw=1)
    for y, (row, color) in enumerate(zip(rows.itertuples(), [BLUE, BLUE, TEAL, GRAY])):
        ax.plot(1000 * np.array([row.ci_low, row.ci_high]), [y, y], lw=2, color=color)
        ax.scatter(
            1000 * row.delta, y, s=64, color=color, edgecolor="white", linewidth=0.7, zorder=3
        )
    ax.margins(x=0.09)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE)
    args = parser.parse_args()
    font = "Times New Roman"
    path = font_manager.findfont(font, fallback_to_default=False)
    assert font_manager.FontProperties(fname=path).get_name() == font
    mpl.rcParams.update(
        {
            "font.family": font,
            "font.size": 13,
            "axes.labelsize": 14,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    motion = pd.read_csv(args.folder / "moving.csv")
    sway = pd.read_csv(args.folder / "paired.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.3), layout="constrained")
    fig.get_layout_engine().set(wspace=0.05, hspace=0.06)
    movement(axes[0, 0], motion, "tug", "A   Timed Up and Go")
    movement(axes[0, 1], motion, "turn_360", "B   360° turn")
    standing(
        axes[1, 0],
        sway,
        "acc_rmse_m_s2",
        "C   Standing lumbar acceleration",
        "Change in RMSE (mm/s²)",
    )
    standing(
        axes[1, 1],
        sway,
        "frequency_mae_hz",
        "D   Standing sway frequency",
        "Change in mean absolute error (mHz)",
    )
    fig.savefig(args.folder / "comparison.png", dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    main()
