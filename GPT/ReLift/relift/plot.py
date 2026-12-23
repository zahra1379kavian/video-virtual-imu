"""Draw the standing results from aggregate analyses."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font

HERE = Path(__file__).resolve().parent
NAVY, TEAL, RED = "#193653", "#007568", "#b74b14"
KEYS = ["slow", "middle", "fast", "upper"]
BANDS = ["0.15–0.5", "0.5–1", "1–1.5", "1.5–2"]


def draw(ax, data, title, xlabel, series, ticks, scale):
    y = np.arange(4)
    for i in [0, 2]:
        ax.axhspan(i - 0.5, i + 0.5, color="#eff4f7")
    ax.axvline(0, color="#8698a2", lw=0.8, ls="--")
    for n, (label, key) in enumerate(series):
        frame = data[data.metric == key].set_index("band").loc[KEYS]
        mean = frame["mean"]
        err = np.array([mean - frame.low, frame.high - mean])
        ax.errorbar(
            scale * mean,
            y + (0.3 * n - 0.15),
            xerr=scale * err,
            fmt=["o", "s"][n],
            color=[TEAL, RED][n],
            ms=6,
            lw=1.65,
            capsize=3,
            label=label,
        )
    ax.set_ylim(3.5, -0.5)
    ax.set_xticks(ticks)
    ax.set_xlim(ticks[0] - 0.05 * np.ptp(ticks), ticks[-1] + 0.05 * np.ptp(ticks))
    ax.set_yticks(y, [s + " Hz" for s in BANDS])
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=3, pad=4)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#aabbc2")
    ax.set_title(title, loc="left", pad=35, fontsize=16, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=14)
    ax.legend(
        ncol=2,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        columnspacing=1.1,
        handlelength=1.2,
        borderaxespad=0.1,
        handletextpad=0.5,
    )


def main():
    family = "Times New Roman"
    for weight in ("normal", "bold"):
        path = font_manager.findfont(
            font_manager.FontProperties(family=family, weight=weight),
            fallback_to_default=False,
        )
        if FT2Font(path).family_name != family:
            raise ValueError(path)
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 13,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "xtick.color": NAVY,
            "ytick.color": NAVY,
        }
    )
    data = pd.read_csv(HERE / "pivot_results.csv").query("scope=='all'")
    fig = Figure(figsize=(11.6, 3.9))
    a, b = fig.subplots(1, 2, gridspec_kw={"wspace": 0.40})
    draw(
        a,
        data,
        "A   Can one pivot fit both IMU signals?",
        "Minimum joint error in coefficient space (%)",
        [("Model height", "worn_floor"), ("Best height ±20%", "height_oracle")],
        [0, 10, 20, 30, 40, 50],
        100,
    )
    draw(
        b,
        data,
        "B   What tracks the lumbar residual?",
        "Signed agreement with the worn lumbar IMU",
        [("Worn sternum IMU", "sternum_cos"), ("Two video patches", "video_cos")],
        [-0.2, 0, 0.2, 0.4, 0.6],
        1,
    )
    fig.savefig(HERE / "pivot.png", dpi=175, bbox_inches="tight", pad_inches=0.1)


if __name__ == "__main__":
    main()
