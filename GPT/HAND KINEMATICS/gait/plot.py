"""Render the paired comparisons from aggregate tables."""

from pathlib import Path

import matplotlib as mpl
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font

OUT = Path(__file__).resolve().parent / "results"
INK = "#243547"
TEAL = "#007466"
ORANGE = "#a4421e"


def forest(ax, frame, names, ticks, limits):
    ax.set_yticks(range(len(names)), names)
    ax.set_xticks(ticks)
    ax.set_xlim(*limits)
    ax.axvline(0, color=INK, lw=1)
    for i, row in enumerate(frame.itertuples()):
        color = TEAL if row.low > 0 else ORANGE if row.high < 0 else INK
        ax.plot([row.low, row.high], [i, i], lw=2, color=color)
        ax.plot(row.delta, i, "o", ms=7, color=color)


def main():
    font = "Times New Roman"
    for weight in ["bold", "normal"]:
        file = font_manager.findfont(
            font_manager.FontProperties(family=font, weight=weight),
            fallback_to_default=False,
        )
        if FT2Font(file).family_name != font:
            raise RuntimeError("Missing Times New Roman")
    mpl.rcParams.update(
        {
            "font.family": font,
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "axes.labelsize": 14,
        }
    )
    fig = Figure(figsize=(13.2, 3.65), layout="constrained")
    left, mid, right = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.2, 1, 1]})
    for a in (left, mid, right):
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=5)
        a.set_axisbelow(True)
        a.grid(axis="x", color="#e4e8ec", lw=0.8)
        a.set_ylim(3.5, -0.5)
    grid = pd.read_csv(OUT / "thresholds.csv").query("side=='both'").set_index("method")
    names = ["current", "acc_only", "gyro_only", "adjusted"]
    labels = ["20 / 1.5", "20 / 2.5", "60 / 1.5", "60 / 2.5"]
    left.set_title("Virtual strides", pad=12)
    left.set_yticks(range(4), labels)
    left.set_xticks([0, 500, 1000, 1500, 2000])
    left.set_xlim(0, 2150)
    for i, k in enumerate(names):
        row = grid.loc[k]
        for start, n, color in [
            (0, row.matched, TEAL),
            (row.matched, row.extra, "#657585"),
        ]:
            left.barh(i, n, left=start, color=color, height=0.56)
            left.text(
                start + n / 2,
                i,
                str(int(n)),
                ha="center",
                va="center",
                color="white",
                size=12,
            )
    left.set_xlabel("Matched (green) and unmatched (gray)", labelpad=7)
    icc = (
        pd.read_csv(OUT / "threshold_icc.csv")
        .query("method=='gyro_only'")
        .sort_values(["metric", "side"])
    )
    mid.set_title("60°/s vs 20°/s", pad=12)
    forest(
        mid,
        icc,
        ["Length, left", "Length, right", "Speed, left", "Speed, right"],
        [-0.4, -0.2, 0, 0.2],
        (-0.46, 0.22),
    )
    mid.set_xlabel("Change in participant ICC", labelpad=7)
    timing = (
        pd.read_csv(OUT / "timing_differences.csv")
        .query("method=='gru' and comparator=='current'")
        .set_index("metric")
    )
    timing = timing.loc[
        ["step_time", "step_time_sd", "swing_time", "double_support_time"]
    ]
    reduction = timing.assign(delta=-timing.delta, low=-timing.high, high=-timing.low)
    right.set_title("GRU vs current detector", pad=12)
    forest(
        right,
        reduction,
        ["Step time", "Step time SD", "Swing time", "Double support"],
        [-45, -30, -15, 0],
        (-51, 4),
    )
    right.set_xlabel("Reduction in timing error (ms)", labelpad=7)
    fig.savefig(OUT / "gait.png", dpi=165, bbox_inches="tight", pad_inches=0.08)


if __name__ == "__main__":
    main()
