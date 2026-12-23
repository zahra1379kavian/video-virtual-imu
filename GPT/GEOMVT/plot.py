"""Paired differences vs. the current pipeline, from aggregate results only."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font

LABELS = {
    "epi_full": "Epipolar correction",
    "epi_soft": "Soft epipolar correction",
    "simple_mean": "Mean + simple weights",
    "peer_mean": "Mean + planar weights",
    "joint": "Joint fit",
    "joint_simple": "Joint fit + simple weights",
    "joint_peer": "Joint fit + planar weights",
}


def main():
    out = Path(__file__).resolve().parent / "results"
    frame = pd.read_csv(out / "paired.csv").query(
        "scope=='all' & setting=='fixed' & baseline=='current'"
    )
    family = "Times New Roman"
    for weight in ("normal", "bold"):
        font = font_manager.FontProperties(family=family, weight=weight)
        path = font_manager.findfont(font, fallback_to_default=False)
        if FT2Font(path).family_name != family:
            raise ValueError(f"Expected {family} at {path}")
    ink = "#24394b"
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 13,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.titleweight": "bold",
            "axes.titlesize": 15,
        }
    )
    fig = Figure(figsize=(11.3, 3.95))
    axes = fig.subplots(1, 3, sharey=True, gridspec_kw={"wspace": 0.12})
    fig.text(
        0.43,
        1.04,
        "Change from the current pipeline  ·  95% intervals  ·  Lower is better",
        ha="center",
        fontsize=15,
        color=ink,
    )
    y = np.arange(len(LABELS))
    axes[0].set_yticks(y, list(LABELS.values()))
    axes[0].set_ylim(len(y) - 0.5, -0.5)
    panels = [
        ("aligned_rmse", "Waveform RMSE", "mm/s²", [-4, -2, 0], (-5.2, 1.1)),
        (
            "horizontal_error",
            "Sway magnitude error",
            "mm/s²",
            [-4, -2, 0, 2],
            (-5.2, 3.2),
        ),
        ("frequency_error", "Mean frequency error", "mHz", [0, 3, 6, 9], (-1.4, 10.0)),
    ]
    for ax, (metric, title, unit, ticks, limits) in zip(axes, panels):
        rows = frame[frame.metric == metric].set_index("method").loc[list(LABELS)]
        values = rows[["difference", "low", "high"]].to_numpy() * 1000
        assert values.min() >= limits[0] and values.max() <= limits[1]
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dbe1e6", linewidth=0.7)
        ax.axvline(0, color="#647280", lw=1.1)
        for gap in (1.5, 3.5):
            ax.axhline(gap, color="#dbe1e6", lw=0.8)
        for i, (point, low, high) in enumerate(values):
            color = "#08685d" if point < 0 else "#ae4929"
            ax.plot([low, high], [i, i], color=color, lw=1.8)
            ax.plot(point, i, "o", color=color, ms=6)
        ax.set_title(title, pad=9)
        ax.tick_params(length=0, pad=5)
        ax.set_xlabel(unit, color=ink, fontsize=14)
    fig.savefig(out / "comparison.png", dpi=190, bbox_inches="tight", pad_inches=0.07)


if __name__ == "__main__":
    main()
