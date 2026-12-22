"""Plot saved aggregate coverage and paired reductions in spatial errors."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font

LABELS = {
    "routed": "Current rule",
    "tuned": "Adjusted rule",
    "binary": "Foot signals, two states",
    "foot": "Foot signals, four phases",
    "foot_filtered": "Foot signals + phase filter",
    "pose": "Foot + pelvis + leg pose",
    "kinematics": "Full motion",
    "filtered": "Full motion + phase filter",
}


def main():
    folder = Path(__file__).resolve().parent / "results"
    counts = pd.read_csv(folder / "coverage.csv").query("metric == 'speed_m_s'")
    counts = counts.set_index("method").loc[list(LABELS)]
    errors = pd.read_csv(folder / "spatial.csv").query("comparator == 'routed'")
    family = "Times New Roman"
    for weight in ("normal", "bold"):
        spec = font_manager.FontProperties(family=family, weight=weight)
        font = font_manager.findfont(spec, fallback_to_default=False)
        if FT2Font(font).family_name != family:
            raise RuntimeError("Times New Roman is required")
    ink, blue, green = "#263746", "#3a6996", "#00786f"
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 13,
            "text.color": ink,
            "axes.titleweight": "bold",
            "axes.titlesize": 15,
            "xtick.color": ink,
            "ytick.color": ink,
        }
    )
    fig = Figure(figsize=(11.5, 4.1))
    ax = fig.subplots(1, 3, sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(LABELS))
    colors = [ink, green, blue, blue, blue, blue, blue, green]
    ax[0].set_yticks(y, LABELS.values())
    ax[0].set_ylim(len(y) - 0.5, -0.5)
    for a in ax:
        a.spines[:].set_visible(False)
        a.tick_params(length=0, pad=5)
        a.set_axisbelow(True)
        a.grid(axis="x", color="#d9dfe5", lw=0.7)
    ax[0].barh(y, counts.paired, color=colors, height=0.56)
    for i, n in enumerate(counts.paired):
        ax[0].text(n - 28, i, str(n), color="white", ha="right", va="center")
    ax[0].set_title("Usable foot recordings", pad=10)
    total = counts.worn.iloc[0]
    ax[0].set_xticks([0, 500, total])
    ax[0].set_xlim(0, total)
    for a, key, title in zip(
        ax[1:],
        ["speed_m_s", "length_m"],
        ["Speed error reduction", "Stride error reduction"],
        strict=True,
    ):
        rows = errors[errors.metric == key].set_index("method").loc[list(LABELS)[1:]]
        a.set_title(title, pad=10)
        a.axvline(0, color=ink, lw=1)
        a.text(
            0,
            0,
            "Reference",
            ha="center",
            va="center",
            size=12,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
        )
        for i, row in enumerate(rows.itertuples(), 1):
            a.plot([-100 * row.high, -100 * row.low], [i, i], color=colors[i], lw=1.9)
            a.plot(-100 * row.delta, i, "o", color=colors[i], markersize=7)
        a.set_xlim(-3.7, 4.5)
        a.set_xticks([-3, -1.5, 0, 1.5, 3])
        a.set_xlabel("cm/s" if key == "speed_m_s" else "cm", color=ink, fontsize=14)
    fig.savefig(folder / "walking.png", dpi=180, bbox_inches="tight", pad_inches=0.09)


if __name__ == "__main__":
    main()
