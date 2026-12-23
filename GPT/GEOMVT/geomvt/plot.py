"""Draw the paired contrasts from the local review. No study data required."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font

HERE = Path(__file__).resolve().parent
INK = "#192f45"
TEAL = "#007569"
ORANGE = "#b34a1d"
BANDS = ["0.1-0.5", "0.5-1", "1-1.5", "1.5-2", "2-3.5"]


def panel(ax, title, xlabel, bands, limits, ticks, lines):
    y = np.arange(len(bands))
    for i in y[::2]:
        ax.axhspan(i - 0.49, i + 0.49, color="#f3f6f8", zorder=0)
    ax.axvline(0, color="#718091", lw=1, ls="--", zorder=1)
    for j, (label, data) in enumerate(lines):
        mean = data["mean"].to_numpy()
        dx = np.stack([mean - data.lower, data.upper - mean])
        ax.errorbar(
            mean,
            y + (j - 0.5) * 0.32,
            xerr=dx,
            capsize=3,
            lw=1.6,
            label=label,
            fmt=["o", "s"][j],
            ms=6,
            color=[TEAL, ORANGE][j],
        )
    ax.set_xlim(*limits)
    ax.set_ylim(len(y) - 0.5, -0.5)
    ax.set_xticks(ticks)
    ax.set_yticks(y, [k.replace("-", "–") + " Hz" for k in bands])
    ax.set_xlabel(xlabel, labelpad=5, fontsize=14)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        borderaxespad=0.15,
        handlelength=1.2,
        columnspacing=1,
        ncol=2,
    )
    ax.set_title(title, fontsize=16, pad=33, weight="bold", loc="left")
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=3, pad=4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b9c4ce")


def main():
    family = "Times New Roman"
    for weight in ("normal", "bold"):
        fp = font_manager.FontProperties(family=family, weight=weight)
        path = font_manager.findfont(fp, fallback_to_default=False)
        if FT2Font(path).family_name != family:
            raise ValueError(f"Expected {family} at {path}")
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 13,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    df = pd.read_csv(HERE / "view_check.csv").query("subtract=='current'")
    wave = df.query("scope=='all' and method=='joint'").set_index("metric")
    freq = df.query("scope=='spectra' and metric=='freq_mae_hz'").set_index("method")
    fig = Figure(figsize=(11.4, 3.95))
    a, b = fig.subplots(1, 2, gridspec_kw={"wspace": 0.36})
    panel(
        a,
        "A   Joint fit across cameras",
        "Change in signed agreement",
        BANDS[:4],
        (-0.035, 0.075),
        [-0.02, 0, 0.02, 0.04, 0.06],
        [
            (label, wave.loc[[f"{axis}_{k}_r" for k in BANDS[:4]]])
            for label, axis in [("Forward–backward", "AP"), ("Side-to-side", "ML")]
        ],
    )
    panel(
        b,
        "B   Replace one band with worn data",
        "Change in mean-frequency MAE (Hz)",
        BANDS,
        (-0.094, 0.115),
        [-0.08, -0.04, 0, 0.04, 0.08],
        [
            (label, freq.loc[[f"{mode}_{k}" for k in BANDS]])
            for label, mode in [("Power fraction", "oracle"), ("Absolute power", "raw")]
        ],
    )
    fig.savefig(HERE / "sway.png", dpi=180, bbox_inches="tight", pad_inches=0.1)


if __name__ == "__main__":
    main()
