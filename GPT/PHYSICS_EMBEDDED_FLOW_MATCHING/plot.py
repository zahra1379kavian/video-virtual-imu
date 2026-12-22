"""Draw aggregate human results. No participant traces or model weights."""

from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
import numpy as np
import pandas as pd


def draw():
    dest = Path(__file__).resolve().parent / "results"
    data = pd.read_csv(dest / "evaluation.csv", index_col="method")
    font = "Times New Roman"
    if FT2Font(font_manager.findfont(font, fallback_to_default=False)).family_name != font:
        raise RuntimeError(f"Missing {font}")
    labels = {
        "Router": "Current router",
        "Reversed": "Reverse tilt",
        "Unit": "Unit tilt",
        "Formula": "Simple formula",
        "Formula+RMS": "Formula + router RMS",
        "Direct": "Direct",
        "Direct+physics": "Direct + physics",
        "FM": "Flow matching",
        "PEFM": "PEFM",
        "PEFM+RMS": "PEFM + router RMS",
    }
    columns = [
        ("signed_rmse", "Waveform RMSE (m/s²)", 0.15, [0, 0.04, 0.08, 0.12]),
        ("size_mae", "Magnitude MAE (m/s²)", 0.066, [0, 0.02, 0.04, 0.06]),
        ("frequency_mae", "Frequency MAE (Hz)", 0.25, [0, 0.05, 0.10, 0.15, 0.20]),
    ]
    colors = ["#566575"] * 3 + ["#007761"] * 2 + ["#566575"] * 3 + ["#2259a2"] * 2
    style = {"font.family": font, "font.size": 13, "axes.titlesize": 15,
             "axes.edgecolor": "#9ea3aa", "xtick.major.size": 0, "ytick.major.size": 0,
             "ytick.major.pad": 7, "xtick.major.pad": 5, "text.color": "#172538"}
    with mpl.rc_context(style):
        fig = Figure(figsize=(12.2, 4.8))
        axes = fig.subplots(1, 3, sharey=True)
        fig.subplots_adjust(wspace=0.09, left=0.21, right=0.995, top=0.91, bottom=0.08)
        pos = np.arange(len(labels))
        for ax, (key, title, xmax, ticks) in zip(axes, columns):
            values = data.loc[list(labels), key]
            ax.spines[["top", "right", "bottom"]].set_visible(False)
            ax.set_title(title, pad=10)
            ax.set(xlim=(0, xmax), xticks=ticks, ylim=(len(labels)-0.5, -0.5),
                   yticks=pos, yticklabels=list(labels.values()))
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e6e9ec")
            for y in [2.5, 4.5, 7.5]:
                ax.axhline(y, lw=0.7, color="#d2d8db")
            bars = ax.barh(pos, values, height=0.54, color=colors)
            ax.bar_label(bars, labels=[f"{x:.4f}" for x in values], padding=4, fontsize=12)
        fig.savefig(dest / "standing.png", dpi=185, bbox_inches="tight", pad_inches=0.06)


if __name__ == "__main__":
    draw()
