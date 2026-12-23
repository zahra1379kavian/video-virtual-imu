"""Plot paired participant differences from the walking replay."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
SITES = ["all", "forehead", "sternum", "lumbar", "upper_arm", "forearm",
         "hand", "thigh", "shank", "foot"]
METHODS = [
    ("ray", "Each sensor along its ray", "#006C68", "o"),
    ("xyz", "Each sensor in 3D", "#AB4824", "D"),
    ("root_xyz", "Pelvis only in 3D", "#504487", "s"),
]


def main():
    font = "Times New Roman"
    for weight in ("normal", "bold"):
        prop = font_manager.FontProperties(family=font, weight=weight)
        path = font_manager.findfont(prop, fallback_to_default=False)
        if FT2Font(path).family_name != font:
            raise RuntimeError("Times New Roman is required")
    mpl.rcParams.update({"font.family": font, "font.size": 13, "text.color": "#172F42"})
    df = pd.read_csv(HERE / "paired.csv").query("task == 'walk' and control == 'current'")
    fig = Figure(figsize=(11.6, 6.25))
    axes = fig.subplots(1, 3, sharey=True)
    panels = [
        ("rmse", "Waveform RMSE"),
        ("amplitude_mae", "Amplitude error"),
        ("matched_rmse", "RMSE at fixed amplitude"),
    ]
    y = np.arange(len(SITES))
    for ax, (metric, title) in zip(axes, panels):
        ax.axvspan(-100, 0, color="#F1F7F6", zorder=-2)
        ax.axvline(0, lw=1.1, color="#52616B")
        ax.axhline(0.5, lw=0.85, color="#BAC9CD")
        limits = [0.0]
        for offset, (name, _, color, marker) in zip((-0.24, 0, 0.24), METHODS):
            part = df[(df.metric == metric) & (df.method == name)].set_index("site").loc[SITES]
            limits.extend([part.low.min(), part.high.max()])
            ax.hlines(y + offset, part.low, part.high, color=color, lw=1.7)
            ax.plot(part.delta, y + offset, marker, ms=5.6, color=color)
        pad = 0.08 * np.ptp(limits)
        ax.set_xlim(min(limits) - pad, max(limits) + pad)
        ax.set_ylim(len(y) - 0.45, -0.55)
        ax.set_yticks(y, ["All sites"] + [s.replace("_", " ").capitalize() for s in SITES[1:]])
        ax.set_title(title, weight="bold", fontsize=15, pad=7)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#BAC9CD")
        ax.tick_params(length=0, pad=5, colors="#172F42")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].get_yticklabels()[0].set_weight("bold")
    handles = [
        Line2D([], [], label=label, color=color, marker=marker, lw=1.7)
        for _, label, color, marker in METHODS
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=14)
    fig.supxlabel("Change from current walking estimate (m/s²)     •     Negative values indicate lower error",
                  fontsize=14, y=0.012)
    fig.subplots_adjust(left=0.104, right=0.99, wspace=0.12, bottom=0.11, top=0.87)
    fig.savefig(HERE / "walking.png", dpi=170, bbox_inches="tight", pad_inches=0.06)


if __name__ == "__main__":
    main()
