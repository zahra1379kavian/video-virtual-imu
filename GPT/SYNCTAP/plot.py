"""Plot the EpiInit comparison from the aggregate smoke results."""

from pathlib import Path

import matplotlib as mpl
import pandas as pd
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent


def result(file, scope, metric):
    frame = pd.read_csv(HERE / (file + ".csv"))
    rows = frame[(frame.metric == metric) & (frame.scope == scope)].set_index("method")
    base = rows.loc["recorder", "mean"]
    effect = rows.loc["epi_init", ["delta", "low", "high"]].astype(float) * 100 / base
    return effect, int(rows.loc["epi_init", "people"])


def main():
    family = "Times New Roman"
    for weight in ("normal", "bold"):
        font = font_manager.FontProperties(family=family, weight=weight)
        path = font_manager.findfont(font, fallback_to_default=False)
        if FT2Font(path).family_name != family:
            raise ValueError(f"Expected {family} at {path}")
    ink = "#183248"
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": 13,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.labelcolor": ink,
        }
    )
    fig = Figure(figsize=(10, 2.75))
    ax = fig.add_axes([0.39, 0.30, 0.36, 0.6])
    ax.spines[:].set_visible(False)
    ax.axvline(0, lw=1, color="#9caaaf", zorder=0)
    rows = [
        ("Foot landmark mismatch", result("walking", "second_half", "foot_px")),
        ("Walking acceleration RMSE", result("walking_imu", "walking", "rmse")),
        ("Standing lumbar RMSE", result("standing", "all", "rmse")),
    ]
    for i, (name, (r, n)) in enumerate(rows):
        y = 2 - i
        color = "#00796B" if i == 0 else "#335C85"
        ax.plot([r.low, r.high], [y, y], color=color, lw=2.5, solid_capstyle="round")
        ax.plot(r.delta, y, "o", markersize=8, color=color, mec="white", mew=0.7)
        ax.text(
            -0.04,
            y,
            f"{name}  (n = {n})",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=14,
        )
        label = f"{r.delta:+.2f}   [{r.low:+.2f}, {r.high:+.2f}]".replace("-", "−")
        ax.text(
            1.04,
            y,
            label,
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=14,
        )
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="x", color="#e4ebed", zorder=-1)
    ax.set_axisbelow(True)
    ax.set_xlabel("Change from recorder timing (%)", labelpad=5, fontsize=14)
    ax.text(
        -0.04,
        1.04,
        "EpiInit correction",
        transform=ax.transAxes,
        ha="right",
        fontsize=15,
        fontweight="bold",
    )
    ax.text(
        1.04,
        1.04,
        "% change [95% interval]",
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold",
    )
    fig.savefig(HERE / "comparison.png", dpi=200, bbox_inches="tight", pad_inches=0.09)


if __name__ == "__main__":
    main()
