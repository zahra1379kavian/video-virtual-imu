"""Plot the clock and placement results from the saved aggregate tables."""

import layout
import numpy as np
import pandas as pd
import vimu

from review_data import OUT, PLOTS

LABELS = [
    "Lumbar",
    "Sternum",
    "Forehead",
    "Left thigh",
    "Right thigh",
    "Left shank",
    "Right shank",
    "Left foot",
    "Right foot",
    "Left upper arm",
    "Right upper arm",
    "Left wrist",
    "Right wrist",
    "Left hand",
    "Right hand",
]


def main():
    fig = layout.canvas(858, 402)
    left, right = fig.subplots(
        1, 2, gridspec_kw={"left": 0.075, "right": 0.99, "bottom": 0.135, "top": 0.835, "wspace": 0.49}
    )
    data = pd.read_csv(OUT / "05_offset_waves.csv")
    data = data.query("signal == 'acc' and task == 'all' and location == 'trunk'")
    left.axvline(0, color=layout.RULE, lw=1)
    for band, color, marker in [
        ("slow", layout.BLUE, "s"),
        ("mid", layout.TEAL, "o"),
        ("high", layout.RUST, "^"),
    ]:
        g = data[data.band.eq(band)].sort_values("approx_ms")
        a, b = vimu.BANDS[band]
        left.plot(g.approx_ms, g.delta_r, color=color, lw=1.6, marker=marker, ms=5, label=f"{a:g}–{b:g} Hz")
        left.fill_between(g.approx_ms.to_numpy(), g.lo.to_numpy(), g.hi.to_numpy(), color=color, alpha=0.13)
    left.axhline(0, color=layout.RULE, lw=0.8, zorder=0)
    left.set(
        xticks=[-62.5, -31.25, 0, 31.25, 62.5],
        xticklabels=["−62.5", "−31.25", "0", "+31.25", "+62.5"],
        xlabel="Additional delay of virtual signal (ms)",
        ylabel="Change in acceleration r",
    )
    left.grid(axis="y", color=layout.GRID, lw=0.6)
    left.set_title("Timing at the trunk and head", pad=37, fontsize=16, weight="bold")
    left.legend(
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        columnspacing=0.95,
        handlelength=1.3,
        handletextpad=0.45,
        fontsize=13,
    )
    data = pd.read_csv(OUT / "05_mount_waves.csv")
    data = data.query("signal == 'acc' and task == 'all' and level == 'site' and band == 'mid'")
    right.axvline(0, color=layout.RULE, lw=1)
    for cm, color, symbol in [(-3, layout.BLUE, "o"), (3, layout.RUST, "s")]:
        g = data[data.cm.eq(cm)].set_index("location").loc[vimu.NAMES]
        loc = np.arange(len(g)) + np.sign(cm) * 0.17
        right.errorbar(
            g.delta_r,
            loc,
            xerr=[g.delta_r - g.lo, g.hi - g.delta_r],
            fmt=symbol,
            ms=4.8,
            lw=1.35,
            color=color,
            label="−3 cm" if cm < 0 else "+3 cm",
        )
    right.set(
        yticks=np.arange(15),
        yticklabels=LABELS,
        ylim=(14.6, -0.6),
        xlabel="Change in acceleration r",
        xlim=(-0.052, 0.052),
    )
    right.grid(axis="y", color=layout.GRID, lw=0.5)
    right.set_title("Sensor placement at 1–3 Hz", pad=37, fontsize=16, weight="bold")
    right.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.99), fontsize=13)
    for ax in [left, right]:
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    fig.savefig(PLOTS / "05_sensitivity.png", dpi=220, bbox_inches="tight", pad_inches=0.06)


if __name__ == "__main__":
    main()
