"""Rebuild Supplementary Fig. S2 from the regional signal comparisons.

From the repository root:
    source Claude_try/new_pipline/env.sh
    "$py" 12_followup/paper_figures/supplementary_regions.py
"""
import pandas as pd

from labels import MODEL
from layout import BLUE, GRID, HERE, INK, MUTED, RULE, SUPP, TEAL, canvas, length, save

REGIONS = {"trunk": "Trunk and head", "arm": "Arms and hands",
           "leg": "Thighs and shanks", "foot": "Feet"}
BANDS = {"slow": "0.1–1 Hz", "mid": "1–3 Hz", "high": "3–6 Hz"}
METHODS = {"gv": ("Baseline", BLUE, "s"), MODEL: ("MobiVIMU", TEAL, "o")}


def read_scores(path):
    data = pd.read_csv(path)
    keys = ["signal", "region", "band", "method"]
    return data[data.method.isin(METHODS)].set_index(keys, verify_integrity=True).sort_index()


def main():
    data = read_scores(HERE.parent / "13_comparisons/tables/external/waves.csv")
    pd.testing.assert_frame_equal(data, read_scores(HERE / "all_waves.csv"), rtol=0, atol=1e-12)
    assert len(data) == 64 and (data.people == 35).all()

    width, height = 712, 350
    fig = canvas(width, height)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()

    def text(x, y, label, size=14, color=INK, bold=False, align="center", style="normal"):
        ax.text(x, y, label, fontsize=size, color=color, va="center", ha=align,
                fontweight="bold" if bold else "normal", fontstyle=style, zorder=3)

    def rule(x1, x2, y, color=GRID, lw=.6):
        ax.plot([x1, x2], [y, y], color=color, lw=lw, zorder=0)

    def marker(x, y, method, size=6.1):
        _, color, shape = METHODS[method]
        ax.plot(x, y, marker=shape, ls="none", ms=size, markeredgecolor=color, zorder=4,
                markerfacecolor="white" if method == "gv" else color,
                markeredgewidth=1.45 if method == "gv" else .65)

    starts = (340, 466, 592)
    scale = 111
    text(223, 13, "0.1–6 Hz", 15, bold=True)
    text(521.5, 13, "Waveform correlation (r) by frequency band", 15, bold=True)
    rule(126, 318, 26, RULE, .8)
    rule(330, 706, 26, RULE, .8)
    for signal, top, title, units in [("acc", 44, "Acceleration", "m/s²"),
                                      ("gyr", 183, "Angular velocity", "rad/s")]:
        text(7, top, title, 15, bold=True, align="left")
        text(171, top, "r", 15, bold=True, style="italic")
        text(271, top, f"RMSE ({units})", 13.5, bold=True)
        for start, label in zip(starts, BANDS.values()):
            text(start + scale / 2, top, label, bold=True)
            for tick in (0, .25, .5, .75, 1):
                x = start + scale * tick
                ax.plot([x, x], [top + 12, top + 116], color=GRID, lw=.65, zorder=0)
                if signal == "gyr":
                    text(x, top + 127, f"{tick:g}", 12, MUTED)
        rule(6, 706, top + 12, RULE, .65)
        ax.plot([221, 221], [top - 9, top + 116], color=GRID, lw=.65)
        for row, (region, label) in enumerate(REGIONS.items()):
            y = top + 25 + 26 * row
            if row:
                rule(6, 318, y - 13)
            text(7, y, label, 13.5, align="left")
            for i, (method, (_, color, _)) in enumerate(METHODS.items()):
                scores = data.loc[signal, region, "full", method]
                for x, value in [(135 + 45 * i, scores.r), (235 + 45 * i, scores.rmse)]:
                    marker(x, y, method, 4.7)
                    text(x + 21, y, f"{value:.3f}", 13, color)
            for start, band in zip(starts, BANDS):
                x1, x2 = (start + scale * data.loc[signal, region, band, m].r for m in METHODS)
                # Separate overlapping symbols vertically to preserve both correlation values.
                offset = 4.15 if abs(x1 - x2) < 10 else 0
                if not offset:
                    rule(x1, x2, y, "#90A6B3", 2)
                marker(x1, y - offset, "gv")
                marker(x2, y + offset, MODEL, 7.6)
        rule(6, 706, top + 116, RULE, .7)

    gap = 42
    widths = [13 + length(label, 15, False) for label, _, _ in METHODS.values()]
    x = (width - sum(widths) - gap + 4) / 2
    for method, item_width in zip(METHODS, widths):
        marker(x, 333, method, 7.6)
        text(x + 13, 333, METHODS[method][0], 15, align="left")
        x += item_width + gap
    save(fig, SUPP / "02_waveforms" / "figS2_region_comparison")


if __name__ == "__main__":
    main()
