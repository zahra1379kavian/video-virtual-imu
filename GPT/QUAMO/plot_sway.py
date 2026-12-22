"""Show measured drive amplitudes and one synthetic waveform. No human traces."""

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.ft2font import FT2Font
from matplotlib.ticker import PercentFormatter


def draw(results, example, dest):
    font = "Times New Roman"
    file = font_manager.findfont(font, fallback_to_default=False)
    if FT2Font(file).family_name != font:
        raise RuntimeError(f"Missing {font}")
    style = {
        "font.family": font,
        "font.size": 13,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#777777",
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
    }
    colors = ("#252B35", "#176991", "#BD481A")
    names = ("True motion", "Unit tilt", "Unit tilt + offline controller")
    with mpl.rc_context(style):
        fig = Figure(figsize=(10.4, 3.9))
        left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.14, 1]})
        fig.subplots_adjust(
            left=0.075, right=0.987, bottom=0.17, top=0.765, wspace=0.27
        )
        time, *rates = example
        for i, rate in enumerate(rates):
            left.plot(
                time,
                np.degrees(rate),
                c=colors[i],
                label=names[i],
                lw=2.2,
                ls="--" if i == 0 else "-",
            )
        left.set(
            xlim=(5, 7),
            ylim=(-2, 2),
            xticks=np.arange(5, 7.1, 0.5),
            yticks=range(-2, 3),
            xlabel="Time (s)",
            ylabel="Angular velocity (°/s)",
        )
        left.set_title("5 mm sway at 1 Hz", pad=8)
        left.grid(axis="y", color="#e7e7e7")
        left.set_axisbelow(True)
        fig.legend(
            *left.get_legend_handles_labels(),
            loc="upper center",
            ncol=3,
            frameon=False,
            bbox_to_anchor=(0.5, 1.03),
            fontsize=14,
        )
        table = results[results.mm > 0].pivot_table(
            index="hz", columns="method", values="drive_ratio", aggfunc="median"
        )
        pos = np.arange(len(table))
        for index, key in enumerate(("Unit", "Offline+A")):
            values = 100 * table[key].to_numpy()
            bars = right.barh(
                pos + (index - 0.5) * 0.37, values, 0.32, color=colors[index + 1]
            )
            right.bar_label(
                bars, labels=[f"{x:.1f}%" for x in values], padding=4, fontsize=12
            )
        right.set(
            yticks=pos,
            yticklabels=[f"{x:g} Hz" for x in table.index],
            xlim=(0, 103),
            ylim=(3.55, -0.55),
            xticks=[0, 25, 50, 75, 100],
            xlabel="Share of true angular velocity amplitude",
        )
        right.xaxis.set_major_formatter(PercentFormatter(100))
        right.set_axisbelow(True)
        right.grid(axis="x", color="#e7e7e7")
        right.set_title("Median across 1, 5 and 20 mm sway", pad=8)
        fig.savefig(dest / "sway.png", dpi=180, bbox_inches="tight", pad_inches=0.07)
