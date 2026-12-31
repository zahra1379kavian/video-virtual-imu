"""Rebuild Supplementary Fig. S1 from the evaluation signals.

From the repository root:
    source Claude_try/new_pipline/env.sh
    "$py" 12_followup/paper_figures/supplementary_signals.py

The two movement examples retain the original median ranks. The sway example
is the highest MobiVIMU lumbar r across both eye conditions. The supplement
caption reports this selection explicitly.
"""
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import vimu
from example_signals import MODEL, ROOT, SECONDS, WORN, median_clip, signals
from layout import BLUE, DPI, GRID, INK, MUTED, SUPP, TEAL, canvas, save


def examples():
    data = pd.read_pickle(ROOT / "12_followup/private/all_waves.pkl")
    lumbar = data.loc[
        data.signal.eq("acc") & data.site.eq(0) & data.band.eq("full")
        & data.method.isin(["gv", MODEL])
    ]
    scores = lumbar.loc[lumbar.method.eq(MODEL)]
    stored = lumbar.pivot(index="clip_id", columns="method", values="r")
    catalog = vimu.catalog("evaluation").set_index("clip_id", verify_integrity=True)
    sway = scores.loc[scores.task.eq("sway")].set_index("clip_id").r.dropna()
    best = sway.idxmax()
    condition = catalog.loc[best, "condition"]
    # The caption describes the selection and the eye condition for this dataset.
    if len(sway) != 66 or condition != "eyes_closed":
        raise ValueError("Update the supplementary caption for the new sway sample.")
    print(f"Sway: {len(sway)} clips, median r = {sway.median():.4f}, max r = {sway.max():.4f}")
    for task, title in (("walk", "Walking"), ("sit_to_stand", "Sit-to-stand"),
                        ("sway", f"Sway ({condition.replace('_', ' ')})")):
        cid = best if task == "sway" else median_clip(scores, task)
        assert catalog.loc[cid, "task"] == task
        fs, traces, correlations = signals(cid)
        for method, value in correlations.items():
            np.testing.assert_allclose(value, stored.loc[cid, method], rtol=0, atol=1e-9)
        # Match the centre excerpts from the original figure. The scores above
        # use all three axes over the entire valid interval, before cropping.
        length = len(traces["worn"])
        count = min(length, int(SECONDS[task] * fs))
        start = (length - count) // 2
        segment = {k: x[start:start + count] for k, x in traces.items()}
        print(f"{title}: {length/fs:.2f} s, Baseline {correlations['gv']:.4f}, "
              f"MobiVIMU {correlations[MODEL]:.4f}")
        yield title, np.arange(count) / fs, segment, correlations


def main():
    fig = canvas(576, 271)
    axes = fig.subplots(2, 3, sharex="col", sharey="col",
                        gridspec_kw=dict(left=.08, right=.985, top=.90, bottom=.25,
                                         wspace=.28, hspace=.15))
    # Reserve more room for the longer decimal tick labels in the sway panels.
    for ax in axes[:, 1]:
        ax.set_position(ax.get_position().translated(-.014, 0))
    # Keep vertical scales identical within each task, with room for r above the data.
    limits = [(-8.4, 9.6), (-3.65, 8.25), (-.18, .26)]
    ticks = [[-5, 0, 5], [-3, 0, 3, 6], [-.15, 0, .15]]
    time_ticks = [[0, 1, 2, 3, 4, 5], [0, 5, 10], [0, 5, 10, 15, 20]]
    for col, (title, time, segment, correlations) in enumerate(examples()):
        low, high = limits[col]
        for row, (method, color) in enumerate((("gv", BLUE), (MODEL, TEAL))):
            ax = axes[row, col]
            for signal, line_color, width in (("worn", WORN, 1.5), (method, color, 1.15)):
                values = segment[signal]
                if not (low < values.min() and values.max() < high):
                    raise ValueError(f"Check {title} plot limits")
                ax.plot(time, values, color=line_color, lw=width)
            ax.set(ylim=(low, high), yticks=ticks[col], xticks=time_ticks[col],
                   xlim=(0, max(time[-1], time_ticks[col][-1])))
            ax.text(.985, .98, f"r = {correlations[method]:.2f}".replace("-", "−"),
                    color=color, fontsize=12.5, ha="right", va="top", transform=ax.transAxes)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, lw=.6)
            ax.tick_params(length=3, pad=3, color=MUTED)
            ax.spines[["left", "bottom"]].set_color(MUTED)
        axes[0, col].set_title(title, fontweight="bold", fontsize=15, color=INK, pad=5)
        axes[1, col].set_xlabel("Time (s)", labelpad=2)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left = min(label.get_window_extent(renderer).x0 for ax in axes[:, 0]
               for label in ax.get_yticklabels() if label.get_visible())
    fig.supylabel("Lumbar acceleration (m/s²)", x=(left - 2 * DPI / 72) / fig.bbox.width,
                  y=.575, ha="right", fontsize=15)
    keys = [Line2D([], [], color=color, lw=2) for color in (WORN, BLUE, TEAL)]
    fig.legend(keys, ["Worn IMU", "Baseline", "MobiVIMU"], ncol=3, loc="lower center",
               bbox_to_anchor=(.5, .049), columnspacing=2.7, handlelength=1.9,
               handletextpad=.65, borderaxespad=0, borderpad=0)
    save(fig, SUPP / "02_waveforms" / "figS1_lumbar_acceleration", tight=True)


if __name__ == "__main__":
    main()
