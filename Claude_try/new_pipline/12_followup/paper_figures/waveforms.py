"""Waveform comparisons. Match methods, sensor windows and bands within panel."""
import numpy as np
from matplotlib.lines import Line2D

from labels import (BAND, METHOD, MODEL, REGION, SIGNAL, TASK, method_headers,
                    ordered_methods)
from layout import (BLUE, GRID, INK, MUTED, RUST, PAPER, SUPP, TEAL, Scale, canvas,
                    ci, fmt, indexed, interval, read, save, shade, table)

WAVES = SUPP / "02_waveforms"
COHORT = {"all": "969_clips", "htd": "222_clips", "final": "1000_clips"}
COMPARISONS = [
    ("htdref", "gv"), ("htd_uniform", "htdref"), (MODEL, "htdref"),
    ("htdref", "round2"), (MODEL, "round2"), (MODEL, "gv"),
]


def dumbbells(path, labels, pairs, panels, xlabel, names, ticks, *, log=False, width=175):
    """Faceted comparisons with consistent, redundant shape and colour keys."""
    stub = 205 if len(panels) == 2 else 139
    total = len(panels) * width + stub
    height = 32 * len(labels) + 90
    fig = canvas(total, height)
    axes = fig.subplots(1, len(panels), sharey=True, gridspec_kw={"wspace": .17})
    fig.subplots_adjust(left=stub/total, right=.982, bottom=50/height, top=1-56/height)
    y = np.arange(len(labels))
    for ax, key in zip(axes, panels):
        a, b = pairs[key]
        if log:
            ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{tick:g}".replace("-", "−") for tick in ticks])
        ax.set_xlim((.65, 2000) if log else (ticks[0] - .055, 1.025))
        assert min(*a, *b) >= ax.get_xlim()[0] and max(*a, *b) <= ax.get_xlim()[1]
        ax.set_ylim(len(y) - .5, -.5)
        ax.set_yticks(y, labels, fontsize=14, color=INK)
        ax.tick_params(length=0, pad=5)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.7)
        if ticks[0] < 0:
            ax.axvline(0, c="#8ba1aa", lw=1, zorder=0)
        ax.set_xlabel(panels[key], fontweight="bold", labelpad=5)
        ax.xaxis.set_label_position("top")
        # Keep the axis coordinates exact even for coincident estimates.
        distance = abs(np.log10(np.divide(a, b))) / 3.5 if log else abs(np.subtract(a, b))
        offset = np.where(distance < .07, .185, 0)
        for yi, left, right, shift in zip(y, a, b, offset):
            if not shift:
                ax.hlines(yi, left, right, color="#a0b3be", lw=2, zorder=1)
        ax.scatter(a, y - offset, marker="s", c="white", edgecolor=BLUE, lw=1.6, s=46, zorder=2)
        ax.scatter(b, y + offset, marker="o", c=TEAL, edgecolor="white", lw=.75, s=75, zorder=3)
    handles = [Line2D([], [], ls="", marker="s", mec=BLUE, mew=1.6, mfc="white", ms=7),
               Line2D([], [], ls="", marker="o", mec=TEAL, mfc=TEAL, ms=8)]
    fig.legend(handles, names, ncol=2, loc="upper center", bbox_to_anchor=(.57, .988),
               columnspacing=2, handletextpad=.35, borderaxespad=0)
    fig.supxlabel(xlabel, x=.49 + .5 * stub / total, y=.012, fontsize=15)
    save(fig, path, tight=True)


def main_plots():
    tasks = indexed("all_waves_task", "signal", "task", "region", "band", "method")
    summary = indexed("all_waves", "signal", "region", "band", "method")
    bands = {k: f"{v} Hz" for k, v in BAND.items() if k != "full"}
    for sig, signal in SIGNAL.items():
        for by_task in (True, False):
            if by_task:
                data = tasks.xs((sig, "trunk"), level=("signal", "region"))
                names, xlabel = TASK, f"{signal} correlation with worn IMUs, trunk and head (r)"
                path = (PAPER / "02_trunk_acceleration_by_task" if sig == "acc"
                        else WAVES / "trunk_angular_velocity_by_task")
            else:
                data = summary.xs(sig)
                names, xlabel = REGION, f"{signal} correlation with worn IMUs (r)"
                path = WAVES / f"{signal.lower().replace(' ', '_')}_by_region"
            pairs = {band: [[data.loc[key, band, m].r for key in names] for m in ("gv", MODEL)]
                     for band in bands}
            dumbbells(path, list(names.values()), pairs, bands, xlabel, [METHOD["gv"], METHOD[MODEL]],
                      [0, .25, .5, .75, 1])


def slug(m):
    return METHOD[m].lower().replace(" + ", "_").replace(" ", "_").replace("–", "_")


def contrasts():
    data = indexed("all_waves", "signal", "region", "band", "method")
    paired = indexed("all_waves_contrasts", "signal", "region", "band", "candidate", "comparator")
    for sig, signal in SIGNAL.items():
        # Optical flow and sway correction update acceleration only. Report the
        # distinct gyro contrasts once, keeping every variant in the raw tables.
        if sig == "gyr":
            for variant in ("htdref", "htd_uniform"):
                for region in REGION:
                    for band in BAND:
                        np.testing.assert_allclose(data.loc[sig, region, band, MODEL].r,
                                                   data.loc[sig, region, band, variant].r, atol=1e-7)
        for cand, comp in COMPARISONS:
            if sig == "gyr" and (cand != MODEL or comp == "htdref"):
                continue
            rows = []
            for region, name in REGION.items():
                for band, hz in BAND.items():
                    x, y = [data.loc[sig, region, band, m].r for m in (comp, cand)]
                    diff = ci(paired.loc[sig, region, band, cand, comp])
                    np.testing.assert_allclose(diff[0], y - x, atol=1e-12)
                    rows.append([name if band == "slow" else "", hz, fmt(x), fmt(y),
                                 diff, interval(diff, signed=True)])
            ticks = ((-.2, -.1, 0, .1, .2, .3, .4) if sig == "acc" else
                     (-.05, -.025, 0, .025, .05, .075, .1))
            stem = signal.lower().replace(" ", "_")

            if (cand, comp) == (MODEL, "gv"):
                region_plot(sig, signal, paired, PAPER / (("03_" if sig == "acc" else "04_") + stem + "_by_region"))
            path = WAVES / "paired_changes" / stem / f"{slug(cand)}_vs_{slug(comp)}"
            table(path, ["Region", "Hz", METHOD[comp].replace(" + ", " +\n"),
                         METHOD[cand].replace(" + ", " +\n"), "", ""], rows,
                  spans=[(2, 4, f"{signal} correlation (r)"), (4, 6, f"Change from {METHOD[comp]} [95% CI]")],
                  breaks=[4, 8, 12], group_col=0, plots={4: Scale(ticks, 232)}, pad=6)


def matrices(panel, sig):
    name = SIGNAL[sig]
    base = WAVES / COHORT[panel] / name.lower().replace(" ", "_")
    data = read(panel + "_waves").query("signal == @sig")
    methods = ordered_methods(data.method)
    data = data.set_index(["region", "band", "method"], verify_integrity=True)
    headers, spans = method_headers(methods, 2)
    unit = "m/s²" if sig == "acc" else "rad/s"
    for col, title in (("r", f"{name} r"), ("fixed", f"{name} r\nFixed axes"),
                       ("ratio", f"{name} RMS\nVirtual / worn"), ("rmse", f"{name} RMSE\n({unit})")):
        rows = []
        for region, region_name in REGION.items():
            for band, hz in BAND.items():
                values = [data.loc[region, band, m][col] for m in methods]
                if col in ("r", "fixed"):
                    cells = [shade(x) for x in values]
                else:
                    cells = [fmt(x) for x in values]
                rows.append([region_name if band == "slow" else "", hz, *cells])
        table(base / f"table_{col}", ["Region", "Hz", *headers], rows, group_col=0,
              spans=[(0, 2, title), *spans], breaks=[4, 8, 12], pad=6)

    # The four methods from the original task analysis. No foot windows in standing.
    by_task = read(panel + "_waves_task").query("signal == @sig")
    methods = (["body", "recorder_stage", "uniform_quiet_dn", "round2"] if panel == "final"
               else ["gv", "htdref", MODEL, "round2"])
    task_data = by_task.set_index(["task", "region", "band", "method"], verify_integrity=True)
    if sig == "gyr":
        # Keep task figures readable by displaying identical correlations once.
        same_as = ({"recorder_stage": "body", "uniform_quiet_dn": "body"} if panel == "final"
                   else {MODEL: "htdref"})
        for variant, base_method in same_as.items():
            np.testing.assert_allclose(task_data.xs(variant, level="method").r,
                                       task_data.xs(base_method, level="method").r, atol=1e-7)
            methods.remove(variant)
    n = len(methods)
    for bands, suffix in [(("slow", "mid"), "slow_mid"), (("high", "full"), "high_full")]:
        rows, breaks = [], []
        for task, task_name in TASK.items():
            breaks.append(len(rows))
            for region, region_name in REGION.items():
                if (task, region) not in task_data.index.droplevel(["band", "method"]):
                    assert (task, region) == ("sway", "foot")
                    continue
                entries = [task_data.loc[task, region, band, m] for band in bands for m in methods]
                assert len({e.people for e in entries}) == 1
                rows.append([task_name if region == "trunk" else "", region_name, int(entries[0].people),
                             *(shade(e.r) for e in entries)])
        headers = [METHOD[m].replace(" + ", " +\n").replace("weighted Lucas", "weighted\nLucas").replace("Temporal CNN", "Temporal\nCNN").replace("sway correction", "sway\ncorrection")
                   for m in methods]
        table(base / f"by_task_{suffix}", ["Task", "Region", "n", *headers, *headers], rows,
              group_col=0, left=(0, 1), breaks=breaks, pad=6, row=22,
              spans=[(0, 3, f"{name} correlation (r)"), (3, 3+n, BAND[bands[0]] + " Hz"),
                     (3+n, 3+2*n, BAND[bands[1]] + " Hz")])


def make_waves():
    main_plots()
    contrasts()
    for panel in COHORT:
        for sig in SIGNAL:
            matrices(panel, sig)


def region_plot(sig, signal, paired, path):
    """One frequency marker per band. The overlapping full band is tabulated separately."""
    fig = canvas(579, 300)
    ax = fig.add_axes([.21, .21, .77, .68])
    y = np.arange(len(REGION))
    markers = [("slow", "s", BLUE), ("mid", "o", TEAL), ("high", "D", RUST)]
    for i, (band, marker, color) in enumerate(markers):
        values = [ci(paired.loc[sig, region, band, MODEL, "gv"]) for region in REGION]
        point, lo, hi = np.array(values).T
        ax.errorbar(point, y + (i - 1) * .255, xerr=[point - lo, hi - point], color=color,
                    marker=marker, ls="", ms=7.7, mec="white", mew=.8, capsize=3.2,
                    elinewidth=1.6, label=f"{BAND[band]} Hz")
    if sig == "acc":
        ax.set(xticks=[0, .1, .2, .3, .4], xlim=(-.01, .411))
    else:
        ax.set(xticks=[-.02, 0, .02, .04, .06, .08, .1], xlim=(-.022, .102))
    ax.set_yticks(y, REGION.values(), color=INK, fontsize=14)
    ax.set_ylim(len(y) - .51, -.49)
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.75)
    ax.axvline(0, c=MUTED, lw=.9, zorder=1)
    ax.hlines(y[:-1] + .5, *ax.get_xlim(), color=GRID, lw=.55, zorder=0)
    ax.set_xlabel(f"{signal} Δr (95% CI), {METHOD[MODEL]} − GVHMR", labelpad=7)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(.5, 1), borderaxespad=0, columnspacing=1.8)
    save(fig, path, tight=True)

