"""Comparison of CFS correlations on the same participants within each feature."""
import numpy as np
from matplotlib.lines import Line2D

from features_panel import FRAILTY
from labels import GROUP, METHOD, MODEL, PANEL, ordered_methods
from layout import (BLUE, GRID, MUTED, PAPER, RUST, Scale, canvas, ci, fmt,
                    indexed, interval, read, save, table)

GROUPS = {**GROUP, "worn link at least 0.3": "Worn |ρ| ≥ 0.30"}


def scatter():
    data = read("all_frailty_entries")
    fig = canvas(737, 298)
    axes = fig.subplots(1, 3, sharex=True, sharey=True, gridspec_kw={"wspace": .105})
    fig.subplots_adjust(left=.082, bottom=.18, right=.986, top=.84)
    ticks = [-1, -.5, 0, .5, 1]
    marks = [("Moving tasks", "o", BLUE), ("Standing", "D", RUST)]
    for ax, model in zip(axes, ("gv", MODEL, "rout"), strict=True):
        points = data[data.method == model]
        assert len(points) == 48
        ax.axhline(0, color=GRID, lw=.8)
        ax.axvline(0, color=GRID, lw=.8)
        ax.plot([-1, 1], [-1, 1], ls=(0, (4, 3)), color=MUTED, lw=1)
        for (_, marker, color), standing in zip(marks, (False, True), strict=True):
            block = points[points.group.str.startswith("sway") == standing]
            ax.scatter(block.worn, block.virtual, marker=marker, s=38, c=color, alpha=.88,
                       lw=.6, edgecolors="white", zorder=3)
        ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=ticks, yticks=ticks, aspect="equal")
        ax.tick_params(length=3, pad=4)
        ax.set_xlabel(METHOD[model], fontsize=14, labelpad=6, weight="bold")
        ax.xaxis.set_label_position("top")
    axes[0].set_ylabel("Virtual IMU correlation with CFS (ρ)")
    fig.supxlabel("Worn IMU correlation with the Clinical Frailty Scale (ρ)", x=.53, y=.013, fontsize=15)
    handles = [Line2D([], [], ls="", marker=m, ms=7.5, color=c, label=n) for n, m, c in marks]
    handles.append(Line2D([], [], color=MUTED, ls=(0, (4, 3)), label="Equal correlations"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(.53, 1.04),
               columnspacing=2, handletextpad=.4)
    save(fig, PAPER / "07_frailty_correlations", tight=True)


def make_frailty():
    scatter()
    for panel in ("all", "all_round2", "final_no_round2", "htd"):
        folder = FRAILTY / PANEL[panel]
        d = indexed(panel + "_frailty", "group", "method")
        diffs = indexed(panel + "_frailty_contrasts", "group", "candidate", "comparator")
        features = read(panel + "_frailty_entries")
        methods = ordered_methods(features.method)
        base = methods[0]
        assert base in ("gv", "body")
        summary, changes, concordance = [], [], []
        strengths = [["Worn IMU", *[fmt(d.loc[g, base].worn_strength) for g in GROUP]]]
        for m in methods:
            x = features[features.method == m]
            obs = d.loc["all", m]
            assert len(x) == obs.entries
            np.testing.assert_allclose((x.worn - x.virtual).abs().mean(), obs.gap)
            np.testing.assert_allclose(x.worn.corr(x.virtual), obs.pattern_r)
            summary.append([METHOD[m], *[fmt(d.loc[g, m].gap) for g in GROUPS]])
            strengths.append([METHOD[m], *[fmt(d.loc[g, m].strength) for g in GROUP]])
            concordance.append([METHOD[m], fmt(obs.pattern_r),
                                f"{int(obs.same_sign)} / {int(obs.entries)}"])
            if m != base:
                values = ci(diffs.loc["all", m, base], "gap_change")
                np.testing.assert_allclose(obs.gap - d.loc["all", base].gap, values[0])
                changes.append([METHOD[m], values, interval(values, signed=True)])
        headings = [f"{label}\n({int(d.loc[g, base].entries)})" for g, label in GROUPS.items()]
        table(folder / "table_frailty_gap", ["Method", *headings], summary,
              spans=[(1, 5, "Mean absolute difference in CFS correlations")])
        table(folder / "table_frailty_correlations", ["Method", *headings[:3]],
              strengths, spans=[(1, 4, "Mean |ρ| with the Clinical Frailty Scale")], breaks=[1])
        table(folder / "table_frailty_concordance", ["Method", "Pearson r", "Same sign"],
              concordance, spans=[(1, 3, "Virtual and worn CFS correlations")])
        table(folder / "change_in_frailty_gap", ["Method", "", ""], changes,
              spans=[(1, 3, "Change in absolute CFS correlation gap from GVHMR [95% CI]")],
              plots={1: Scale((-.1, -.05, 0, .05, .1), 203)})
        if panel == "all":
            rows = []
            for group, label in GROUPS.items():
                a, b = d.loc[group, base], d.loc[group, MODEL]
                diff = ci(diffs.loc[group, MODEL, base], "gap_change")
                rows.append([label, int(a.entries), fmt(a.gap), fmt(b.gap), diff, interval(diff, signed=True)])
            table(FRAILTY / "frailty_gap_by_task", ["Feature group", "Features", "GVHMR",
                  "HTD-Refine +\nsway correction", "", ""], rows, breaks=[3],
                  spans=[(2, 4, "Mean absolute gap in CFS ρ"), (4, 6, "Change from GVHMR [95% CI]")],
                  plots={4: Scale((-.15, -.1, -.05, 0, .05, .1, .15), 233)})

