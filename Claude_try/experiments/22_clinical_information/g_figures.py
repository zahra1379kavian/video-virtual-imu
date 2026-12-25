"""Experiment 22, step g. Figures from the tables of steps e and f.

  fig1_primary.png            every clinical variable, all six tests, encoder + features: both sets, worn reference, difference
  fig2_by_test.png            concordance of each set and their difference, by test and variable
  fig3_overall_by_arm.png     mean difference over the clinical variables, by test and description of the signals
  fig4_feature_correlations.png   every shared feature against every clinical variable: one set against the other
  fig5_named_measures.png     established movement measures against frailty and clinic gait speed
  fig6_adjusted.png           post hoc: the ordered variables with sex, age, height and weight removed

Colours (fixed by entity): round two blue, baseline orange, worn sensors grey; differences on a blue-grey-orange scale.

    ~/fall_project/.venv/bin/python g_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from b_clinical import CLINICAL_FAMILIES, VARIABLES
from e_statistics import TEST_NAMES
from f_features import NAMED

CLAUDE_TRY = Path(__file__).resolve().parents[2]
TABLES = CLAUDE_TRY / "tables/22_clinical_information"
OUT = CLAUDE_TRY / "figures/22_clinical_information"
BLUE, ORANGE = "#257de0", "#f47230"
INK, SECOND, GRID, AXIS, BAND = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ececec"
DIVERGING = LinearSegmentedColormap.from_list("baseline_round_two", ["#a8420d", ORANGE, "#f9bd9c", "#efefef", "#9dc8f7", BLUE, "#0f4a96"])
SEQUENTIAL = LinearSegmentedColormap.from_list("concordance", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
ORDER = [v[0] for v in VARIABLES]
LABEL = {v[0]: v[1] for v in VARIABLES}
FAMILY = {v[0]: v[2] for v in VARIABLES}
TESTS = list(TEST_NAMES.values())


def style():
    try:
        font_manager.findfont(font_manager.FontProperties(family="Times New Roman"), fallback_to_default=False)
        family = "Times New Roman"
    except ValueError:
        family = "DejaVu Serif"
    plt.rcParams.update({"font.family": family, "font.size": 11, "axes.edgecolor": AXIS, "axes.linewidth": .8, "xtick.color": SECOND, "ytick.color": INK,
                         "axes.labelcolor": SECOND, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white",
                         "xtick.major.width": .8, "ytick.major.width": 0, "mathtext.fontset": "stix"})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)
    print("wrote", OUT / name)


def rows_by_family(table, families):
    """Row positions (top to bottom) with a header line per family."""
    position, labels, headers, y = {}, [], [], 0
    for family in families:
        names = [n for n in ORDER if FAMILY[n] == family and n in set(table.variable)]
        if not names:
            continue
        headers.append((y, family))
        y += 1
        for name in names:
            position[name] = y
            y += 1
        y += .5
    return position, headers, y


def marker(ax, x, y, colour, filled, size=6.5, shape="o", z=4):
    ax.plot([x], [y], shape, ms=size, mfc=colour if filled else "white", mec=colour, mew=1.5, zorder=z, clip_on=False)


def forest(table, summary, families, title, subtitle, name, note, lane=.17, context_note=True):
    """Left: concordance of the two sets (and worn). Right: round two minus baseline with its interval."""
    position, headers, height = rows_by_family(table, families)
    table = table.set_index("variable")
    top = 1.6 if summary is not None else 0
    tall = .235 * (height + top) + 2.5
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, tall), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=.06), sharey=True)
    fig.subplots_adjust(top=1 - 1.15 / tall, bottom=1.35 / tall, left=.3, right=.86)
    low = min(.1, float(table[["round_two", "baseline"]].min().min()) - .04)
    for ax in (left, right):
        ax.set_ylim(height - .3, -top - .6)
        ax.set_yticks([])
        ax.tick_params(axis="x", length=3)
        ax.spines["left"].set_visible(False)
        for y, _ in headers:
            ax.axhspan(y - .5, y + .5, color="white", zorder=0)
    left.set_xlim(low, 1.0)
    for x in np.arange(np.ceil(low * 10) / 10, 1.01, .1):
        left.axvline(x, color=GRID, lw=.8, zorder=0)
    left.axvline(.5, color=AXIS, lw=1.2, zorder=1)
    edge = max(.3, float(np.nanmax(np.abs(table[["difference_low", "difference_high"]].to_numpy()))) + .03)
    right.set_xlim(-edge, edge)
    for x in np.arange(-.6, .61, .1):
        if abs(x) < edge:
            right.axvline(x, color=GRID, lw=.8, zorder=0)
    right.axvline(0, color=AXIS, lw=1.2, zorder=1)
    for y, family in headers:
        left.text(low - .012, y, "Context: person and body size" if family == "Person and body size" else family, ha="right", va="center", fontsize=11.5, fontweight="bold")
    for variable, y in position.items():
        r = table.loc[variable]
        left.text(low - .012, y, r.label, ha="right", va="center", fontsize=10.5)
        left.plot([r.shuffled_05, r.shuffled_95], [y, y], color=BAND, lw=9, solid_capstyle="butt", zorder=1)
        if np.isfinite(r.get("worn", np.nan)):
            left.plot([r.worn, r.worn], [y - .36, y + .36], color=SECOND, lw=1.6, zorder=3)
        marker(left, r.baseline, y - lane, ORANGE, r.p_baseline_bh < .05)
        marker(left, r.round_two, y + lane, BLUE, r.p_round_two_bh < .05)
        right.plot([r.difference_low, r.difference_high], [y, y], color=INK, lw=1.3, zorder=3)
        marker(right, r.difference, y, INK, r.p_difference_bh < .05, size=6)
        if r.p_difference < .05:
            p = "p < 0.001" if r.p_difference < .001 else f"p = {r.p_difference:.3f}"
            right.text(edge * 1.02, y, f"{p}, adjusted {r.p_difference_bh:.2f}" if r.p_difference_bh >= .005 else f"{p}, adjusted {r.p_difference_bh:.3f}", ha="left", va="center", fontsize=9.5, color=SECOND)
    if summary is not None:
        y = -top + .35
        s = summary
        left.text(low - .012, y, f"Mean of the {int(s.variables)} clinical variables", ha="right", va="center", fontsize=11.5, fontweight="bold")
        left.plot([2 * s.shuffled_mean - s.shuffled_95, s.shuffled_95], [y, y], color=BAND, lw=9, solid_capstyle="butt", zorder=1)
        marker(left, s.baseline, y - lane, ORANGE, s.p_baseline < .05, shape="D", size=7)
        marker(left, s.round_two, y + lane, BLUE, s.p_round_two < .05, shape="D", size=7)
        right.plot([s.difference_low, s.difference_high], [y, y], color=INK, lw=1.6, zorder=3)
        marker(right, s.difference, y, INK, (s.difference_low > 0 or s.difference_high < 0) and s.shuffled_difference_share < .05, shape="D", size=6.5)
        right.text(edge * 1.02, y, f"{s.difference:+.3f}  [{s.difference_low:+.3f}, {s.difference_high:+.3f}]", ha="left", va="center", fontsize=9.5, color=SECOND)
        for ax in (left, right):
            ax.axhline(-top + 1.15, color=AXIS, lw=.8)
    left.set_xlabel("Concordance: share of pairs of people ordered correctly (0.5 = chance)")
    right.set_xlabel("Round two minus baseline, with 95% interval")
    right.text(0, 1.004, "← baseline higher", ha="left", va="bottom", fontsize=10, color=SECOND, transform=right.transAxes)
    right.text(1, 1.004, "round two higher →", ha="right", va="bottom", fontsize=10, color=SECOND, transform=right.transAxes)
    handles = [Line2D([], [], marker="o", ls="", ms=6.5, mfc=BLUE, mec=BLUE, mew=1.5, label="Round two"), Line2D([], [], marker="o", ls="", ms=6.5, mfc=ORANGE, mec=ORANGE, mew=1.5, label="Baseline (body model alone)"),
               Line2D([], [], marker="o", ls="", ms=6.5, mfc="white", mec=SECOND, mew=1.5, label="hollow: not above chance (left) or no difference (right) after correction"),
               Line2D([], [], marker="|", ls="", ms=11, mec=SECOND, mew=1.6, label="Worn sensors (reference)"), Patch(color=BAND, label="Shuffled clinical table, 5th–95th percentile")]
    centre = (.3 + .86) / 2
    fig.legend(handles=handles, loc="center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(centre, .62 / tall), handletextpad=.4, columnspacing=1.6)
    fig.text(centre, 1 - .1 / tall, title, ha="center", va="top", fontsize=14, fontweight="bold")
    fig.text(centre, 1 - .47 / tall, subtitle, ha="center", va="top", fontsize=10.5, color=SECOND)
    fig.text(centre, .26 / tall, note, ha="center", va="top", fontsize=10, color=SECOND)
    save(fig, name)


def figure_by_test(table):
    part = table[table.arm.eq("encoder+features")]
    position, headers, height = rows_by_family(part, CLINICAL_FAMILIES + ["Person and body size"])
    tall = .215 * height + 2.9
    fig, axes = plt.subplots(1, 3, figsize=(15.4, tall), gridspec_kw=dict(wspace=.07))
    fig.subplots_adjust(top=1 - 1.45 / tall, bottom=1.3 / tall, left=.2, right=.99)
    panels = [("baseline", "Baseline (body model alone)", SEQUENTIAL, (.5, 1.), "p_baseline"), ("round_two", "Round two", SEQUENTIAL, (.5, 1.), "p_round_two"),
              ("difference", "Round two minus baseline", DIVERGING, (-.3, .3), "p_difference")]
    for ax, (column, title, cmap, limits, p) in zip(axes, panels):
        grid = np.full((int(np.ceil(height)) * 2, len(TESTS)), np.nan)
        ax.set_xlim(-.5, len(TESTS) - .5 + .25)
        ax.set_ylim(height - .3, -.6)
        for variable, y in position.items():
            for k, test in enumerate(TESTS):
                r = part[(part.variable == variable) & (part.test == test)]
                if not len(r):
                    continue
                r = r.iloc[0]
                x = k + (.25 if k else 0)                                      # a gap after "All six tests"
                value = (r[column] - limits[0]) / (limits[1] - limits[0])
                ax.add_patch(plt.Rectangle((x - .47, y - .44), .94, .88, color=cmap(float(np.clip(value, 0, 1))), lw=0))
                clinical = r.family in CLINICAL_FAMILIES
                adjusted = r[p + "_bh"] if (k == 0 or not clinical) else r[p + "_bh_grid"]
                dark = value > .62 if column != "difference" else abs(value - .5) > .3
                if adjusted < .05:
                    ax.plot([x], [y], "o", ms=4.2, color="white" if dark else INK, zorder=3)
                elif column == "difference" and r[p] < .05:
                    ax.plot([x], [y], "o", ms=4.2, mfc="none", mec="white" if dark else INK, mew=1, zorder=3)
        ax.set_xticks([k + (.25 if k else 0) for k in range(len(TESTS))])
        short = {"All six tests": "All six\ntests", "6-min walk": "6-min\nwalk", "360° turn": "360°\nturn", "5× sit-to-stand": "5× sit-\nto-stand", "TUG": "TUG", "Sway, eyes open": "Sway,\neyes\nopen", "Sway, eyes closed": "Sway,\neyes\nclosed"}
        ax.set_xticklabels([short[t] for t in TESTS], fontsize=9.5, color=INK, va="bottom")
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(title, fontsize=12.5, fontweight="bold", pad=50)
        if ax is axes[0]:
            for y, family in headers:
                ax.text(-.62, y, family, ha="right", va="center", fontsize=11, fontweight="bold")
            for variable, y in position.items():
                ax.text(-.62, y, LABEL[variable], ha="right", va="center", fontsize=10)
        scale = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(*limits), cmap=cmap), cax=ax.inset_axes([.03, -.028, .94, .011]), orientation="horizontal")
        scale.outline.set_visible(False)
        scale.ax.tick_params(length=2, labelsize=9.5)
        scale.set_label("Concordance (0.5 = chance; lower values shown as 0.5)" if column != "difference" else "Difference (orange: baseline higher, blue: round two higher)", fontsize=10)
    fig.text(.595, 1 - .1 / tall, "Where the clinical information sits: by test and variable (encoder + features)", ha="center", va="top", fontsize=14, fontweight="bold")
    fig.text(.595, .5 / tall, "Filled dot: above chance (left, middle) or different between the sets (right) after correction for multiple comparisons. "
             "Open dot (right): unadjusted p < 0.05 only.\nFirst column: one model from all six tests. Single tests are corrected as one family of 210; the context variables among themselves.",
             ha="center", va="top", fontsize=10, color=SECOND)
    save(fig, "fig2_by_test.png")


def figure_overall(overall):
    part = overall[overall.group.eq("All clinical variables")]
    arms = [("encoder", "Encoder values"), ("features", "Movement features"), ("encoder+features", "Encoder + features\n(primary)"), ("statistics", "Plain signal statistics"), ("all three", "All three")]
    fig, axes = plt.subplots(1, 5, figsize=(14.2, 3.9), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, (arm, title) in zip(axes, arms):
        ax.set_xlim(-.17, .17)
        ax.set_ylim(len(TESTS) - .5, -.6)
        for x in (-.15, -.1, -.05, .05, .1, .15):
            ax.axvline(x, color=GRID, lw=.8, zorder=0)
        ax.axvline(0, color=AXIS, lw=1.2, zorder=1)
        ax.axhline(.5, color=AXIS, lw=.8)
        for k, test in enumerate(TESTS):
            r = part[(part.arm == arm) & (part.test == test)].iloc[0]
            ax.plot([r.shuffled_difference_95 * -1, r.shuffled_difference_95], [k, k], color=BAND, lw=9, solid_capstyle="butt", zorder=1)
            ax.plot([r.difference_low, r.difference_high], [k, k], color=INK, lw=1.4, zorder=3)
            excludes = r.difference_low > 0 or r.difference_high < 0
            marker(ax, r.difference, k, INK, excludes and r.shuffled_difference_share < .05, size=6.5, shape="D" if k == 0 else "o")
            if excludes:
                ax.text(.165 if r.difference < 0 else -.165, k, f"{r.difference:+.3f}", ha="right" if r.difference < 0 else "left", va="center", fontsize=9.5, color=SECOND)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_yticks(range(len(TESTS)))
        ax.set_yticklabels(TESTS, fontsize=10.5)
        ax.tick_params(axis="x", length=3, labelsize=9.5)
        ax.set_xticks([-.1, 0, .1])
        ax.spines["left"].set_visible(False)
    for ax in axes:
        ax.set_xlabel("← baseline higher        round two higher →", fontsize=9.5)
    fig.text(.5, -.07, "Mean concordance over the 35 clinical variables: round two minus baseline (95% interval from resampling people)", ha="center", fontsize=11, color=SECOND)
    fig.suptitle("Overall difference between the two signal sets, by test and by description of the signals", fontsize=13.5, fontweight="bold", y=1.1)
    fig.legend(handles=[Patch(color=BAND, label="95% of the differences produced by a shuffled clinical table"), Line2D([], [], marker="o", ls="", ms=6.5, mfc="white", mec=INK, mew=1.5, label="hollow: does not meet both criteria (interval excludes zero and beyond the shuffled range)")],
               loc="lower center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(.5, -.2))
    fig.text(.5, -.245, "Value printed where the interval excludes zero.", ha="center", fontsize=10, color=SECOND)
    save(fig, "fig3_overall_by_arm.png")


def figure_features(correlations):
    part = correlations[correlations.family.isin(CLINICAL_FAMILIES)]
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.6), sharex=True, sharey=True, gridspec_kw=dict(wspace=.07, hspace=.2))
    for ax, test in zip(axes.ravel(), TESTS[1:]):
        d = part[part.test.eq(test)].dropna(subset=["rho_round_two", "rho_baseline"])
        ax.plot([-1, 1], [-1, 1], color=AXIS, lw=1, zorder=1)
        ax.axhline(0, color=GRID, lw=.8, zorder=0)
        ax.axvline(0, color=GRID, lw=.8, zorder=0)
        ax.plot(d.rho_baseline, d.rho_round_two, "o", ms=2.6, mfc=BLUE, mec="none", alpha=.22, zorder=2, rasterized=True)
        one = d.drop_duplicates("key")
        ax.set_title(test, fontsize=12, fontweight="bold")
        ax.text(.86, -.86, f"{len(one)} features × 35 variables\ncorrelation between the sets: {np.corrcoef(d.rho_baseline, d.rho_round_two)[0, 1]:.2f}\n"
                f"same feature in both sets,\nagreement across people (median): {one.feature_agreement_between_sets.median():.2f}", ha="right", va="bottom", fontsize=9.5, color=SECOND,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1.5))
        ax.set_xlim(-.9, .9)
        ax.set_ylim(-.9, .9)
        ax.set_xticks([-.8, -.4, 0, .4, .8])
        ax.set_yticks([-.8, -.4, 0, .4, .8])
        ax.tick_params(length=3, labelsize=9.5, colors=SECOND)
        ax.set_aspect("equal")
    fig.supxlabel("Baseline: Spearman correlation between a movement feature and a clinical variable", fontsize=11, color=SECOND, y=.035)
    fig.supylabel("Round two: the same feature and variable", fontsize=11, color=SECOND, x=.045)
    fig.suptitle("Single movement features against the clinical variables: one signal set against the other", fontsize=13.5, fontweight="bold", y=.975)
    fig.text(.5, -.005, "Each point is one feature and one clinical variable (40 people). On the diagonal the two sets tell the same story.", ha="center", fontsize=10, color=SECOND)
    save(fig, "fig4_feature_correlations.png")


def figure_named(named):
    outcomes = [("frailty_composite", "Frailty composite", 1), ("gait_speed", "Clinic gait speed", -1)]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 7.3), sharey=True, gridspec_kw=dict(wspace=.05))
    measures = [n[2] for n in NAMED]
    breaks = [i for i in range(1, len(NAMED)) if NAMED[i][0] != NAMED[i - 1][0]]
    for ax, (variable, title, direction) in zip(axes, outcomes):
        d = named[named.variable.eq(variable)].set_index("measure")
        ax.set_xlim(-.62, 1.0)
        ax.set_ylim(len(measures) - .5, -.6)
        for x in np.arange(-.6, 1.01, .2):
            ax.axvline(x, color=GRID, lw=.8, zorder=0)
        ax.axvline(0, color=AXIS, lw=1.2, zorder=1)
        for b in breaks:
            ax.axhline(b - .5, color=GRID, lw=.8)
        for k, measure in enumerate(measures):
            r = d.loc[measure]
            sign = r.expected_sign_with_worse_function * direction
            if np.isfinite(r.rho_worn):
                ax.plot([sign * r.rho_worn] * 2, [k - .36, k + .36], color=SECOND, lw=1.6, zorder=3)
            marker(ax, sign * r.rho_baseline, k - .17, ORANGE, True, size=6)
            if np.isfinite(r.rho_round_two):
                marker(ax, sign * r.rho_round_two, k + .17, BLUE, True, size=6)
            else:
                ax.text(-.6, k + .17, f"round two: a value for {int(r.people_round_two)} people only (baseline {int(r.people_baseline)})", ha="left", va="center", fontsize=8.8, color=SECOND, style="italic")
        ax.set_title(f"against: {title}", fontsize=12, fontweight="bold")
        ax.set_yticks(range(len(measures)))
        ax.set_yticklabels(measures, fontsize=10.5)
        ax.tick_params(axis="x", length=3, labelsize=9.5)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Spearman correlation in the clinically expected direction\n(positive: worse movement goes with worse clinical status)", fontsize=10.5)
    handles = [Line2D([], [], marker="o", ls="", ms=6.5, mfc=BLUE, mec=BLUE, label="Round two"), Line2D([], [], marker="o", ls="", ms=6.5, mfc=ORANGE, mec=ORANGE, label="Baseline (body model alone)"),
               Line2D([], [], marker="|", ls="", ms=11, mec=SECOND, mew=1.6, label="Worn sensors (reference)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, -.045))
    fig.suptitle("Established movement measures against frailty and clinic gait speed", fontsize=13.5, fontweight="bold", y=.97)
    save(fig, "fig5_named_measures.png")


def main():
    style()
    table = pd.read_csv(TABLES / "concordance_all.csv")
    overall = pd.read_csv(TABLES / "overall.csv")
    primary = table[table.testset.eq("all_tests") & table.arm.eq("encoder+features")]
    summary = overall[overall.testset.eq("all_tests") & overall.arm.eq("encoder+features") & overall.group.eq("All clinical variables")].iloc[0]
    n = int(primary.people.max())
    forest(primary, summary, CLINICAL_FAMILIES + ["Person and body size"],
           "Clinical information in the virtual-IMU signals: round two against the baseline",
           f"One model per variable from all six tests (encoder + features), leave-pair-out, {n} people. For a yes/no variable the concordance is the held-out AUC.",
           "fig1_primary.png",
           "No difference between the sets survives correction among the 35 clinical variables (grey text: unadjusted p < 0.05). "
           "The last block is context: who the person is, not how they function.")
    figure_by_test(table)
    figure_overall(overall)
    figure_features(pd.read_csv(TABLES / "feature_correlations.csv"))
    figure_named(pd.read_csv(TABLES / "named_measures.csv"))
    path = TABLES / "adjusted.csv"
    if path.exists():
        adjusted = pd.read_csv(path)
        part = adjusted[adjusted.testset.eq("all_tests") & adjusted.arm.eq("encoder+features")]
        s = pd.read_csv(TABLES / "adjusted_overall.csv")
        s = s[s.testset.eq("all_tests") & s.arm.eq("encoder+features") & s.group.eq("All clinical variables")].iloc[0]
        forest(part, s, CLINICAL_FAMILIES, "Beyond who the person is: clinical variables with sex, age, height and weight removed",
               "Added after the first results (post hoc). Ordered variables only; all six tests, encoder + features, leave-pair-out.", "fig6_adjusted.png",
               "Each variable is the part that sex, age, height and weight do not explain.")


if __name__ == "__main__":
    main()
