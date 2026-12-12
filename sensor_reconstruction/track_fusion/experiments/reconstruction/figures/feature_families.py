"""Shared statistics and rendering for agreement by measure family."""

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

FAMILY_ORDER = [
    "Timing",
    "Count",
    "Speed & range",
    "Posture angle",
    "Variability & symmetry",
    "Sway magnitude",
    "Sway frequency & shape",
    "Sway complexity",
    "Sensor coordination",
]
GROUP_LABELS = [
    "Walking, turning, chair rise, TUG",
    "Standing, eyes open",
    "Standing, eyes closed",
]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BODY, ROUTER = "#8c8c8c", "#257de0"
PLOT_STYLE = {
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
}


def icc_columns(A, B):
    """ICC(A,1) of every column at once (people x features, NaN where a person has no value); same numbers as icc_one."""
    ok = np.isfinite(A) & np.isfinite(B)
    n = ok.sum(0).astype(float)
    A = np.where(ok, A, np.nan)
    B = np.where(ok, B, np.nan)
    ca, cb = np.nanmean(A, 0), np.nanmean(B, 0)
    m = (ca + cb) / 2
    between = 2 * np.nansum(((A + B) / 2 - m) ** 2, 0) / (n - 1)
    source = n * ((ca - m) ** 2 + (cb - m) ** 2)
    resid = 2 * np.nansum(((A - B) / 2 - (ca - cb) / 2) ** 2, 0) / (n - 1)
    den = between + resid + (2 / n) * (source - resid)
    out = np.where((n >= 3) & (den > 1e-15), (between - resid) / den, np.nan)
    flat = (np.nanmax(A, 0) - np.nanmin(A, 0) == 0) | (
        np.nanmax(B, 0) - np.nanmin(B, 0) == 0
    )
    out[flat | (n < 3)] = np.nan
    return out


def plot_family_agreement(table, path, body_method, routed_method, tracker):
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    counts = (
        table.drop_duplicates(["group", "family"])
        .pivot(index="family", columns="group", values="features")
        .reindex(index=FAMILY_ORDER, columns=GROUP_LABELS)
        .fillna(0)
        .astype(int)
    )
    moving = counts.index[counts[GROUP_LABELS[0]] > 0]
    opened, closed = GROUP_LABELS[1:]
    standing = counts.index[counts[[opened, closed]].sum(axis=1) > 0]
    separate_counts = not counts[opened].equals(counts[closed])
    note = (
        "Feature counts (open / closed for standing)"
        if separate_counts
        else "Parentheses show feature counts"
    )
    lower = min(-0.25, np.floor(table.lower.min() * 4) / 4)
    ticks = np.arange(int(np.ceil(lower * 2)), 3) / 2
    with plt.rc_context(PLOT_STYLE):
        fig = plt.figure(figsize=(6.1 if separate_counts else 5.5, 2.05))
        axes = [fig.add_axes([left, 0.27, 0.16, 0.61]) for left in (0.235, 0.665, 0.84)]
        for i, (ax, group) in enumerate(zip(axes, GROUP_LABELS)):
            families = moving if i == 0 else standing
            y = np.arange(len(families))[::-1]
            panel = table[table.group == group]
            ax.axvspan(0.75, 1.02, color="#f1f1f1", lw=0, zorder=0)
            ax.axvline(0, color=GRID, lw=0.6, zorder=0)
            for method, offset, color, marker, label in [
                (body_method, 0.15, BODY, "o", "GVHMR + WIMUSim"),
                (
                    routed_method,
                    -0.15,
                    ROUTER,
                    "D",
                    f"Expected-loss routing ({tracker})",
                ),
            ]:
                rows = (
                    panel[panel.method == method].set_index("family").reindex(families)
                )
                ax.hlines(
                    y + offset, rows.lower, rows.upper, color=color, lw=1.1, zorder=2
                )
                ax.plot(
                    rows.median_icc,
                    y + offset,
                    marker,
                    color=color,
                    ms=4.3,
                    mec="white",
                    mew=0.5,
                    zorder=3,
                    label=label,
                )
            if i == 1 and separate_counts:
                labels = [
                    f"{family} ({counts.loc[family, opened]}/{counts.loc[family, closed]})"
                    for family in families
                ]
            else:
                labels = [
                    f"{family} ({counts.loc[family, group]})" for family in families
                ]
            ax.set_yticks(y, [] if i == 2 else labels, color=INK)
            ax.tick_params(axis="y", length=0)
            ax.set_ylim(-0.55, max(1, len(families)) - 0.45)
            ax.set_xlim(lower, 1.02)
            ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
            ax.set_title(
                ["Moving tasks", "Eyes open", "Eyes closed"][i], loc="left", pad=4
            )
            ax.spines["left"].set_visible(False)
        fig.text(
            0.585,
            0.1,
            "Median ICC(A,1) with 95% interval",
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK,
        )
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="center left",
            bbox_to_anchor=(0, 0.037),
            ncol=2,
            handletextpad=0.2,
            columnspacing=0.8,
            borderpad=0,
        )
        fig.text(0.995, 0.037, note, ha="right", va="center", fontsize=8.5)
        fig.savefig(path)
        plt.close(fig)
