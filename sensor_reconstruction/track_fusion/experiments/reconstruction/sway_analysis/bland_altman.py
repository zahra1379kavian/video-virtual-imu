"""Plot agreement between calibrated tilt and the measured lumbar IMU."""

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

from paths import FIGURES
from sensor_reconstruction.track_fusion.experiments.reconstruction.figures.feature_families import (
    icc_columns,
)
from study_paths import PAPER_OUTPUT


MEASURES = (
    (
        "sway_acceleration_rms_AP",
        "AP RMS",
        "m/s²",
        (0, 0.325),
        [0, 0.1, 0.2, 0.3],
        (-0.135, 0.163),
    ),
    (
        "sway_acceleration_rms_ML",
        "ML RMS",
        "m/s²",
        (0, 0.175),
        [0, 0.05, 0.1, 0.15],
        (-0.074, 0.159),
    ),
    ("sway_jerk_cost", "Jerk cost", "m²/s$^5$", (-0.5, 14.6), [0, 4, 8, 12], (-26, 9)),
    (
        "sway_acceleration_ellipse_95_area",
        "Sway area",
        "m²/s$^4$",
        (-0.02, 0.63),
        [0, 0.2, 0.4, 0.6],
        (-0.21, 0.47),
    ),
    (
        "sway_extended_lumbar_acceleration_spectral_30_planar",
        "Mean frequency",
        "Hz",
        (0.14, 1.08),
        [0.2, 0.4, 0.6, 0.8, 1],
        (-1.23, 0.27),
    ),
)
CONDITIONS = ("eyes_open", "eyes_closed")
METHODS = ("body", "tilt", "routed")
FONT = "Times New Roman"
INK = "#1d2832"
ORANGE = "#b04e1d"


def participant_pairs():
    features = [measure[0] for measure in MEASURES]
    methods = ["worn", *METHODS]
    columns = [
        "task",
        "cohort",
        "subject",
        "clip_id",
        "method",
        "feature",
        "value",
        "condition",
    ]
    chunks = pd.read_csv(
        PAPER_OUTPUT / "clip_features.csv.gz", usecols=columns, chunksize=100_000
    )
    rows = pd.concat(
        [
            chunk[
                (chunk.task == "sway")
                & (chunk.cohort == "evaluation")
                & chunk.feature.isin(features)
                & chunk.method.isin(methods)
            ]
            for chunk in chunks
        ]
    )
    clips = rows.pivot(
        index=["feature", "condition", "subject", "clip_id"],
        columns="method",
        values="value",
    )
    # Match the clips included in the paper's agreement comparison.
    complete = clips.dropna(subset=methods)
    return complete.groupby(level=["feature", "condition", "subject"])[methods].mean()


def agreement_table(pairs):
    rows = []
    for (feature, condition), group in pairs.groupby(level=["feature", "condition"]):
        measured = group[["worn"]].to_numpy()
        agreement = icc_columns(measured, group[list(METHODS)].to_numpy())
        rows.append(
            dict(feature=feature, condition=condition, people=len(group))
            | dict(zip(METHODS, agreement))
        )
    return pd.DataFrame(rows)


def draw_panel(ax, participant, xlim, xticks, ylim, precision):
    mean = (participant.tilt + participant.worn) / 2
    difference = participant.tilt - participant.worn
    assert mean.between(*xlim, inclusive="neither").all()
    assert difference.between(*ylim, inclusive="neither").all()
    bias = difference.mean()
    half_width = 1.96 * difference.std(ddof=1)
    limits = (bias - half_width, bias + half_width)

    ax.set(xlim=xlim, ylim=ylim, xticks=xticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.axhline(0, color="#c1c9d0", lw=0.84, zorder=0)
    for limit in limits:
        ax.axhline(limit, ls=(0, (4, 3)), lw=1.1, color="#516372", zorder=1)
    ax.axhline(bias, lw=1.5, color=ORANGE, zorder=2)
    levels = [limits[0], bias, limits[1]]
    ax.set_yticks(
        levels, [f"{value:.{precision}f}".replace("-", "−") for value in levels]
    )
    ax.get_yticklabels()[1].set_color(ORANGE)
    ax.scatter(
        mean, difference, c="#166eaf", s=29, ec="white", lw=0.55, alpha=0.87, zorder=3
    )


def main():
    for weight in ("normal", "bold"):
        font = font_manager.findfont(
            font_manager.FontProperties(family=FONT, weight=weight),
            fallback_to_default=False,
        )
        assert font_manager.get_font(font).family_name == FONT

    mpl.rcParams.update(
        {
            "font.family": FONT,
            "font.size": 13,
            "text.color": INK,
            "mathtext.fontset": "custom",
            "mathtext.rm": FONT,
            "mathtext.it": f"{FONT}:italic",
            "mathtext.bf": f"{FONT}:bold",
            "mathtext.cal": FONT,
            "mathtext.tt": FONT,
            "mathtext.sf": FONT,
            "mathtext.fallback": None,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#889098",
            "axes.linewidth": 0.72,
            "xtick.color": "#475560",
            "ytick.color": "#475560",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
        }
    )
    pairs = participant_pairs()
    left, right = 0.226, 0.988
    fig, axes = plt.subplots(
        len(MEASURES),
        len(CONDITIONS),
        figsize=(9, 6.25),
        gridspec_kw=dict(
            left=left, right=right, top=0.943, bottom=0.103, wspace=0.2, hspace=0.31
        ),
    )
    for row, (feature, label, unit, xlim, xticks, ylim) in zip(axes, MEASURES):
        box = row[0].get_position()
        center = (box.y0 + box.y1) / 2
        fig.text(
            0.161,
            center + 0.019,
            label,
            ha="right",
            va="center",
            fontsize=13.3,
            weight="bold",
        )
        fig.text(0.161, center - 0.019, unit, ha="right", va="center", fontsize=13)
        panel_ranges = [(xlim, xticks, ylim), (xlim, xticks, ylim)]
        precision = 3
        if feature == "sway_jerk_cost":
            panel_ranges[0] = ((0, 5.65), [0, 1, 2, 3, 4, 5], (-4.2, 1.5))
            precision = 2
        for ax, condition, ranges in zip(row, CONDITIONS, panel_ranges):
            draw_panel(ax, pairs.loc[(feature, condition)], *ranges, precision)

    for ax, title in zip(axes[0], ("Eyes open", "Eyes closed")):
        ax.set_title(title, fontsize=15, weight="bold", pad=5)
    fig.supxlabel(
        "Mean of calibrated tilt and measured IMU",
        x=(left + right) / 2,
        y=0.012,
        fontsize=14,
    )
    fig.supylabel("Calibrated tilt − measured IMU", x=0.006, fontsize=14)
    FIGURES.mkdir(parents=True, exist_ok=True)
    agreement_table(pairs).to_csv(FIGURES / "lumbar_sway_agreement.csv", index=False)
    fig.savefig(
        FIGURES / "fig_sway_bland_altman.png",
        dpi=370,
        bbox_inches="tight",
        pad_inches=0.035,
        facecolor="white",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
