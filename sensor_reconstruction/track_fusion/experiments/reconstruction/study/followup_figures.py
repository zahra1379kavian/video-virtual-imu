"""Draw PNG figures from the follow-up summary tables."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.font_manager import findfont
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from summarize_feature_agreement import MEASURES

TASKS = [
    ("walk", "6min", "Walking"),
    ("turn_360", "1x", "360° turn"),
    ("sit_to_stand", "5x", "Chair rise"),
    ("tug", "3m_walkway", "TUG"),
    ("sway", "eyes_open", "Standing, eyes open"),
    ("sway", "eyes_closed", "Standing, eyes closed"),
]
MEASURE_NAMES = [
    spec[0].replace(", left turn", ", left").replace(", right turn", ", right")
    for spec in MEASURES
]
MEASURE_KEYS = [spec[0] for spec in MEASURES]
COLORS = {
    "worn": "#25282b",
    "body": "#777e83",
    "routed": "#13619a",
    "flat": "#34393e",
    "pose2imu": "#ba503a",
    "vsmp": "#28764f",
}
MARKERS = {"worn": "s", "body": "o", "routed": "D", "flat": "|", "pose2imu": "^"}
TEXT = "#24292d"
LIGHT = "#edf1f4"


def save(figure, directory, name):
    figure.savefig(
        directory / (name + ".png"),
        dpi=240,
        bbox_inches="tight",
        pad_inches=0.06,
        facecolor="white",
    )
    plt.close(figure)


def cells(ax, width):
    ax.set_xticks(np.arange(width + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(MEASURES) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.1)
    ax.tick_params(axis="both", which="both", length=0)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(MEASURES)), MEASURE_NAMES)
    for spine in ax.spines.values():
        spine.set_visible(False)


def ablation(work, output):
    data = (
        pd.read_csv(work / "routing_ablation.csv")
        .query("scope == 'paired'")
        .set_index(["measure", "method"])
    )
    methods = [
        ("body", "Body\nalone"),
        ("tracks", "Track\ncorrection"),
        ("frozen", "Fixed\npose"),
        ("tilt", "Track\ntilt"),
        ("task_rule", "Task\nrule"),
        ("body_tilt", "Body\ntilt"),
    ]
    values = np.full((len(MEASURES), len(methods)), np.nan)
    for j, (method, _) in enumerate(methods):
        for i, measure in enumerate(MEASURE_KEYS):
            row = data.loc[measure, method]
            if row.people >= 10:
                values[i, j] = -row.icc_difference
    palette = LinearSegmentedColormap.from_list(
        "change", ["#b66143", "#f5f6f7", "#568eb5"]
    )
    palette.set_bad("#fafafa")
    fig, ax = plt.subplots(figsize=(8.0, 6.5), layout="constrained")
    image = ax.imshow(
        values,
        cmap=palette,
        norm=TwoSlopeNorm(vcenter=0.0, vmin=-0.55, vmax=0.55),
        aspect="auto",
    )
    cells(ax, len(methods))
    ax.set_xticks(range(len(methods)), [label for _, label in methods])
    for i, measure in enumerate(MEASURE_KEYS):
        for j, (method, _) in enumerate(methods):
            row = data.loc[measure, method]
            value = values[i, j]
            clear = row.icc_diff_lower > 0 or row.icc_diff_upper < 0
            label = (
                f"{value:+.2f}"
                if np.isfinite(value) and abs(value) >= 0.005
                else ("0.00" if np.isfinite(value) else "—")
            )
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=12,
                color=TEXT,
                fontweight="bold" if clear else "normal",
            )
    label = fig.colorbar(
        image,
        ax=ax,
        orientation="horizontal",
        shrink=0.69,
        pad=0.06,
        aspect=30,
        ticks=[-0.5, -0.25, 0, 0.25, 0.5],
    )
    label.set_label("Router ICC minus comparator ICC")
    save(fig, output, "routing_ablation")


def generator_features(work, output):
    data = (
        pd.read_csv(work / "generator_features.csv")
        .query("scope == 'common'")
        .set_index(["measure", "method"])
    )
    methods = [
        ("body", "Body alone"),
        ("routed", "Router"),
        ("pose2imu", "POSE2IMU\nCamera only"),
        ("vsmp", "VSMP-IMU\nCamera only"),
    ]
    values = np.full((len(MEASURES), len(methods)), np.nan)
    for i, measure in enumerate(MEASURE_KEYS):
        for j, (method, _) in enumerate(methods):
            values[i, j] = data.loc[measure, method].icc
    cmap = LinearSegmentedColormap.from_list("agreement", ["#f5f5f4", "#558db3"])
    cmap.set_bad("#f1f1f1")
    fig, ax = plt.subplots(figsize=(8.0, 7.25), layout="constrained")
    image = ax.imshow(values, cmap=cmap, norm=Normalize(0, 1, clip=True), aspect="auto")
    cells(ax, len(methods))
    ax.set_xticks(range(len(methods)), [label for _, label in methods])
    rownames = [
        f"{label}  ({int(data.loc[key, 'routed'].people)})"
        for key, label in zip(MEASURE_KEYS, MEASURE_NAMES)
    ]
    ax.set_yticks(range(len(MEASURES)), rownames)
    for i, measure in enumerate(MEASURE_KEYS):
        for j, (method, _) in enumerate(methods):
            row = data.loc[measure, method]
            value = values[i, j]
            label = (
                (f"{value:.2f}" if abs(value) >= 0.005 else "0.00")
                if np.isfinite(value)
                else "—"
            )
            ax.text(
                j, i - 0.12, label, ha="center", va="center", fontsize=13, color=TEXT
            )
            ax.text(
                j,
                i + 0.23,
                f"{int(row.available)}/{int(row.eligible)}",
                ha="center",
                va="center",
                fontsize=10.5,
                color="#414c53",
            )
    bar = fig.colorbar(
        image,
        ax=ax,
        orientation="horizontal",
        shrink=0.68,
        pad=0.06,
        aspect=30,
        ticks=[0, 0.25, 0.5, 0.75, 1],
    )
    bar.set_label("ICC(A,1) on common participants and clips")
    save(fig, output, "generator_feature_agreement")


def forest(ax, row, x, low, high, source, opened=False):
    ax.hlines(row, low, high, color=COLORS[source], linewidth=1.4)
    ax.plot(
        x,
        row,
        marker=MARKERS[source],
        color=COLORS[source],
        mfc="white" if opened else COLORS[source],
        mew=1.2,
        ms=5.7,
        linestyle="none",
    )


def waveforms(work, output):
    data = pd.read_csv(work / "waveform_benchmark.csv").set_index(
        ["scope", "signal", "task", "condition", "method"]
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.7), layout="constrained")
    for i, (scope, description) in enumerate(
        [
            ("expanded", "Expanded recordings"),
            ("generators", "Matched generator windows"),
        ]
    ):
        for j, (signal, unit) in enumerate(
            [("Accelerometer", "m/s²"), ("Gyroscope", "°/s")]
        ):
            ax = axes[i, j]
            methods = ["flat", "body", "routed"] + (["pose2imu"] if i else [])
            for k, (task, condition, _) in enumerate(TASKS):
                for off, method in zip(np.linspace(-0.27, 0.27, len(methods)), methods):
                    point = data.loc[scope, signal, task, condition, method]
                    forest(ax, k + off, point.rmse, point.lower, point.upper, method)
            ax.set_xscale("log")
            ax.set_yticks(
                range(len(TASKS)), [name for _, _, name in TASKS] if j == 0 else []
            )
            ax.set_ylim(len(TASKS) - 0.45, -0.55)
            ax.set_title(f"{description}\n{signal}", fontsize=15, loc="left", pad=7)
            ax.grid(axis="x", color=LIGHT)
            ax.set_axisbelow(True)
            ax.set_xlabel(f"RMSE ({unit})")
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[source],
            marker=MARKERS[source],
            linestyle="none",
            markersize=6,
            label=label,
        )
        for source, label in [
            ("flat", "Flat signal"),
            ("body", "Body alone"),
            ("routed", "Router"),
            ("pose2imu", "POSE2IMU, camera only"),
        ]
    ]
    fig.legend(
        handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=12
    )
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(
            output / "waveform_benchmark.pdf", bbox_inches="tight", pad_inches=0.06
        )
    save(fig, output, "waveform_benchmark")


def falls(work, output):
    data = pd.read_csv(work / "fall_history.csv").set_index(
        ["endpoint", "condition", "source", "direction"]
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(8.0, 5.3), sharex=True, layout="constrained"
    )
    for i, endpoint in enumerate((1, 2)):
        for j, (condition, name) in enumerate(
            [("eyes_open", "Eyes open"), ("eyes_closed", "Eyes closed")]
        ):
            ax = axes[i, j]
            first = data.loc[endpoint, condition, "worn", "within_source"]
            ax.set_title(
                f"{name} · {int(first.positive)}/{int(first.people)} with {'any fall' if endpoint == 1 else 'recurrent falls'}",
                fontsize=13,
                loc="left",
                pad=7,
            )
            ax.axvline(0.5, color="#7f8588", linewidth=0.9, dashes=(3, 3))
            for k, source in enumerate(("worn", "body", "routed")):
                row = data.loc[endpoint, condition, source, "within_source"]
                forest(
                    ax,
                    k - (0.12 if source != "worn" else 0),
                    row.auc,
                    row.lower,
                    row.upper,
                    source,
                )
                if source != "worn":
                    row = data.loc[endpoint, condition, source, "worn_to_source"]
                    forest(ax, k + 0.12, row.auc, row.lower, row.upper, source, True)
            ax.set_yticks(
                [0, 1, 2], ["Worn IMU", "Body alone", "Router"] if j == 0 else []
            )
            ax.set_ylim(2.55, -0.55)
            ax.set_xlim(0, 1)
            ax.set_xticks(np.linspace(0, 1, 5))
            ax.grid(axis="x", color=LIGHT, zorder=0)
            ax.set_axisbelow(True)
            if i == 1:
                ax.set_xlabel("ROC AUC")
    handles = [
        Line2D([], [], marker="o", color=TEXT, mfc=fill, linestyle="none", label=label)
        for fill, label in [
            (TEXT, "Train and test on the indicated source"),
            ("white", "Train on worn IMUs"),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=2,
        frameon=False,
        fontsize=11.5,
    )
    save(fig, output, "prior_year_fall_history")


def draw(work, output):
    findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 13,
            "axes.labelsize": 14,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    output.mkdir(parents=True, exist_ok=True)
    ablation(work, output)
    generator_features(work, output)
    waveforms(work, output)
    falls(work, output)
