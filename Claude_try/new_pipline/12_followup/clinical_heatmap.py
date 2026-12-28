"""Participant-level correlations for the revised model and the GVHMR baseline.

From the repository root, run
    source Claude_try/new_pipline/env.sh
    "$py" 12_followup/clinical_heatmap.py

Each method produces evaluation and full-cohort PNGs in new_pipline/figures.
Only feature definitions come from the agreement panel. A valid virtual measurement
does not require a matching worn measurement or a prediction from any other model.
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import score
import strides_score
import vimu

HERE = Path(__file__).resolve().parent
CLINICAL = Path(
    "/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/Zahra-Thesis-Data/"
    "fall_datasets/preprocessed/Demographic_files/csv_files/clinical_combined.csv"
)
METHODS = {
    "htd_quiet_dn": ("HTD-Refine + quiet stance", "clinical_heatmap"),
    "gv": ("GVHMR + WIMUSim", "clinical_heatmap_gvhmr"),
}
MEASURES = {
    "cfs": "Frailty\n(CFS)",
    "fried": "Frailty\n(Fried)",
    "gait_speed": "Clinic\ngait speed",
    "grip": "Grip\nstrength",
    "muscle_cm": "Muscle\nthickness",
    "medications_count": "Medication\ncount",
    "falls": "Total\nfalls",
    "injurious_falls": "Injurious\nfalls",
}
POOLED = "stride_time_sd_pooled"
TURN = {
    "turn_mean_angular_speed": "Mean turning speed",
    "turn_peak_angular_speed": "Peak turning speed",
    "turn_step_count": "Steps per turn",
}
SWAY = {
    "sway_acceleration_rms_AP": "RMS acceleration, AP",
    "sway_acceleration_rms_ML": "RMS acceleration, ML",
    "sway_acceleration_rms_horizontal": "RMS accel., horizontal",
    "sway_acceleration_range_AP": "Acceleration range, AP",
    "sway_acceleration_range_ML": "Acceleration range, ML",
    "sway_acceleration_path_length": "Path length",
    "sway_acceleration_ellipse_95_area": "95% ellipse area",
    "sway_centroidal_frequency_AP": "Centroid frequency, AP",
    "sway_centroidal_frequency_ML": "Centroid frequency, ML",
    "sway_extended_lumbar_acceleration_duration_normalized_jerk_cost": "Normalized jerk cost",
}
TASKS = {
    "walking": ("Walking", {
        "gait_speed": "Gait speed",
        "cadence": "Cadence",
        "stride_length": "Stride length",
        "double_support_percent": "Double support (%)",
        "step_time": "Step time",
        "stride_time": "Stride time",
        "step_time_cv": "Step time CV",
        "stride_time_cv": "Stride time CV",
        "step_time_sd": "Step time SD",
        "stride_time_sd": "Stride time SD, per clip",
        POOLED: "Stride time SD, pooled",
        "gait_acceleration_rms": "RMS acceleration",
        "harmonic_ratio": "Harmonic ratio",
    }),
    "tug": ("Timed Up and Go", {
        "tug_chair_rise_duration": "Chair rise time",
        "tug_outward_walk_duration": "Outward walk time",
        "tug_180_turn_duration": "180° turn time",
        "tug_return_walk_duration": "Return walk time",
        **TURN,
    }),
    "turn_360": ("360° turn", {"turn_duration": "Turn time", **TURN}),
    "sit_to_stand": ("Chair rise", {
        "five_rise_duration": "Five-rise time",
        "rising_duration": "Rising time",
        "lowering_duration": "Lowering time",
        "sit_to_stand_peak_vertical_velocity": "Peak vertical velocity",
        "rising_peak_trunk_angular_speed": "Peak trunk angular speed",
    }),
    "sway_eyes_open": ("Standing, eyes open", SWAY),
    "sway_eyes_closed": ("Standing, eyes closed", SWAY),
}


def inputs(clinical_path, method="htd_quiet_dn"):
    """One median per person and exact study key, before any clinical comparisons."""
    keys = pd.read_csv(HERE / "all_entries_keys.csv", dtype=str, keep_default_na=False,
                       usecols=[*score.K, "group", "method"])
    keys = keys.loc[keys.method.eq(method), ["group", *score.K]]
    parts = ["group", "feature", "side", "axis"]
    if keys.duplicated(parts).any():
        raise ValueError("Multiple study keys map to the same feature, side and axis")
    # Only the revised model replaces clips where the quiet-stance gate opened.
    clips = score.table(method)
    catalog = vimu.catalog()[["clip_id", "subject", "task", "condition", "cohort"]]
    matched = clips.merge(catalog, on=["clip_id", "subject", "task", "condition"],
                          how="left", validate="many_to_one")
    if matched.cohort.isna().any() or matched.duplicated(["clip_id", *score.K]).any():
        raise ValueError("Unmatched clip or duplicate feature in the virtual IMU data")
    cohort = matched[["subject", "cohort"]].drop_duplicates().set_index("subject", verify_integrity=True).cohort
    raw = matched.merge(keys, on=score.K, validate="many_to_one")
    medians = raw.groupby([*parts, "subject"]).value.median().unstack("subject")
    if len(medians) != len(keys):
        raise ValueError(f"Missing virtual IMU keys for {method}")

    # Quiet stance changes trunk acceleration only. Use the underlying model's shank gyroscopes.
    source = score.BASE.get(method, method) + "_peaks"
    peaks = strides_score.load(source)
    if not peaks.source.eq(source).all():
        raise ValueError(f"Unexpected stride source for {method}")
    walk = matched.loc[matched.task.eq("walk"), ["clip_id", "subject"]].drop_duplicates()
    peak_clips = peaks[["clip_id", "subject"]].drop_duplicates()
    if not peak_clips.merge(walk, how="outer", indicator=True)._merge.eq("both").all():
        raise ValueError("Stride intervals do not match the virtual walking clips")
    durations = peaks.loc[peaks.feature.eq("stride_time")]
    sides = strides_score.trimmed(durations, strides_score.MIN_STRIDES)[["left", "right"]]

    scores = pd.read_csv(clinical_path, usecols=["subject", *MEASURES]).set_index("subject", verify_integrity=True)
    scores = scores[list(MEASURES)].apply(pd.to_numeric).replace([np.inf, -np.inf], np.nan)
    people = cohort.index.intersection(scores.index).sort_values()
    print(f"{method} matched {len(people)} of {len(scores)} clinical records and {len(cohort)} virtual IMU participants")
    return medians, sides, scores.loc[people], cohort.loc[people]


def correlations(medians, sides, scores):
    """Average per-key Spearman coefficients as in 11_evaluation/clinical.py.

    The extra stride estimate follows strides_score.agreement instead. Combine
    left and right ranks within the cohort after requiring both trimmed SDs.
    """
    x = medians.reindex(columns=scores.index).copy()
    x.loc[("walking", POOLED, "", ""), :] = strides_score.composite(sides.reindex(scores.index))
    counts = x.notna().astype(int) @ scores.notna().astype(int)
    by_key = pd.DataFrame({
        field: x.T.corrwith(values, method="spearman")
        for field, values in scores.items()
    }).where(counts >= 10)
    # Do not let an unavailable side silently change an entry's definition.
    groups = ["group", "feature"]
    rho = by_key.groupby(level=groups).mean().mask(by_key.isna().groupby(level=groups).any())
    n = counts.groupby(level=groups)
    bounds = pd.DataFrame({"low": n.min().min(axis=1), "high": n.max().max(axis=1)})
    expected = {(group, f) for group, (_, labels) in TASKS.items() for f in labels}
    if set(rho.index) != expected:
        raise ValueError("Heatmap labels and model features disagree")
    return rho, bounds


INK, MUTED = "#172f41", "#465d6c"
WIDTH, HEIGHT = 697, 560
CMAP = mpl.colors.LinearSegmentedColormap.from_list("clinical", [
    "#852e0b", "#bd4919", "#ee925a", "#f8d2b4", "#f6f8f9",
    "#b9e1da", "#62b7aa", "#00776d", "#00463f",
], N=513)


def draw_panel(ax, groups, rho, bounds):
    """Layout in points, with the same header and overall height on both sides."""
    tag, start, step = 25, 225, 59
    total = sum(len(TASKS[g][1]) for g in groups)
    row = (HEIGHT - 12) / total
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, -36))
    ax.axis("off")

    def label(x, y, value, size=13, color=INK, **kw):
        ax.text(x, y, value, va="center", fontsize=size, color=color, **kw)

    label(tag + 7, -17, "Virtual IMU feature", 15, weight="bold")
    label(start - 22, -17, "n", 15, ha="center", style="italic")
    for j, title in enumerate(MEASURES.values()):
        label(start + (j + .5) * step, -17, title, 12.4, ha="center", weight="bold", linespacing=1.0)
    y = 0
    for group in groups:
        name, labels = TASKS[group]
        height = row * len(labels)
        ax.add_patch(Rectangle((0, y), tag, height, fc="#e7eef1", ec="none"))
        label(tag / 2, y + height / 2, name, 14, ha="center", rotation=90, weight="bold")
        ax.hlines([y, y + height], tag, start, lw=.65, color="#bbcad2")
        for feature, title in labels.items():
            key = (group, feature)
            center = y + row / 2
            low, high = bounds.loc[key]
            count = str(low) if low == high else f"{low}–{high}"
            label(tag + 7, center, title)
            label(start - 22, center, count, 12, MUTED, ha="center")
            for j, r in enumerate(rho.loc[key]):
                color = CMAP((1 + r) / 2) if np.isfinite(r) else "#e7e7e7"
                left = start + step * j
                ax.add_patch(Rectangle((left, y), step, row, fc=color, ec="white", lw=.75))
                value = f"{r:.2f}".replace("-0.00", "0.00").replace("-", "−") if np.isfinite(r) else "—"
                text_color = "white" if abs(r) >= .70 else ("black" if abs(r) >= .55 else INK)
                label(left + step / 2, center, value, 13, text_color, ha="center")
            y += row
        y += 6


def heatmap(rho, bounds, cohort, injury_count, path):
    w, h = 2 * WIDTH + 42, HEIGHT + 115
    fig = plt.figure(figsize=(w / 72, h / 72), facecolor="white")
    fig.text(10 / w, 1 - 24 / h, "Virtual IMU features and clinical measures", fontsize=23,
             weight="bold", va="center", color=INK)
    fig.text(.53, 1 - 24 / h, cohort, ha="center", va="center", color=MUTED, fontsize=17)
    fig.text(1 - 295 / w, 1 - 24 / h, "Spearman ρ", ha="right", va="center", color=INK, fontsize=16)
    scale = fig.add_axes([1 - 280 / w, 1 - 21 / h, 255 / w, 10 / h])
    scale.imshow(np.linspace(-1, 1, 513)[None, :], cmap=CMAP, aspect="auto", extent=(-1, 1, 0, 1))
    scale.set(xticks=[-1, -.5, 0, .5, 1], xticklabels=["−1", "−0.5", "0", "0.5", "1"], yticks=[])
    scale.tick_params(length=0, pad=2, labelsize=12, colors=MUTED)
    scale.set_frame_on(False)
    for x, tasks in [(10, list(TASKS)[:3]), (w / 2 + 11, list(TASKS)[3:])]:
        ax = fig.add_axes([x / w, 31 / h, WIDTH / w, (HEIGHT + 36) / h])
        draw_panel(ax, tasks, rho, bounds)
    fig.text(10 / w, 14 / h,
             "We averaged correlations across sides and axes. Each n counts participants per estimate. "
             "Pooled stride time SD combines both legs.", va="center", color=MUTED, fontsize=13)
    fig.text(1 - 10 / w, 14 / h,
             f"Fall counts cover the previous year. Only {injury_count} participants reported an injurious fall.",
             ha="right", va="center", color=MUTED, fontsize=13)
    fig.savefig(path, dpi=240)
    plt.close(fig)
    print(f"{path}   {rho.size} cells, {rho.isna().sum().sum()} unavailable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical", type=Path, default=CLINICAL)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "figures")
    args = parser.parse_args()
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    mpl.rcParams.update({"font.family": "Times New Roman"})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for method, (label, stem) in METHODS.items():
        medians, sides, clinical, cohort = inputs(args.clinical, method)
        for suffix, people, title in [
            ("", clinical.loc[cohort.eq("evaluation")], "Evaluation cohort"),
            ("_all", clinical, "Full cohort"),
        ]:
            rho, bounds = correlations(medians, sides, people)
            heading = f"{label}   ·   {title} (n = {len(people)})"
            heatmap(rho, bounds, heading, people.injurious_falls.gt(0).sum(),
                    args.output_dir / f"{stem}{suffix}.png")


if __name__ == "__main__":
    main()
