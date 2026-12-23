"""Collect only aggregate tables and report PNGs from a completed sway rerun."""

import argparse
from pathlib import Path
from shutil import copyfile

import pandas as pd

from paths import FIGURES, WORK
from bland_altman import participant_pairs
import followup as f
from study_paths import FIGURE_OUTPUT, WORK as STUDY_WORK

SELECTION = STUDY_WORK / "paper_selection_20261212"
ATLAS = FIGURE_OUTPUT / "agreement_atlas"
METRICS = FIGURE_OUTPUT / "agreement_metrics"
ROUTES = FIGURE_OUTPUT / "waveform_router_choices"
FOLLOWUP = FIGURE_OUTPUT / "paper_followup"


def generator_table():
    """Use common clips within each panel of the matched generator comparison."""
    clips = pd.read_csv(f.WORK / "generator_clip_features.csv")
    panels = []
    for panel, methods in [
        ("A", ["body", "routed", "vsmp", "pose2imu"]),
        ("B", ["body", "routed", "vsmp"]),
    ]:
        scores = f.named_metrics(clips, methods, "common")
        counts = clips.dropna(subset=["worn", *methods]).groupby("measure").clip_id.nunique()
        scores = scores[scores.measure.isin(counts.index)]
        if panels:
            scores = scores[~scores.measure.isin(panels[0].measure)]
        panels.append(scores.assign(panel=panel, clips=scores.measure.map(counts)))
    return pd.concat(panels, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    figures = args.destination / "figures"
    tables = args.destination / "tables"
    for directory in (figures, tables):
        directory.mkdir(parents=True, exist_ok=True)
    for name, source in {
        "method_overview": FIGURE_OUTPUT / "method_overview.png",
        "icc_body_model": ATLAS / "icc_body_model.png",
        "icc_router_change": ATLAS / "icc_router_change.png",
        "pearson_body_model": METRICS / "pearson_body_model.png",
        "pearson_router_change": METRICS / "pearson_router_change.png",
        "router_choices_by_task_and_movement": ROUTES / "figS_router_choices.png",
        "lumbar_spectrum": FIGURES / "lumbar_spectrum.png",
        "controlled_sway": FIGURES / "controlled_sway.png",
        "sway_direction": FIGURES / "sway_direction.png",
        "sway_bland_altman": FIGURES / "fig_sway_bland_altman.png",
        "signal_rmse_by_task": FOLLOWUP / "waveform_benchmark.png",
    }.items():
        copyfile(source, figures / (name + ".png"))
    for name, source in {
        "icc_router_change_by_feature": ATLAS / "router_change_features.csv",
        "pearson_router_change_by_feature": METRICS / "pearson_router_change_features.csv",
        "route_shares_by_task": ROUTES / "router_choice_shares.csv",
        "route_choices_by_movement": ROUTES / "router_outcomes_by_body_motion.csv",
        "route_outcomes_by_signal_and_movement": ROUTES / "router_outcomes_by_body_motion_per_signal.csv",
        "reconstruction_selection": SELECTION / "selection.csv",
        "sway_differences": SELECTION / "sway_differences.csv",
        "standing_calibration": WORK / "standing/standing_calibration.csv",
        "standing_calibration_intervals": WORK / "standing/paired_intervals.csv",
        "site_gains": WORK / "standing/gains.csv",
        "tracker_comparison": WORK / "tracker_comparison.csv",
        "lumbar_sway_agreement": FIGURES / "lumbar_sway_agreement.csv",
        "signal_rmse_by_task": f.WORK / "waveform_benchmark.csv",
        "standing_fall_history": f.WORK / "fall_history.csv",
    }.items():
        copyfile(source, tables / (name + ".csv"))
    generator_table().to_csv(tables / "generator_feature_agreement.csv", index=False)
    pd.read_json(WORK / "controlled.json").to_csv(tables / "controlled_sway.csv", index=False)
    pairs = participant_pairs()
    bias = pairs.tilt - pairs.worn
    pairs.assign(bias=bias, mae=bias.abs()).groupby(level=["feature", "condition"]).mean().to_csv(
        tables / "lumbar_sway_means.csv"
    )


if __name__ == "__main__":
    main()
