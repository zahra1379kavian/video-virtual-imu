"""Paths to local work products, restricted study artifacts and model assets."""

import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent


def configured_path(variable, default):
    return Path(os.environ.get(variable, default)).expanduser().resolve()


WORK = configured_path("VIRTUAL_IMU_WORK", REPOSITORY / "work")
STUDY_STORE = configured_path("VIRTUAL_IMU_STUDY_STORE", REPOSITORY / "data")
DATA_ROOT = configured_path("VIRTUAL_IMU_DATA_ROOT", STUDY_STORE / "fall_datasets")
PAPER_OUTPUT = configured_path("VIRTUAL_IMU_PAPER_OUTPUT", WORK / "paper_alltracker")
FIGURE_OUTPUT = configured_path("VIRTUAL_IMU_FIGURE_OUTPUT", WORK / "figures")
TRACKING_CACHE = configured_path("VIRTUAL_IMU_TRACKING_CACHE", WORK / "tracking")
FUSION_CACHE = configured_path("VIRTUAL_IMU_FUSION_CACHE", WORK / "fusion")
FUSION_ARCHIVE = configured_path(
    "VIRTUAL_IMU_FUSION_ARCHIVE", STUDY_STORE / "tracking_archive"
)
BASELINE_ARCHIVE = configured_path(
    "VIRTUAL_IMU_BASELINE_ARCHIVE", STUDY_STORE / "baseline_archive"
)
BASELINE_RESULTS = configured_path("VIRTUAL_IMU_BASELINE_RESULTS", WORK / "baselines")
REPORT_RESULTS = configured_path(
    "VIRTUAL_IMU_REPORT_RESULTS", FIGURE_OUTPUT / "paper_alltracker"
)
FALL_LABELS = configured_path(
    "VIRTUAL_IMU_FALL_LABELS", STUDY_STORE / "prior_year_falls.csv"
)
