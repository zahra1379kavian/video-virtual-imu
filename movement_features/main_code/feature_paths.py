"""Shared input and output locations for movement feature extraction."""

from study_paths import DATA_ROOT

from pathlib import Path


DEFAULT_DATA = (DATA_ROOT / 'preprocessed')
OUTPUT_ROOT = (DATA_ROOT / 'Extracted_features')
PAIRED_OUTPUT = OUTPUT_ROOT / 'all_subjects'
ARCHIVE_OUTPUT = OUTPUT_ROOT / 'archive'
VIDEO_OUTPUT = OUTPUT_ROOT / 'video'
IMU_OUTPUT = OUTPUT_ROOT / 'imu'
D3DP_OUTPUT = OUTPUT_ROOT / 'd3dp'
