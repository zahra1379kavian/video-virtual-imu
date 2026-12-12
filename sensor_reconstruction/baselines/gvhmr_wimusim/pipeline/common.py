"""Shared paths, provenance and small table writers."""

from study_paths import DATA_ROOT

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parents[3]
PROJECT = HERE.parent
DATA = DATA_ROOT
TASKS = ('walk', 'turn_360', 'sit_to_stand')
POSE_TASKS = dict(walk='walking', turn_360='360_turn', sit_to_stand='sit_to_stand')
TARGETS = ('gait_speed', 'cadence', 'stride_time_cv', 'turn_duration', 'turn_peak_angular_speed')
sys.path.insert(0, str(PROJECT / 'movement_features/main_code'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=json_value, allow_nan=False) + '\n')


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def number(value):
    if value is None or str(value).strip() in ('', 'NA', 'N/A', 'nan'):
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def fall_group(previous, future):
    previous, future = number(previous), number(future)
    if any(value is not None and value < 0 for value in (previous, future)):
        raise ValueError('Recorded fall counts must be nonnegative.')
    if previous is None:
        return 'Unclassified'
    return 'Healthy' if previous == 0 else 'Patients'


def subject_ids(values):
    return None if not values or values == ['all'] else sorted({f'Sub{int(str(value).removeprefix("Sub")):03d}' for value in values})


def code_manifest():
    folders = [HERE / 'Code/GVHMR_WIMUSim/pipeline', PROJECT / 'movement_features/main_code', PROJECT / 'preprocessing/imu']
    return {str(path.relative_to(PROJECT)): sha256(path) for folder in folders for path in sorted(folder.rglob('*.py'))}
