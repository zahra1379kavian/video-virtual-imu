"""Paths for baseline runs and the frozen reference pipeline."""
from study_paths import STUDY_STORE

from pathlib import Path
import json
from study_paths import BASELINE_RESULTS
import sys

HERE = Path(__file__).resolve().parent            # .../VSMP_IMU/route_comparison
ROOT = HERE.parents[1] / 'baselines/vsmp_imu'
PROJECT = ROOT.parents[2]
STORAGE = STUDY_STORE
MAIN = STORAGE / 'outputs/main_clock_checked_20261027'       # evaluation run (34 participants, 237 clips)
PILOT = STORAGE / 'outputs/pilot_clock_checked_20261027'     # development run (5 participants, 40 clips)
FROZEN = MAIN / 'frozen_project_v3'
ROUTES = STORAGE / 'outputs/routes_20261110'                 # heavy per-clip outputs (linked as VSMP_IMU/outputs)
RESULTS = BASELINE_RESULTS / 'analysis'  # small tables
FIGURES = BASELINE_RESULTS / 'figures'
FIGURE_NAMES = dict(feature_agreement='primary_feature_icc_by_route', error_vs_r0='feature_error_relative_to_GVHMR_baseline', all_features='all_feature_icc_by_task', person_share='person_vs_seed_variance_share', signal_agreement='imu_signal_agreement_by_route', signal_strength='imu_signal_strength_by_route', classification='prior_fall_classification_auc')


def figure(scope, kind):
    return FIGURES / f'{scope}_{FIGURE_NAMES[kind]}'
UPSTREAM = STORAGE / 'upstream'
HF_HOME = STORAGE / 'hf_home'
ENVS = STORAGE / 'envs'
PY_EXTRACT = ENVS / 'gvhmr/bin/python'                       # extractor environment (unchanged)

DEV_SUBJECTS = ['Sub029', 'Sub030', 'Sub032', 'Sub033', 'Sub036']
SEEDS = [20261110, 20261111, 20261112, 20261113, 20261114]   # five fixed seeds per piece or window
CLASSIFIER_SEED = 20261027                                   # frozen classifier / fold seed
A_MAX_PIECE_S = 12.0                                         # HY-Motion training length
B_WINDOW_S, B_HOP_S = 5.0, 2.5                               # POSE2IMU upstream defaults
CROSSFADE_S = 0.5
NATIVE_RATE_HZ = 128.0

TASKS = [('walk', '6min'), ('turn_360', '1x'), ('sit_to_stand', '5x'), ('tug', '3m_walkway'),
         ('sway', 'eyes_open'), ('sway', 'eyes_closed')]
TASK_LABEL = {('walk', '6min'): 'Walk', ('turn_360', '1x'): '360° turn', ('sit_to_stand', '5x'): 'Chair rise (5×)',
              ('tug', '3m_walkway'): 'TUG (partial views)', ('sway', 'eyes_open'): 'Sway, eyes open',
              ('sway', 'eyes_closed'): 'Sway, eyes closed'}

# Sensor id -> body location (identical to the recorded files and to R0's SENSORS table).
SENSOR_SITES = {'6306': 'Left Upper Leg', '6307': 'Right Upper Leg', '6360': 'Lumbar', '7445': 'Right Hand',
                '7449': 'Left Hand', '7450': 'Left Lower Leg', '7452': 'Right Foot', '7457': 'Left Upper Arm',
                '7461': 'Right Upper Arm', '7464': 'Right Lower Leg', '7467': 'Right Wrist', '7468': 'Left Wrist',
                '7469': 'Left Foot', '7490': 'Sternum', '7507': 'Forehead'}


def scope_root(scope):
    return {'dev': PILOT, 'eval': MAIN}[scope]


def use_frozen_project():
    """Make `reconstruct_sensors_by_camera.*` and the extractor import from the frozen copy."""
    frozen = str(FROZEN)
    if frozen not in sys.path:
        sys.path.insert(0, frozen)
    import reconstruct_sensors_by_camera
    if Path(reconstruct_sensors_by_camera.__file__).resolve().parents[1] != FROZEN.resolve():
        raise RuntimeError('reconstruct_sensors_by_camera did not import from frozen_project_v3')
    from reconstruct_sensors_by_camera import common  # noqa: F401  (adds the frozen extractor to sys.path)
    import extract_imu_features
    if Path(extract_imu_features.__file__).resolve().parents[2] != FROZEN.resolve():
        raise RuntimeError('The feature extractor did not import from frozen_project_v3')


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    import numpy as np

    def default(v):
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v) if np.isfinite(v) else None
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v).__name__)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=1, default=default) + '\n')
    temporary.replace(path)
