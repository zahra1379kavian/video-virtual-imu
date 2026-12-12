"""Shared paths, loaders, statistics and figure style for the supplement analyses (steps 1-8).

Every analysis reads the frozen main run (main_clock_checked_20261027) and never writes into it.
Feature re-extraction always uses the frozen extractor copy (frozen_project_v3) that produced the
saved comparisons; `check_reproduction` in step 2 confirms it reproduces the saved real features.
"""
from study_paths import DATA_ROOT, STUDY_STORE

from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
MAIN = (STUDY_STORE / 'outputs/main_clock_checked_20261027')
PILOT = (STUDY_STORE / 'outputs/pilot_clock_checked_20261027')
FROZEN = MAIN / 'frozen_project_v3'
OUT = HERE.parents[1] / 'Results/camera_reconstructability/analyses'
DATA = (DATA_ROOT / 'preprocessed')
CLINICAL = DATA / 'Demographic_files/csv_files/clinical_combined.csv'
LABELS = PROJECT / 'classification_predictio_task/tabpfn_3_5/data/labels.csv'
CATALOG = PROJECT / 'classification_predictio_task/tabpfn_3_5/data/feature_catalog.csv'
MATRIX = PROJECT / 'classification_predictio_task/tabpfn_3_5/data/subject_features.csv'
PILOTS = ['Sub029', 'Sub030', 'Sub032', 'Sub033', 'Sub036']

FEATURE_KEYS = ['task', 'condition', 'feature', 'measure', 'side', 'axis', 'unit']
TASKS = [('walk', '6min'), ('turn_360', '1x'), ('sit_to_stand', '5x'), ('tug', '3m_walkway'), ('sway', 'eyes_open'), ('sway', 'eyes_closed')]
TASK_LABEL = {('walk', '6min'): 'Walking', ('turn_360', '1x'): '360° turn', ('sit_to_stand', '5x'): 'Sit-to-stand',
              ('tug', '3m_walkway'): 'TUG', ('sway', 'eyes_open'): 'Standing, eyes open', ('sway', 'eyes_closed'): 'Standing, eyes closed'}
SENSORS = {'6306': 'Left Upper Leg', '6307': 'Right Upper Leg', '6360': 'Lumbar', '7445': 'Right Hand', '7449': 'Left Hand',
           '7450': 'Left Lower Leg', '7452': 'Right Foot', '7457': 'Left Upper Arm', '7461': 'Right Upper Arm',
           '7464': 'Right Lower Leg', '7467': 'Right Wrist', '7468': 'Left Wrist', '7469': 'Left Foot', '7490': 'Sternum',
           '7507': 'Forehead'}
SITE_ID = {v: k for k, v in SENSORS.items()}

# Features the extractor reports without a `sensors` tag; tags follow the extractor's own inputs
# (temporal gait events: shanks + feet; spatial gait: feet; transfers: lumbar + thighs; TUG phases: lumbar, thighs, shanks).
UNTAGGED_SENSORS = [
    (r'^(double_support|stance|step|stride_time|swing)', '7450;7464;7469;7452'),
    (r'^(gait_speed|stride_length|walk_distance)', '7469;7452'),
    (r'^(five_rise|relative_sit_to_stand|sit_to_stand_)', '6360;6306;6307'),
    (r'^tug_', '6360;6306;6307;7450;7464'),
    (r'lumbar|regularity|harmonic_ratio|gait_acceleration_rms|^partial_turn|^sway_', '6360'),
]


def task_key(clip_task):
    """Clip folder task token -> (task, condition)."""
    return {'walk': ('walk', '6min'), 'turn_360': ('turn_360', '1x'), 'sit_to_stand': ('sit_to_stand', '5x'),
            'tug': ('tug', '3m_walkway'), 'sway_eyes_open': ('sway', 'eyes_open'), 'sway_eyes_closed': ('sway', 'eyes_closed')}[clip_task]


CLIP_PATTERN = re.compile(r'(Sub\d+)_(ch\d)_([a-z_0-9]+?)_([0-9.]+)_([0-9.]+)$')


def clip_table(root=MAIN):
    """All clips with a completed comparison, one row per clip."""
    rows = []
    for folder in sorted(root.glob('Sub*_ch*')):
        if folder.suffix == '.json' or not folder.is_dir():
            continue
        match = CLIP_PATTERN.match(folder.name)
        if not match or not (folder / 'comparison/feature_comparison.csv').is_file():
            continue
        subject, camera, token, start, end = match.groups()
        task, condition = task_key(token)
        rows.append(dict(subject=subject, camera=camera, task=task, condition=condition, token=token,
                         start_s=float(start), end_s=float(end), folder=str(folder)))
    return pd.DataFrame(rows)


def frozen_extractor():
    """Import the frozen extractor exactly as compare_pilot used it (gvhmr environment)."""
    if str(FROZEN) not in sys.path:
        sys.path.insert(0, str(FROZEN))
    from sensor_reconstruction.compare_pilot import extract_features, crop_video
    from extract_imu_features import load_trial
    import extract_imu_features
    if Path(extract_imu_features.__file__).resolve().parents[2] != FROZEN.resolve():
        raise RuntimeError('Extractor did not import from the frozen project copy')
    return extract_features, crop_video, load_trial


def load_pair(folder):
    """Real and simulated trials cropped to the identical paired interval used by the saved comparison."""
    extract_features, crop_video, load_trial = frozen_extractor()
    folder = Path(folder)
    clip = json.loads((folder / 'clip.json').read_text())
    real, sim = load_trial(clip['aligned']), load_trial(folder / 'simulation/simulated_imu.h5')
    times = sim['video_t'][sim['valid']]
    start, end = float(times[0]), float(times[-1])
    return crop_video(real, start, end), crop_video(sim, start, end), clip


def labels():
    lab = pd.read_csv(LABELS).set_index('subject')
    lab['prior'] = (lab.previous_count > 0).astype(float)
    lab['recurrent'] = ((lab.previous_count + lab.future_count) >= 2).astype(float).where(lab.future_count.notna())
    lab['future'] = (lab.future_count > 0).astype(float).where(lab.future_count.notna())
    lab['two_year_count'] = (lab.previous_count + lab.future_count).where(lab.future_count.notna())
    return lab


CLINICAL_LOCAL = PROJECT / 'tmp/clinical_reconciliation_stage/clinical_combined.csv'


def clinical():
    """Reconciled clinical table; the staged local copy is used when the TeamShare mount is not readable."""
    try:
        return pd.read_csv(CLINICAL).set_index('subject')
    except (PermissionError, FileNotFoundError, OSError):
        return pd.read_csv(CLINICAL_LOCAL).set_index('subject')


def is_feature(name):
    """Exclude inventory placeholders, review-dependent rows and offset/vendor diagnostics."""
    name = str(name)
    return not ('_unavailable' in name or 'reviewed_trials' in name or name.startswith('sway_diagnostic_'))


def sensor_tag(feature, tag):
    tag = '' if tag is None or (isinstance(tag, float) and np.isnan(tag)) or str(tag) in ('nan', 'None') else str(tag)
    if tag:
        return tag
    for pattern, sensors in UNTAGGED_SENSORS:
        if re.match(pattern, str(feature)):
            return sensors
    return ''


# ----------------------------------------------------------------------------- statistics

def icc_a1(a, b):
    """Two-way random, absolute agreement, single measurement ICC(A,1) (McGraw and Wong 1996)."""
    Y = np.column_stack([a, b]).astype(float)
    n, k = Y.shape
    if n < 3:
        return np.nan
    grand = Y.mean()
    msr = k * ((Y.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((Y.mean(0) - grand) ** 2).sum() / (k - 1)
    mse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + grand) ** 2).sum() / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den > 0 else np.nan


def icc_a1_batch(A, B):
    """ICC(A,1) for many resamples at once: A, B shape (draws, n)."""
    n = A.shape[1]
    grand = (A.mean(1) + B.mean(1)) / 2
    rows = (A + B) / 2
    msr = 2 * ((rows - grand[:, None]) ** 2).sum(1) / (n - 1)
    msc = n * ((A.mean(1) - grand) ** 2 + (B.mean(1) - grand) ** 2)
    resid = (A - rows - A.mean(1, keepdims=True) + grand[:, None]) ** 2 + (B - rows - B.mean(1, keepdims=True) + grand[:, None]) ** 2
    mse = resid.sum(1) / (n - 1)
    den = msr + mse + 2 * (msc - mse) / n
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (msr - mse) / den, np.nan)


def icc_ci(a, b, draws=2000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(draws, len(a)))
    values = icc_a1_batch(a[idx], b[idx])
    values = values[np.isfinite(values)]
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))) if len(values) > 100 else (np.nan, np.nan)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s)
    keep = np.isfinite(s) & np.isfinite(y)
    y, s = y[keep], s[keep]
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def bootstrap_auc(y, s, draws=2000, seed=0):
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            out.append(auc(y[i], s[i]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def paired_bootstrap_delta(y, s1, s2, draws=2000, seed=0):
    """AUC(s1) - AUC(s2) with the same resampled subjects in both."""
    y, s1, s2 = map(np.asarray, (y, s1, s2))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            out.append(auc(y[i], s1[i]) - auc(y[i], s2[i]))
    out = np.array(out)
    return float(auc(y, s1) - auc(y, s2)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), float((out <= 0).mean())


# ----------------------------------------------------------------------------- figures

ACCENT, BLUE = '#eb6834', '#2a78d6'
BLUE_MID, BLUE_LIGHT, BLUE_PALE = '#5598e7', '#9ec5f4', '#cde2fb'
AQUA = '#1baf7a'
RAMP = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6', '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b']
INK, INK2, MUTED, GRID, BASELINE, NEUTRAL, WHITE = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#f0efec', '#ffffff'


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.findfont('Times New Roman', fallback_to_default=False)
    plt.rcParams.update({
        'font.family': 'Times New Roman', 'font.size': 11, 'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlecolor': INK,
        'axes.labelsize': 11, 'axes.labelcolor': INK2, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
        'xtick.color': INK2, 'ytick.color': INK2, 'legend.fontsize': 10, 'legend.frameon': False,
        'axes.edgecolor': BASELINE, 'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': False, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
        'figure.facecolor': WHITE, 'axes.facecolor': WHITE, 'savefig.facecolor': WHITE,
        'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'mathtext.fontset': 'stix',
    })
    return plt


def save(fig, stem):
    stem = Path(stem)
    target = HERE.parents[1] / 'Results/camera_reconstructability/figures/by_analysis' / stem.relative_to(OUT) if OUT in stem.parents else stem
    target = target.with_suffix('.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300, bbox_inches='tight', pad_inches=0.04)


def write_json(path, value):
    def default(v):
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            return None if not np.isfinite(v) else float(v)
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=1, default=default) + '\n')


def paired_matrices(min_subjects=0):
    """Participant x feature matrices of real and virtual values (mean over clips) from the saved comparisons.

    Keys are task|condition|feature|measure|side|axis|unit. Each source keeps every value it has, so a
    feature detected only in the real or only in the virtual signal stays missing on the other side.
    """
    f = pd.read_csv(MAIN / 'report/features_by_clip.csv', low_memory=False)
    f = f[f.feature.map(is_feature) & ~f.feature.str.contains('observed_continuous_standing_duration') & ~f.subject.isin(PILOTS)].copy()
    for col in ['measure', 'side', 'axis', 'unit']:
        f[col] = f[col].fillna('').astype(str)
    f['key'] = f[FEATURE_KEYS].astype(str).agg('|'.join, axis=1)
    out = []
    for col in ('real', 'simulated'):
        v = f.assign(value=pd.to_numeric(f[col], errors='coerce')).dropna(subset=['value'])
        out.append(v.groupby(['subject', 'key']).value.mean().unstack('key'))
    keys = out[0].columns.union(out[1].columns)
    subjects = out[0].index.union(out[1].index)
    R, V = (m.reindex(index=subjects, columns=keys) for m in out)
    if min_subjects:
        keep = (R.notna().sum() >= min_subjects) & (V.notna().sum() >= min_subjects)
        R, V = R.loc[:, keep], V.loc[:, keep]
    return R, V


def key_parts(key):
    return dict(zip(FEATURE_KEYS, key.split('|')))
