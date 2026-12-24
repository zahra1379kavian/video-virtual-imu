"""Shared loaders and waveform metrics for the Claude_try experiments.

Conventions follow the report so numbers stay comparable:
  * signals are compared on the worn sensor's 128 Hz samples, filtered to 0.1-6 Hz
    (order-2 zero-phase Butterworth band-pass, which also removes the mean);
  * the virtual sensor's axes are aligned to the worn axes with a proper rotation fitted on
    one half of the clip and applied to the other half (norm preserving, no rescaling);
  * a clip-site-signal needs at least 2.5 s of valid paired samples.

Added here: correlation and amplitude are always reported next to RMSE, per frequency band,
because squared error alone rewards shrinking the signal.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

PRIVATE = Path(os.environ.get("CLAUDE_TRY_PRIVATE", Path(__file__).resolve().parents[1] / "private"))
CACHE = PRIVATE / "cache"
SITES = ["6360", "7490", "7507", "6306", "6307", "7450", "7464", "7469", "7452",
         "7457", "7461", "7468", "7467", "7449", "7445"]
NAMES = ["lumbar", "sternum", "forehead", "thigh_L", "thigh_R", "shank_L", "shank_R",
         "foot_L", "foot_R", "upperarm_L", "upperarm_R", "wrist_L", "wrist_R",
         "hand_L", "hand_R"]
GROUP = ["trunk", "trunk", "trunk", "leg", "leg", "leg", "leg", "foot", "foot",
         "arm", "arm", "arm", "arm", "arm", "arm"]
SIGNALS = {"acc": "Accelerometer", "gyr": "Gyroscope"}
BANDS = {"full": (0.1, 6.0), "slow": (0.1, 1.0), "mid": (1.0, 3.0), "high": (3.0, 6.0)}
TASKS = ["walk", "tug", "turn_360", "sit_to_stand", "sway"]
MIN_SECONDS = 2.5


def catalog(cohort=None):
    rows = pd.read_csv(PRIVATE / "catalog.csv")
    return rows if cohort is None else rows[rows.cohort.eq(cohort)].reset_index(drop=True)


def load(clip_id):
    with np.load(CACHE / f"{clip_id}.npz") as data:
        return {key: data[key] for key in data.files}


def band(x, fs, lo, hi, order=2):
    x = np.asarray(x, float)
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x - x.mean(axis=0), axis=0)


def longest(valid):
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    if not len(edges):
        return slice(0, 0)
    i = np.argmax(edges[1::2] - edges[::2])
    return slice(int(edges[2 * i]), int(edges[2 * i + 1]))


def rotation(x, y):
    """Proper rotation Q minimising ||x Q - y|| (rows are samples)."""
    left, _, right = np.linalg.svd(x.T @ y)
    left[:, -1] *= np.sign(np.linalg.det(left @ right))
    return left @ right


def cross_half(x, y):
    """Rotate each half of x with the rotation fitted on the other half."""
    middle = len(y) // 2
    halves = [slice(0, middle), slice(middle, len(y))]
    out = np.empty_like(x)
    for train, test in (halves, halves[::-1]):
        out[test] = x[test] @ rotation(x[train], y[train])
    return out


def scores(x, y):
    """Correlation over time and axes, RMSE, worn RMS and amplitude ratio of aligned x against y."""
    sx, sy = np.sqrt(np.mean(x * x)), np.sqrt(np.mean(y * y))
    return dict(
        r=float(np.mean(x * y) / (sx * sy)) if sx * sy > 1e-12 else np.nan,
        rmse=float(np.sqrt(np.mean((x - y) ** 2))),
        worn=float(sy),
        ratio=float(sx / sy) if sy > 1e-12 else np.nan,
    )


def paired(clip, source, site, signal, extra=()):
    """Longest valid paired stretch of one site and signal: (slice, virtual, worn)."""
    i = SITES.index(site) if isinstance(site, str) else site
    x, y = clip[f"{source}_{signal}"][i], clip[f"real_{signal}"][i]
    ok = clip["real_valid"][i] & clip[f"{source}_valid"][i]
    ok &= np.isfinite(x).all(1) & np.isfinite(y).all(1)
    for other in extra:
        ok &= np.isfinite(other).all(1)
    return longest(ok), x, y


def waveform_rows(clip, estimate, signal, fs=None, bands=BANDS, lag=0):
    """Score a (15, T, 3) estimate against the worn signal for every site and band.

    estimate is on the clip's own samples. lag (samples) shifts the estimate later in time.
    """
    fs = float(clip["fs"]) if fs is None else fs
    rows = []
    worn_all, ok_all = clip[f"real_{signal}"], clip["real_valid"]
    for i, name in enumerate(NAMES):
        x, y = estimate[i], worn_all[i]
        if lag:
            x = np.roll(x, lag, axis=0)
            edge = np.zeros(len(x), bool)
            edge[: max(lag, 0)] = True
            if lag < 0:
                edge[lag:] = True
            x = np.where(edge[:, None], np.nan, x)
        ok = ok_all[i] & np.isfinite(x).all(1) & np.isfinite(y).all(1)
        sl = longest(ok)
        if sl.stop - sl.start < MIN_SECONDS * fs:
            continue
        for label, (lo, hi) in bands.items():
            a, b = band(x[sl], fs, lo, hi), band(y[sl], fs, lo, hi)
            row = scores(cross_half(a, b), b)
            fixed = scores(a, b)          # no fitting to the test clip at all
            row.update(site=name, signal=signal, band=label, seconds=(sl.stop - sl.start) / fs,
                       r_fixed=fixed["r"], rmse_fixed=fixed["rmse"])
            rows.append(row)
    return rows


def by_person(table, values, keys):
    """Median within person, then mean and count across people (each person counts once)."""
    people = table.groupby(keys + ["subject"], observed=True)[values].median().reset_index()
    out = people.groupby(keys, observed=True)[values].mean()
    out["people"] = people.groupby(keys, observed=True).subject.nunique()
    return out.reset_index()


def bootstrap_ci(values, draws=2000, seed=20261223, stat=np.mean):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return np.nan, np.nan
    index = np.random.default_rng(seed).integers(len(values), size=(draws, len(values)))
    return tuple(np.quantile(stat(values[index], axis=1), [0.025, 0.975]))
