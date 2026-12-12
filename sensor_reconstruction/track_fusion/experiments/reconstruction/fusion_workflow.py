"""Shared input clocks, frozen scoreboard and storage for the corrected experiments."""

from study_paths import FUSION_CACHE, TRACKING_CACHE

from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
import pickle
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
EXT = ROOT.parents[1] / "tracking"
sys.path.insert(0, str(EXT))
from motion import (
    interp,
    integrated,
    ground_axes,
    standing_values,
    FEET,
    INDEX,
    kinematics_values,
    available_runs,
)
from shared.inputs import catalog, PARTS, RUN
from shared.background import view_data
from shared.evaluation import (
    CLIP_KEYS,
    FEATURE_KEYS,
    load_paired_clip,
    longest,
    rms,
    band,
    agreement,
    icc,
    extract_features,
    feature_rows,
    signal_scores,
    summarize_signals,
)
from shared.scoreboard import shared_validity
from shared.person_metrics import coordination_rows
from types import SimpleNamespace

OLD = TRACKING_CACHE / "stage_9/results"
TRACKERS = ("lk", "cotracker", "alltracker")
MAN = pd.read_csv(RUN / "manifest.csv")
KEYS = ["task", "condition", *FEATURE_KEYS]
STAGES = {i: FUSION_CACHE / f"stage{i}" for i in range(2, 12)}
STAGE_CODE = {
    i: ROOT / name
    for i, name in enumerate(
        (
            "noise_calibration",
            "trunk_rotation",
            "standing_features",
            "camera_timing",
            "view_registration",
            "motion_fusion",
            "tilt_calibration",
            "noise_weighted_fusion",
            "task_selection",
            "expected_loss",
        ),
        start=2,
    )
}


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(data, f, protocol=5)
    tmp.replace(path)


def read(path):
    with path.open("rb") as f:
        return pickle.load(f)


def original(row, method="baseline"):
    if method == "baseline":
        path = row["simulated_imu"]
    elif method == "real":
        path = row["real_aligned_imu"]
    else:
        tree = (
            TRACKING_CACHE / "stage_6_7/results" if method == "stage7" else OLD / method
        )
        path = tree / "virtual_imu" / row["clip_id"] / "simulation/simulated_imu.h5"
    return load_paired_clip(row, path)


def trials(row):
    out = {m: original(row, m) for m in ["real", "baseline", "stage7", *TRACKERS]}
    for t in out.values():
        np.testing.assert_array_equal(t["time_us"], out["real"]["time_us"])
    return shared_validity(out)


def replace(trial, changes):
    sensors = trial["sensors"].copy()
    for sid, values in changes.items():
        sensors[sid] = sensors[sid] | dict(values=sensors[sid]["values"] | values)
    return trial | dict(sensors=sensors)


def features(row, name, trial):
    with TemporaryDirectory() as tmp:
        vals, _ = extract_features(trial, Path(tmp))
    return feature_rows(vals, {k: row[k] for k in CLIP_KEYS}, name)


def csv(path):
    return pd.read_csv(
        path,
        dtype={k: str for k in FEATURE_KEYS},
        keep_default_na=False,
        low_memory=False,
    )


def scoreboard(frame, folder, baselines=("real",)):
    reference = csv(OLD / "person_features.csv")
    cols = KEYS + ["cohort", "subject"]
    reference = reference[
        reference.task.isin(frame.task.unique()) & reference.method.isin(baselines)
    ].pivot(index=cols, columns="method", values="value")
    wide = (
        frame.groupby(cols + ["method"])
        .value.mean()
        .unstack()
        .join(reference, how="right")
        .reset_index()
    )
    atlas = csv(OLD / "feature_agreement.csv").query(
        "cohort=='all' and support=='common' and atlas_eligible and method=='lk'"
    )
    atlas = atlas[pd.to_numeric(atlas.icc, errors="coerce").notna()][
        KEYS + ["feature_type"]
    ]
    wide = wide.merge(atlas, on=KEYS, validate="many_to_one")
    rows = []
    methods = sorted(set(frame.method) | (set(baselines) - {"real"}))
    for cohort in ["development", "evaluation", "all"]:
        group = wide if cohort == "all" else wide[wide.cohort == cohort]
        for key, g in group.groupby(KEYS + ["feature_type"]):
            common = g[["real", *methods]].dropna()
            for m in methods:
                a, b = common[["real", m]].to_numpy(float).T
                score = agreement(a, b)
                if len(a) and min(np.ptp(a), np.ptp(b)) == 0:
                    score["icc"] = np.nan
                rows.append(
                    dict(zip(KEYS + ["feature_type"], key))
                    | dict(cohort=cohort, method=m)
                    | score
                )
    out = pd.DataFrame(rows)
    out.to_csv(folder / "feature_agreement.csv", index=False)
    summary = (
        out.assign(passed=out.icc.ge(0.75))
        .groupby(["cohort", "task", "condition", "method"])
        .agg(
            definitions=("icc", "size"),
            estimable=("icc", "count"),
            passing=("passed", "sum"),
            median_rho=("rho", "median"),
        )
        .reset_index()
    )
    summary.to_csv(folder / "summary.csv", index=False)
    return summary


BINS = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.00001)]


def powers(x, fs):
    """Power of x (all columns together) in each standing band."""
    f = np.fft.rfftfreq(len(x), 1 / fs)
    ft = np.fft.rfft(x - x.mean(0), axis=0) / len(x)
    return np.array(
        [2 * np.square(abs(ft[(f >= lo) & (f < hi)])).sum() for lo, hi in BINS]
    )


def view_paths(
    row,
    cutoff=2.0,
    frames=None,
    background_root=RUN,
    track_folder=None,
    trackers=TRACKERS,
):
    """Per camera and sensor: the three trackers' displacement in metres along forward and left.

    cutoff is the upper edge of the band kept here. Stage 2 keeps 2 Hz as Stage 9 did. Stage 3 asks for
    4 Hz because it applies the plan's single 2 Hz low-pass itself, after the fit.
    """
    subset = (
        MAN[(MAN.clip_id == row["clip_id"]) & (MAN.status == "ready")]
        if frames is None
        else frames
    )
    track_folder = OLD / "standing_tracks" if track_folder is None else track_folder
    paths = {s: [] for s in PARTS}
    for v in view_data(
        row, [SimpleNamespace(**d) for d in subset.to_dict("records")], background_root
    ):
        r = v["row"]
        with np.load(track_folder / (r.view_id + ".npz")) as src:
            idx, t, fs = src["indices"], src["times"], float(src["fps"])
            xy = v["xy"][idx]
            try:
                proj = ground_axes(xy, np.isfinite(xy).all(2)) * (
                    1.6 / (r.height_m if np.isfinite(r.height_m) else 1.6)
                )
            except ValueError:
                continue
            inv = np.linalg.inv(proj.T)
            shake = np.cumsum(np.nan_to_num(v["background"]), axis=0)[idx]
            shift = np.diff(shake, axis=0, prepend=shake[:1])
            d = {m: src[m] for m in trackers}
            bg = []
            for patch in v["delta"][:, len(PARTS) :, :2].transpose(1, 0, 2):
                residual = patch - v["background"]
                if np.isfinite(residual).all(1).mean() < 0.8:
                    continue
                delta = np.cumsum(np.nan_to_num(residual), axis=0)[idx]
                x = integrated(np.diff(delta, axis=0, prepend=delta[:1]), fs, 2.0)
                if np.isfinite(x).all():
                    bg.append(powers(x @ inv, fs))
            for sid in PARTS:
                if sid in FEET.values():
                    continue
                raw = [d[m][:, INDEX[sid]] - shift for m in trackers]
                valid = np.isfinite(raw).all((0, 2))
                signal = [
                    integrated(np.where(valid[:, None], a, np.nan), fs, cutoff)
                    for a in raw
                ]
                sl = longest(np.isfinite(signal).all((0, 2)))
                if sl.stop - sl.start < max(4 * fs, 0.83 * len(t)):
                    continue
                w = max(1.0, r.height_px) ** 2 / (1 + 5 * r.clock_uncertainty_s)
                paths[sid].append(
                    (
                        r.camera,
                        w,
                        t[sl],
                        np.array([x[sl] @ inv for x in signal]),
                        np.median(bg, axis=0) if bg else None,
                        proj,
                    )
                )
    return paths


def pool_map(fn, jobs, workers=6):
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fn, jobs))


def cache(stage, row):
    return STAGES[stage] / "clips" / (row["clip_id"] + ".pkl")
