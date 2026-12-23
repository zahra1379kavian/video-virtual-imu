"""Reproduce the seven quiet-standing comparisons from method1_fixed.

../../../../.venv/bin/python -B paper/standing_calibration.py
"""

import os
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

import followup as f
import reconstruct_virtual_imus as m
from sensor_reconstruction.track_fusion.experiments.reconstruction.figures.feature_families import (
    icc_columns,
)
from study_paths import WORK
from summarize_feature_agreement import KEY

OUT = WORK / "paper_standing_calibration_20261212"
REFERENCE = WORK / "paper_selection_20261212/sway_icc.csv"
METHODS = [
    "body",
    "body_scaled",
    "body_tilt_unit",
    "body_tilt",
    "tilt_unit",
    "tilt",
    "routed",
]
CONDITIONS = ["eyes_open", "eyes_closed"]
ACC = "Accelerometer"
LUMBAR = "6360"
WORKERS = 4


def calibrate(rows):
    """Match the tilt calibration windows and gain estimator for all three sources."""
    records = []
    for row in rows:
        assert row["cohort"] == "development" and row["task"] == "sway"
        base, measured = m.p.original(row), m.p.original(row, "real")
        np.testing.assert_array_equal(base["time_us"], measured["time_us"])
        fs = base["fs"]
        parts = f.body_lean(row, base)
        for site, (_, support, _) in parts.items():
            x, y = base["sensors"][site], measured["sensors"][site]
            sl = m.p.longest(
                support & base["valid"] & measured["valid"] & x["valid"] & y["valid"]
            )
            if sl.stop - sl.start < 4 * fs:
                continue
            predicted = m.p.rms(m.p.band(x["values"][ACC][sl], fs, 0.1, 1.0))
            target = m.p.rms(m.p.band(y["values"][ACC][sl], fs, 0.1, 1.0))
            if predicted > 1.0e-7:
                records.append(
                    (row["subject"], row["clip_id"], site, target / predicted)
                )
    keys = ["subject", "clip_id", "sensor"]
    table = pd.DataFrame(records, columns=keys + ["body_scaled"]).set_index(keys)
    for name, path in [
        ("tilt", m.OUT / "calibration.csv"),
        ("body_tilt", f.WORK / "body_tilt_calibration.csv"),
    ]:
        ratios = pd.read_csv(path, dtype={"sensor": str}).set_index(keys)[m.GAIN_COLUMNS]
        assert table.index.sort_values().equals(ratios.index.sort_values())
        table = table.join(ratios.add_prefix(name + "_"), validate="one_to_one")
    assert not table.isna().any().any()
    return (
        table.groupby(["subject", "sensor"])
        .median()
        .groupby("sensor")
        .median()
        .clip(lower=0.15)
    )


def scale_body(base, gains):
    changes = {}
    for site, gain in gains.items():
        sensor = base["sensors"][site]
        a = sensor["values"][ACC]
        mean = a[base["valid"] & sensor["valid"]].mean(axis=0)
        changes[site] = {ACC: mean + gain * (a - mean)}
    return m.p.replace(base, changes)


def align(virtual, measured):
    """Use the opposite half's rotation exactly as in the RMSE comparison."""
    middle = len(measured) // 2
    halves = [slice(0, middle), slice(middle, len(measured))]
    aligned = np.empty_like(virtual)
    for train, test in (halves, halves[::-1]):
        u, _, vt = np.linalg.svd(virtual[train].T @ measured[train])
        u[:, -1] *= np.sign(np.linalg.det(u @ vt))
        aligned[test] = virtual[test] @ (u @ vt)
    np.testing.assert_allclose(
        np.sqrt(np.mean((aligned - measured) ** 2)),
        f.rmse(virtual, measured),
        atol=1.0e-12,
    )
    return aligned


def lumbar_metrics(trials, meta):
    arrays, valid = [], []
    for trial in trials.values():
        sensor = trial["sensors"][LUMBAR]
        arrays.append(sensor["values"][ACC])
        valid.append(trial["valid"] & sensor["valid"] & np.isfinite(arrays[-1]).all(1))
    sl = m.p.longest(np.logical_and.reduce(valid))
    fs = trials["worn"]["fs"]
    assert sl.stop - sl.start >= 2.5 * fs
    waves = m.p.band(np.stack([x[sl] for x in arrays], axis=1), fs, 0.1, 6.0)
    signals = dict(zip(trials, waves.transpose(1, 0, 2)))
    measured = signals["worn"]
    target = np.sqrt(np.mean(measured**2))
    np.testing.assert_allclose(signals["routed"], signals["tilt"], atol=1.0e-10)
    rows = []
    for name in METHODS:
        x = signals[name]
        r = np.corrcoef(align(x, measured).ravel(), measured.ravel())[0, 1]
        error = abs(np.sqrt(np.mean(x**2)) - target)
        rows.append(
            meta | dict(method=name, correlation=r, error=error, measured_rms=target)
        )
    np.testing.assert_allclose(
        rows[0]["correlation"], rows[1]["correlation"], atol=1.0e-8
    )
    return rows


def evaluate(job):
    row, gains = job
    real, base, routed = f.unpack(row)
    _, kin = m.fusion.body(row)
    points = m.displacement(row, base, kin, *m.cameras(row))
    body = f.body_lean(row, base)
    trials = dict(worn=real, body=base, body_scaled=scale_body(base, gains.body_scaled))
    for name, parts in [("body_tilt", body), ("tilt", points)]:
        trials[name + "_unit"] = m.tilt_values(base, parts, {})
        trials[name] = m.tilt_values(base, parts, m.gain_map(gains, name + "_"))
    trials["routed"] = routed
    meta = {key: row[key] for key in m.p.CLIP_KEYS}
    frames = []
    for name, trial in trials.items():
        with TemporaryDirectory() as tmp:
            features, _ = m.movement_features(trial, row, Path(tmp))
        frames.append(m.p.feature_rows(features, meta, name))
    wide = pd.concat(frames).pivot(
        index=["subject", "clip_id", *KEY], columns="method", values="value"
    )
    return wide.reset_index(), lumbar_metrics(trials, meta)


def summarize(clips, waves):
    saved = m.p.csv(REFERENCE).set_index(KEY).sort_index()
    common = clips.merge(
        saved.reset_index()[KEY], on=KEY, validate="many_to_one"
    ).dropna(subset=["worn", *METHODS])
    values = common.groupby(["subject", *KEY])[["worn", *METHODS]].mean()
    signals = waves.groupby(["subject", "condition", "method"])[
        ["correlation", "error", "measured_rms"]
    ].mean()
    subjects = sorted(waves.subject.unique())
    assert len(subjects) == 34 and len(signals) == 34 * 2 * len(METHODS)
    x = {
        k: values[k]
        .unstack("subject")
        .reindex(index=saved.index, columns=subjects)
        .to_numpy()
        .T
        for k in values
    }
    iccs = pd.DataFrame(
        {k: icc_columns(x["worn"], x[k]) for k in METHODS}, index=saved.index
    )
    iccs["people"] = np.isfinite(x["worn"]).sum(0)
    assert np.isfinite(iccs).all().all() and len(iccs) == 134
    for k in ["body", "tilt", "routed", "people"]:
        np.testing.assert_allclose(iccs[k], saved[k], atol=1.0e-8)
    rms = (
        iccs.reset_index()
        .query("feature=='sway_acceleration_rms_horizontal'")
        .sort_values("condition", ascending=False)
    )
    np.testing.assert_allclose(
        rms.body_tilt, pd.read_csv(f.WORK / "tilt_control.csv").icc
    )
    draws = np.random.default_rng(f.SEED).integers(34, size=(f.DRAWS, 34))
    table = iccs.groupby("condition")[METHODS].median().T[CONDITIONS]
    intervals = []
    for k in METHODS:
        group = signals.xs(k, level="method").groupby("subject").mean().loc[subjects]
        table.loc[k, "waveform_r"] = group.correlation.mean()
        table.loc[k, "amplitude_error_pct"] = (
            100 * group.error.mean() / group.measured_rms.mean()
        )
    for metric in table.columns:
        samples = {}
        for k in METHODS:
            if metric in CONDITIONS:
                mask = saved.index.get_level_values("condition") == metric
                a, b = x["worn"][:, mask], x[k][:, mask]
                samples[k] = np.array(
                    [np.nanmedian(icc_columns(a[i], b[i])) for i in draws]
                )
            else:
                group = (
                    signals.xs(k, level="method")
                    .groupby("subject")
                    .mean()
                    .loc[subjects]
                )
                averages = {v: group[v].to_numpy()[draws].mean(1) for v in group}
                samples[k] = (
                    averages["correlation"]
                    if metric == "waveform_r"
                    else 100 * averages["error"] / averages["measured_rms"]
                )
        for a in METHODS:
            for b in METHODS[: METHODS.index(a)]:
                lo, hi = f.interval(samples[a] - samples[b])
                intervals.append(
                    dict(
                        metric=metric,
                        method=a,
                        minus=b,
                        estimate=table.at[a, metric] - table.at[b, metric],
                        lower=lo,
                        upper=hi,
                    )
                )
    iccs.to_csv(OUT / "feature_icc.csv")
    pd.DataFrame(intervals).to_csv(OUT / "paired_intervals.csv", index=False)
    table.to_csv(OUT / "standing_calibration.csv", index_label="method")
    print(table.round(5).to_string())


def main():
    catalog = f.catalog().query("task=='sway'")
    development = catalog.query("cohort=='development'")
    evaluation = catalog.query("cohort=='evaluation'")
    assert development.subject.nunique() == 5 and len(evaluation) == 69
    assert not set(development.subject) & set(evaluation.subject)
    routes = pd.read_csv(m.OUT / "routes.csv.gz", dtype={"sensor": str})
    lumbar = routes.query(
        "task=='sway' & cohort=='evaluation' & sensor=='6360' & signal=='Accelerometer'"
    )
    assert (
        set(lumbar.clip_id) == set(evaluation.clip_id)
        and lumbar.pathway.eq("tilt").all()
    )
    gains = calibrate(development.to_dict("records"))
    print(gains.loc[["6360", "7490", "7507"]], flush=True)
    jobs = [(row, gains) for row in evaluation.to_dict("records")]
    frames, waves = [], []
    with ProcessPoolExecutor(WORKERS) as pool:
        for i, (frame, metrics) in enumerate(pool.map(evaluate, jobs), 1):
            frames.append(frame)
            waves.extend(metrics)
            if i % 15 == 0 or i == len(jobs):
                print(i, "of", len(jobs), "clips", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    summarize(pd.concat(frames), pd.DataFrame(waves))
    gains.to_csv(OUT / "site_gains.csv")
    files = [
        Path(__file__),
        Path(m.__file__),
        Path(f.__file__),
        m.p.EXT / "motion.py",
        m.p.EXT / "shared/evaluation.py",
        Path(m.extractor.__file__),
        REFERENCE,
    ]
    files.extend(
        [
            m.OUT / "calibration.csv",
            f.WORK / "body_tilt_calibration.csv",
            m.OUT / "virtual_imu_catalog.csv",
            m.OUT / "routes.csv.gz",
        ]
    )
    hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in files}
    receipt = dict(
        device="CPU",
        workers=WORKERS,
        clips=len(jobs),
        participants=evaluation.subject.nunique(),
        seed=f.SEED,
        draws=f.DRAWS,
        hashes=hashes,
    )
    (OUT / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
