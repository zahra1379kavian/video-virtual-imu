"""Refit sway models on development participants and predict paired evaluation clips."""

import argparse
import hashlib
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import reconstruct_virtual_imus as study
import scipy
from analytic_pendulum import (
    ACC,
    EDGES,
    GYRO,
    band_stats,
    joint_gains,
    reconstruct,
    tilt_only,
)
from shared.evaluation import check_paired_samples
from standing_calibration import align
from summarize_feature_agreement import KEY

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIVATE = HERE / "private"
TABLES = HERE / "tables"
LUMBAR = "6360"
SITES = (LUMBAR, "7490", "7507")
METHODS = (
    "body",
    "legacy",
    "sign_only",
    "repo_unit",
    "repo_bands",
    "gravity_unit",
    "analytic_unit",
    "joint",
)
p = study.p


def inputs(row):
    base, worn = p.original(row), p.original(row, "real")
    check_paired_samples(base, worn, row["clip_id"])
    _, kin = study.fusion.body(row)
    parts = study.displacement(row, base, kin, *study.cameras(row))
    return base, worn, parts


def predict_site(method, base, part, t, gains):
    height, support, xy = part
    dt = np.diff(t)
    if method in ("legacy", "sign_only"):
        values = tilt_only(base, xy, height, dt, gains["legacy"], method == "sign_only")
    else:
        if not support.all():
            xy = p.interp(t, t[support], xy[support])
        if method in ("repo_unit", "repo_bands"):
            gain = 1 if method == "repo_unit" else gains["repo_bands"]
            values = p.standing_values(base, xy, height, dt, gain)
        elif method in ("joint", "analytic_unit", "gravity_unit"):
            gain = gains["joint"] if method == "joint" else 1
            values = reconstruct(base, xy, height, dt, gain, translation=method != "gravity_unit")
        else:
            raise ValueError(method)
    return {key: np.where(support[:, None], x, base[key]) for key, x in values.items()}


def valid_window(base, worn, site, support, signals):
    valid = support.copy()
    for trial in (base, worn):
        sensor = trial["sensors"][site]
        valid &= trial["valid"] & sensor["valid"]
        for key in signals:
            valid &= np.isfinite(sensor["values"][key]).all(1)
    return p.longest(valid)


def subset(values, window):
    return {k: values[k][window] for k in (ACC, GYRO)}


def calibrate_clip(row):
    assert row["cohort"] == "development"
    base, worn, parts = inputs(row)
    fs, t = base["fs"], base["video_t"]
    ratios, joint = [], []
    for site, part in parts.items():
        orig = base["sensors"][site]["values"]
        measured = worn["sensors"][site]["values"]
        meta = dict(sensor=site, **{k: row[k] for k in p.CLIP_KEYS})
        sl = valid_window(base, worn, site, part[1], [ACC])
        if sl.stop - sl.start < 4 * fs:
            continue
        legacy = predict_site("legacy", orig, part, t, {"legacy": 1.0})
        unit = predict_site("repo_unit", orig, part, t, {})
        y = measured[ACC][sl]
        size = p.rms(p.band(legacy[ACC][sl], fs, 0.1, 1.0))
        scale = p.rms(p.band(y, fs, 0.1, 1.0)) / size if size > 1e-7 else np.nan
        ratios.append(meta | {"legacy": scale} | study.band_ratios(unit[ACC][sl], y, fs))
        sl = valid_window(base, worn, site, part[1], [ACC, GYRO])
        if sl.stop - sl.start >= 4 * fs:
            pred = predict_site("analytic_unit", orig, part, t, {})
            joint.extend(
                meta | value for value in band_stats(subset(pred, sl), subset(measured, sl), fs)
            )
    return ratios, joint


def fit(records):
    scales = pd.DataFrame([r for pairs, _ in records for r in pairs])
    stats = pd.DataFrame([r for _, rows in records for r in rows])
    legacy = (
        scales.groupby(["subject", "sensor"])
        .legacy.median()
        .groupby("sensor")
        .median()
        .clip(lower=0.15)
    )
    repo = study.fit_gains(scales)
    fitted = joint_gains(stats)
    gains = {}
    for site in legacy.index:
        matrix = np.ones((2, len(EDGES) - 1))
        for row in fitted[fitted.sensor == site].itertuples():
            matrix[row.axis, row.band] = row.joint
        gains[site] = {"legacy": legacy[site], "repo_bands": repo[site], "joint": matrix}
    assert set(gains) == set(study.SITES) - set(p.FEET.values())
    assert np.isfinite(legacy).all()
    fitted["lo_hz"] = EDGES[fitted.band]
    fitted["hi_hz"] = EDGES[fitted.band + 1]
    fitted["legacy"] = fitted.sensor.map(legacy)
    fitted["repo_bands"] = [repo[r.sensor][r.band] for r in fitted.itertuples()]
    fitted["axis"] = fitted.axis.map({0: "AP", 1: "ML"})
    fitted.rename(columns={"r": "development_r", "gain": "before_shrinkage"}).to_csv(
        TABLES / "calibration.csv", index=False
    )
    print(fitted[fitted.sensor == LUMBAR].round(4).to_string(index=False), flush=True)
    return gains


def wave_metrics(trials, parts, meta):
    """Matched dynamic signals. Fixed axes are primary, alignment replicates the report."""
    worn, base = trials["worn"], trials["body"]
    fs = base["fs"]
    waves, bands = [], []
    for site in SITES:
        support = parts[site][1] if site in parts else np.zeros_like(base["valid"])
        for key in (ACC, GYRO):
            raw = np.stack([v["sensors"][site]["values"][key] for v in trials.values()], axis=1)
            sl = valid_window(base, worn, site, np.isfinite(raw).all((1, 2)), [key])
            if sl.stop - sl.start < 2.5 * fs:
                raise ValueError(f"Too few valid samples at {site}")
            samples = p.band(raw[sl], fs, 0.1, 6.0)
            target = samples[:, 0]
            target_rms = np.sqrt(np.mean(target**2))
            for i, method in enumerate(METHODS, 1):
                x = samples[:, i]
                predicted_rms = np.sqrt(np.mean(x**2))
                row = {
                    "sensor": site,
                    "method": method,
                    "signal": key,
                    "coverage": support[sl].mean(),
                    "worn_rms": target_rms,
                    "predicted_rms": predicted_rms,
                    "rmse": np.sqrt(np.mean((x - target) ** 2)),
                    "amplitude_error": abs(predicted_rms - target_rms),
                    "fixed_r": np.corrcoef(x.ravel(), target.ravel())[0, 1],
                    "axis0_r": np.corrcoef(x[:, 0], target[:, 0])[0, 1],
                    "axis1_r": np.corrcoef(x[:, 1], target[:, 1])[0, 1],
                }
                if site == LUMBAR:
                    row["aligned_r"] = np.corrcoef(align(x, target).ravel(), target.ravel())[0, 1]
                waves.append(meta | row)
        sl = valid_window(base, worn, site, support, [ACC, GYRO])
        if sl.stop - sl.start >= 4 * fs:
            target = subset(worn["sensors"][site]["values"], sl)
            for method in METHODS:
                pred = subset(trials[method]["sensors"][site]["values"], sl)
                for metric in band_stats(pred, target, fs):
                    bands.append(meta | {"sensor": site, "method": method} | metric)
    return waves, bands


def evaluate(job):
    row, gains = job
    assert row["cohort"] == "evaluation"
    base, worn, parts = inputs(row)
    t = base["video_t"]
    trials = {"worn": worn, "body": base}
    static = {
        site: p.standing_values(
            base["sensors"][site]["values"], None, 1.0, np.diff(t), 1.0, foot=True
        )
        for site in p.FEET.values()
    }
    for method in METHODS[1:]:
        changes = static.copy()
        for site, part in parts.items():
            changes[site] = predict_site(
                method, base["sensors"][site]["values"], part, t, gains[site]
            )
        trials[method] = p.replace(base, changes)
    meta = {k: row[k] for k in p.CLIP_KEYS}
    waves, bands = wave_metrics(trials, parts, meta)
    features = []
    for name, trial in trials.items():
        with TemporaryDirectory(dir=PRIVATE) as tmp:
            values, _ = study.movement_features(trial, row, Path(tmp))
        features.append(p.feature_rows(values, meta, name))
    wide = pd.concat(features).pivot(
        index=["clip_id", "subject", *KEY], columns="method", values="value"
    )
    # Keep only the new model's output locally, for inspection without the worn data.
    out = {"time_us": base["time_us"], "video_t": t, "valid": base["valid"]}
    for site, sensor in trials["joint"]["sensors"].items():
        out[site + "_valid"] = sensor["valid"] & base["valid"]
        out[site + "_support"] = parts[site][1] if site in parts else np.zeros_like(base["valid"])
        for key in (ACC, GYRO, "Orientation"):
            out[site + "_" + key] = sensor["values"][key]
            assert np.isfinite(sensor["values"][key][out[site + "_valid"]]).all()
        np.testing.assert_allclose(
            np.linalg.norm(out[site + "_Orientation"][out[site + "_valid"]], axis=1), 1.0, rtol=1e-5
        )
    np.savez_compressed(PRIVATE / "virtual_imu" / (row["clip_id"] + ".npz"), **out)
    return wide.reset_index(), waves, bands


def main(workers):
    os.umask(0o077)
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    (PRIVATE / "virtual_imu").mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    cat = study.catalog(True).query("task == 'sway'")
    dev, test = [cat[cat.cohort == k] for k in ("development", "evaluation")]
    assert (len(dev), dev.subject.nunique(), len(test), test.subject.nunique()) == (10, 5, 69, 34)
    assert set(dev.subject).isdisjoint(test.subject) and cat.clip_id.is_unique
    assert test.groupby("subject").condition.nunique().eq(2).all()
    with ProcessPoolExecutor(workers) as pool:
        gains = fit(list(pool.map(calibrate_clip, dev.to_dict("records"))))
        p.dump(PRIVATE / "gains.pkl", gains)
        frames, waves, bands = [], [], []
        jobs = [(row, gains) for row in test.to_dict("records")]
        for i, (frame, wave, band) in enumerate(pool.map(evaluate, jobs), 1):
            frames.append(frame)
            waves.extend(wave)
            bands.extend(band)
            if i % 10 == 0 or i == len(jobs):
                print(f"Evaluated {i}/{len(jobs)} clips", flush=True)
    p.dump(PRIVATE / "paired.pkl", (pd.concat(frames), pd.DataFrame(waves), pd.DataFrame(bands)))
    sources = [
        *HERE.glob("*.py"),
        *HERE.glob("*.sh"),
        Path(study.__file__),
        Path(p.__file__),
        p.EXT / "motion.py",
        p.EXT / "shared/evaluation.py",
        study.HERE.parent / "sway_analysis/controlled.py",
        *[
            ROOT / "movement_features/main_code" / name
            for name in ("sway_extraction.py", "sway_math.py", "imu_feature_math.py")
        ],
    ]
    info = {
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(sources)
        },
        "device": "CPU",
        "workers": workers,
        "python": platform.python_version(),
        "methods": METHODS,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "development_people": dev.subject.nunique(),
        "development_clips": len(dev),
        "evaluation_people": test.subject.nunique(),
        "evaluation_clips": len(test),
        "catalog_sha256": hashlib.sha256(
            cat[p.CLIP_KEYS].sort_values("clip_id").to_csv(index=False).encode()
        ).hexdigest(),
    }
    (TABLES / "run.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    main(parser.parse_args().workers)
