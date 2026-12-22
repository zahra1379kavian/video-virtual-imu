"""Compare lumbar rotation estimators on the project's paired native-clock IMUs."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from quamo import estimate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SWAY = (
    ROOT / "sensor_reconstruction/track_fusion/experiments/reconstruction/sway_analysis"
)
sys.path[:0] = [str(SWAY), str(ROOT)]

# The original study scripts use bare imports and set up their own paths.
# ruff: noqa: E402
from paths import WORK
from standing_calibration import ACC, LUMBAR, f, m
from imu_feature_math import lowpass, sway_signals
from sway_extraction import regular_sway
from sway_math import spectral_features

GYRO = "Gyroscope"
ORI = "Orientation"
GRID = (0.5, 1, 2, 4, 6, 8, 12)
CONTROLS = {"Forward": {}, "Offline": {"backward": True}, "Butter": {"lowpass": True}}
UP = np.array([0.0, 0.0, 9.80665])


def lumbar(trial):
    return trial["sensors"][LUMBAR]["values"]


def filtered(t, reference, hz, **opts):
    """Change only rotation. Hold world translation and gravity fixed."""
    rot, rate = estimate(t, reference[ORI], hz, **opts)
    original = Rotation.from_quat(reference[ORI], scalar_first=True)
    world_force = original.apply(reference[ACC])
    values = m.p.kinematics_values(rot, rot.inv().apply(world_force), np.diff(t))
    # Verify the integrated state against the project's independent calculation.
    np.testing.assert_allclose(values[GYRO], rate, rtol=1e-8, atol=1e-9)
    return values | {GYRO: rate}


def variants(t, reference, settings):
    """Compare identical inputs, including enhancement on/off at matched gains."""
    for name, options in CONTROLS.items():
        if settings is None:
            for hz in GRID:
                yield name, hz, filtered(t, reference, hz, **options)
        else:
            hz = settings[name]
            yield name, hz, filtered(t, reference, hz, **options)
            if name != "Butter":
                yield name + "+A", hz, filtered(t, reference, hz, alpha=1, **options)
    if settings is not None:
        hz = settings["Offline"]
        yield "ButterMatched", hz, filtered(t, reference, hz, lowpass=True)


def crop(values, window):
    return {k: values[k][window] for k in (ORI, GYRO, ACC)}


def tilt_inputs(t, base, part, gain):
    height, _, xy = part
    for name, scale in (("Tilt", gain), ("Reversed", -gain), ("Unit", -1.0)):
        yield name, m.p.standing_values(base, xy, height, np.diff(t), scale)


def measure_sway(t, fs, acceleration):
    horizontal = sway_signals(acceleration, fs)["acceleration"]
    grid, sampled = regular_sway(t, horizontal, prefiltered=True)
    rows = spectral_features(grid, sampled, 10, ["AP", "ML"], "m²/s⁴")
    hz = next(r["value"] for r in rows if r["measure"] == "spectral_30_planar")
    return hz, m.p.rms(horizontal)


def rms(x):
    return np.sqrt(np.mean(x * x))


def peak_yaw(fs, values):
    """Peak vertical angular speed over the common clip, independent of segmentation."""
    rotation = Rotation.from_quat(values[ORI], scalar_first=True)
    yaw = rotation.apply(values[GYRO])[:, 2]
    return np.degrees(np.max(np.abs(lowpass(yaw, fs, 1.5))))


def scores(t, fs, target, candidates, task):
    """Use study RMSE, plus diagnostics without axis fitting or amplitude scaling."""
    raw = [target] + [x[2] for x in candidates]
    gyro, force = [
        m.p.band(np.stack([v[key] for v in raw], axis=1), fs, 0.1, 6).transpose(1, 0, 2)
        for key in (GYRO, ACC)
    ]
    gyro = np.degrees(gyro)
    if task == "sway":
        freq, size = measure_sway(t, fs, target[ACC])
    if task == "turn_360":
        worn_peak = peak_yaw(fs, target)
    for i, (name, hz, values) in enumerate(candidates, start=1):
        row = dict(
            method=name,
            hz=hz,
            gyro_rmse=f.rmse(gyro[i], gyro[0]),
            gyro_nominal=rms(gyro[i] - gyro[0]),
            gyro_rms=rms(gyro[i]),
            worn_rms=rms(gyro[0]),
            gyro_size_error=abs(rms(gyro[i]) - rms(gyro[0])),
            force_rmse=f.rmse(force[i], force[0]),
        )
        if task == "sway" and name != "Zero":
            estimate_hz, amplitude = measure_sway(t, fs, values[ACC])
            row.update(
                hz_error=abs(freq - estimate_hz), sway_size_error=abs(size - amplitude)
            )
        if task == "turn_360":
            row.update(peak_error=abs(peak_yaw(fs, values) - worn_peak))
        yield row


def clip(row, gain, settings):
    tuning = settings is None
    task = row["task"]
    assert row["cohort"] == ("development" if tuning else "evaluation")
    worn, body, routed = f.unpack(row)
    t, fs = body["video_t"], body["fs"]
    valid = np.ones(len(t), dtype=bool)
    for trial in (worn, body, routed):
        np.testing.assert_allclose(trial["video_t"], t, rtol=0, atol=1e-7)
        valid &= trial["valid"] & trial["sensors"][LUMBAR]["valid"]
        for key in (GYRO, ACC, ORI):
            valid &= np.isfinite(lumbar(trial)[key]).all(axis=1)
    source = {"Body": lumbar(body), "Router": lumbar(routed)}
    if task == "sway":
        # Match the earlier lumbar study. Preserve context for filter warm-up.
        n = round(20 * fs)
        start = (len(t) - n) // 2
        if start < 0:
            return []
        _, kin = m.fusion.body(row)
        parts = m.displacement(row, body, kin, *m.cameras(row))
        if LUMBAR not in parts:
            return []
        part = parts[LUMBAR]
        support = m.p.longest(valid & part[1])
        if support.start > start or support.stop < start + n:
            return []
        window = slice(start - support.start, start + n - support.start)
        if tuning:
            # Development exports have leave-one-person-out calibration.
            # Only uncalibrated lean is used to choose the filter settings.
            height, _, xy = part
            source["Unit"] = m.p.standing_values(
                source["Body"], xy, height, np.diff(t), -1
            )
        else:
            source.update(tilt_inputs(t, source["Body"], part, gain))
            np.testing.assert_allclose(
                source["Router"][ACC][support][window],
                source["Tilt"][ACC][support][window],
                atol=1e-6,
            )
    else:
        support = m.p.longest(valid)
        if support.stop - support.start < 2.5 * fs:
            return []
        window = slice(None)

    t = t[support]
    source = {name: crop(x, support) for name, x in source.items()}
    ref = source["Unit" if task == "sway" else "Body"]
    choices = None if tuning else settings[task]
    candidates = list(variants(t, ref, choices))
    if not tuning:
        source["Zero"] = {k: np.zeros_like(v) for k, v in ref.items()}
        source["Zero"][ORI][:, 0] = 1
        source["Zero"][ACC][:] = UP
        # Recompute the same centered relative rates from the input orientation.
        source["Relative"] = m.p.kinematics_values(
            Rotation.from_quat(ref[ORI], scalar_first=True), ref[ACC], np.diff(t)
        )
        if task == "sway":
            # Check applying the same controller without changing the study gain/sign.
            for name, opts in CONTROLS.items():
                hz = choices[name]
                candidates.append(
                    ("Tilt+" + name, hz, filtered(t, source["Tilt"], hz, **opts))
                )
        candidates.extend((k, 0, v) for k, v in source.items())
    target = crop(lumbar(worn), support)
    matched = [(k, hz, crop(v, window)) for k, hz, v in candidates]
    meta = {key: row[key] for key in ("subject", "task", "condition", "clip_id")}
    rows = scores(
        t[window], fs, crop(target, window), matched, None if tuning else task
    )
    return [meta | result for result in rows]


def cohort(pool, catalog, gain, settings=None):
    group = "development" if settings is None else "evaluation"
    job = partial(clip, gain=gain, settings=settings)
    data, counts = [], []
    for task, rows in catalog[catalog.cohort == group].groupby("task"):
        batches = pool.map(job, rows.to_dict("records"), chunksize=2)
        results = pd.DataFrame(item for batch in batches for item in batch)
        eligible = results.clip_id.nunique()
        if task == "sway":
            paired = results.groupby("subject").condition.nunique()
            results = results[results.subject.isin(paired[paired == 2].index)]
        if results.empty or not np.isfinite(results.gyro_rmse).all():
            raise ValueError(f"Invalid {task} scores")
        counts.append(
            dict(
                cohort=group,
                task=task,
                catalog=len(rows),
                eligible=eligible,
                scored=results.clip_id.nunique(),
                people=results.subject.nunique(),
            )
        )
        print(counts[-1], flush=True)
        data.append(results)
    clips = pd.concat(data, ignore_index=True)
    keys = ["task", "method", "hz", "subject"]
    # Equal weight per eye condition, then per person. No clip-level bootstrap.
    people = (
        clips.groupby(keys + ["condition"]).mean(numeric_only=True).groupby(keys).mean()
    )
    return people.reset_index(), pd.DataFrame(counts)


def summarize(people):
    means = people.groupby(["task", "method", "hz"]).mean(numeric_only=True)
    pairs = []
    for task, group in people.groupby("task"):
        methods = [
            "Forward",
            "Offline",
            "Offline+A",
            "Forward+A",
            "Butter",
            "ButterMatched",
        ]
        if task == "sway":
            methods.extend(("Tilt+Forward", "Tilt+Offline", "Tilt+Butter", "Unit"))
        for metric in (
            "gyro_rmse",
            "gyro_nominal",
            "gyro_size_error",
            "force_rmse",
            "hz_error",
            "sway_size_error",
            "peak_error",
        ):
            if group[metric].isna().all():
                continue
            errors = group.pivot(index="subject", columns="method", values=metric)
            for method in methods:
                for baseline in errors.columns:
                    if method == baseline or (
                        baseline == "Zero" and metric in ("hz_error", "sway_size_error")
                    ):
                        continue
                    diff = errors[method] - errors[baseline]
                    if not np.isfinite(diff).all():
                        raise ValueError(
                            f"Missing paired values for {task} {method} {metric}"
                        )
                    rng = np.random.default_rng(20261222)
                    boot = rng.choice(diff, (2000, len(diff))).mean(axis=1)
                    lo, hi = np.quantile(boot, [0.025, 0.975])
                    pairs.append(
                        dict(
                            task=task,
                            metric=metric,
                            method=method,
                            baseline=baseline,
                            people=len(diff),
                            delta=diff.mean(),
                            lo=lo,
                            hi=hi,
                            improved=(diff < -1e-10).sum(),
                        )
                    )
    return means, pd.DataFrame(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    catalog = f.catalog()
    dev = set(catalog[catalog.cohort == "development"].subject)
    assert not dev.intersection(catalog[catalog.cohort == "evaluation"].subject)
    gain = (
        pd.read_csv(WORK / "standing/gains.csv", dtype={"sensor": str})
        .set_index("sensor")
        .loc[LUMBAR, "tilt"]
    )
    print("Lumbar tilt calibration", gain, flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        train, dev_counts = cohort(pool, catalog, gain)
        grid = train.groupby(["task", "method", "hz"]).gyro_rmse.mean().reset_index()
        grid["selected"] = False
        grid.loc[grid.groupby(["task", "method"]).gyro_rmse.idxmin(), "selected"] = True
        grid.to_csv(dest / "development.csv", index=False)
        settings = (
            grid[grid.selected]
            .pivot(index="task", columns="method", values="hz")
            .to_dict("index")
        )
        print("Selected frequencies", settings, flush=True)
        people, counts = cohort(pool, catalog, gain, settings)
    pd.concat([dev_counts, counts]).to_csv(dest / "coverage.csv", index=False)
    means, paired = summarize(people)
    print(means.round(6).to_string())
    means.to_csv(dest / "evaluation.csv")
    paired.to_csv(dest / "paired.csv", index=False)


if __name__ == "__main__":
    main()
