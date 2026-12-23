"""Paired, read-only lumbar sway replay. Write aggregate tables only."""

import argparse
import hashlib
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from observations import LUMBAR, RIG_FILE, ROOT, displacements, inventory, m

# Study initialization adds movement_features to the import path.
# isort: split
from imu_feature_math import sway_signals
from standing_calibration import ACC, align, f
from sway_extraction import regular_sway
from sway_math import spectral_features

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SEED = 5237


def lumbar(trial):
    return trial["sensors"][LUMBAR]["values"]


def features(t, fs, x):
    horizontal = sway_signals(x, fs)["acceleration"]
    grid, sampled = regular_sway(t, horizontal, prefiltered=True)
    measures = spectral_features(grid, sampled, 10, ["AP", "ML"], "m²/s⁴")
    hz = next(r["value"] for r in measures if r["measure"] == "spectral_30_planar")
    return m.p.rms(horizontal), hz


def evaluate(job):
    row, gains = job
    worn, base, routed = f.unpack(row)
    t, fs = base["video_t"], base["fs"]
    lever, support, paths, pairs, views = displacements(row, base)
    valid = np.ones(len(t), bool)
    for trial in (worn, base, routed):
        np.testing.assert_allclose(trial["video_t"], t, rtol=0, atol=1e-7)
        valid &= trial["valid"] & trial["sensors"][LUMBAR]["valid"]
        valid &= np.isfinite(lumbar(trial)[ACC]).all(axis=1)
    meta = {k: row[k] for k in ("subject", "clip_id", "condition")}
    meta.update(views=views, pairs=len(pairs))

    def predict(name, gain):
        values = m.p.standing_values(lumbar(base), paths[name], lever, np.diff(t), gain)
        return np.where(support[:, None], values[ACC], lumbar(base)[ACC])

    if gains is None:
        # Repeat the development-only estimator for each alternative separately.
        assert row["cohort"] == "development"
        sl = m.p.longest(valid & support)
        assert sl.stop - sl.start >= 4 * fs

        def size(x):
            return m.p.rms(m.p.band(x[sl], fs, 0.1, 1.0))

        target = size(lumbar(worn)[ACC])
        return [
            meta | {"method": k, "ratio": target / size(predict(k, 1.0))} for k in paths
        ], pairs

    assert row["cohort"] == "evaluation"
    sl = m.p.longest(valid)
    assert sl.stop - sl.start >= 2.5 * fs
    target = lumbar(worn)[ACC][sl]
    ref = m.p.band(target, fs, 0.1, 6.0)
    ref_size = np.sqrt(np.mean(ref**2))
    ref_rms, ref_hz = features(t[sl], fs, target)
    baseline = m.p.band(lumbar(routed)[ACC][sl], fs, 0.1, 6.0)
    aligned_baseline = align(baseline, ref)
    records = []
    for setting in ("fixed", "refit"):
        for name in paths:
            gain = gains["current" if setting == "fixed" else name]
            x = predict(name, gain)[sl]
            if not np.isfinite(x).all():
                raise ValueError(f"Non-finite acceleration from {name}")
            if name == "current":
                np.testing.assert_allclose(
                    x, lumbar(routed)[ACC][sl], rtol=0, atol=1e-7
                )
            est = m.p.band(x, fs, 0.1, 6.0)
            aligned = align(est, ref)
            # Diagnostic: give the current waveform the candidate's RMS.
            # The scale uses only the two video predictions, never worn amplitude.
            scale = np.linalg.norm(est) / np.linalg.norm(baseline)
            size_only = aligned_baseline * scale
            rms, hz = features(t[sl], fs, x)
            if (hz is None) != (ref_hz is None):
                raise ValueError(f"Unequal frequency coverage for {name}")
            records.append(
                meta
                | {
                    "method": name,
                    "setting": setting,
                    "gain": gain,
                    "aligned_rmse": np.sqrt(np.mean((aligned - ref) ** 2)),
                    "size_only_rmse": np.sqrt(np.mean((size_only - ref) ** 2)),
                    "predicted_rms": np.sqrt(np.mean(est**2)),
                    "correlation": np.corrcoef(aligned.ravel(), ref.ravel())[0, 1],
                    "amplitude_error": abs(np.sqrt(np.mean(est**2)) - ref_size),
                    "measured_rms": ref_size,
                    "horizontal_error": abs(rms - ref_rms),
                    "frequency_error": abs(hz - ref_hz)
                    if ref_hz is not None and hz is not None
                    else np.nan,
                    "measured_horizontal": ref_rms,
                    "predicted_horizontal": rms,
                    "measured_frequency": ref_hz,
                    "predicted_frequency": hz,
                }
            )
    return records, pairs


def run_split(pool, frame, gains=None):
    rows, pairs = [], []
    jobs = [(r, gains) for r in frame.to_dict("records")]
    for i, (scores, diagnostic) in enumerate(pool.map(evaluate, jobs), 1):
        rows.extend(scores)
        pairs.extend(diagnostic)
        if i % 15 == 0 or i == len(jobs):
            print(frame.cohort.iloc[0], i, "of", len(jobs), "clips checked")
    return pd.DataFrame(rows), pd.DataFrame(pairs)


def coverage(frame, diagnostic):
    clips = frame.drop_duplicates("clip_id")
    return dict(
        people=clips.subject.nunique(),
        clips=len(clips),
        two_lumbar_views=(clips.views >= 2).sum(),
        three_lumbar_views=(clips.views >= 3).sum(),
        applicable_clips=(clips.pairs > 0).sum(),
        applicable_people=clips[clips.pairs > 0].subject.nunique(),
        pair_observations=len(diagnostic),
        frequency_clips=clips.frequency_error.count()
        if "frequency_error" in clips
        else None,
        **{"median_" + k: v for k, v in diagnostic.median().items()},
    )


def participant_means(frame):
    # Weight participants equally, and the two eye conditions within each person.
    group = frame.groupby(["setting", "method", "subject", "condition"])
    return group.mean(numeric_only=True).groupby(level=[0, 1, 2]).mean()


def comparisons(people, scope):
    tests = [("epi_full", "current"), ("epi_soft", "current"), ("epi_soft", "epi_full")]
    if scope == "all":
        tests += [
            ("peer_mean", "current"),
            ("joint", "current"),
            ("joint_peer", "current"),
            ("joint_peer", "joint"),
            ("joint_peer", "joint_simple"),
            ("peer_mean", "simple_mean"),
            ("simple_mean", "current"),
            ("joint_simple", "current"),
        ]
    metrics = ["aligned_rmse", "correlation", "horizontal_error", "frequency_error"]
    for setting, group in people.groupby(level="setting"):
        for metric in metrics:
            table = group[metric].unstack("method")
            controls = []
            if metric == "aligned_rmse" and scope == "all":
                for method in ["peer_mean", "joint", "joint_peer", "joint_simple"]:
                    control = method + "_size_only"
                    table[control] = group.size_only_rmse.unstack("method")[method]
                    controls.append((method, control))
            for method, baseline in tests + controls:
                diff = (table[method] - table[baseline]).dropna().to_numpy()
                boot = (
                    np.random.default_rng(SEED)
                    .choice(diff, (5000, len(diff)))
                    .mean(axis=1)
                )
                low, high = np.quantile(boot, [0.025, 0.975])
                wins = (diff > 1e-10) if metric == "correlation" else (diff < -1e-10)
                yield {
                    "scope": scope,
                    "setting": setting,
                    "metric": metric,
                    "method": method,
                    "baseline": baseline,
                    "people": len(diff),
                    "difference": diff.mean(),
                    "low": low,
                    "high": high,
                    "improved": wins.sum(),
                    "tied": (np.abs(diff) <= 1e-10).sum(),
                }


def summarize(scores):
    tables, paired, agreement = [], [], []
    for scope, data in (("all", scores), ("applicable", scores[scores.pairs > 0])):
        people = participant_means(data)
        summary = people.groupby(level=[0, 1]).mean()
        summary["amplitude_error_pct"] = (
            100 * summary.amplitude_error / summary.measured_rms
        )
        cols = [
            "gain",
            "aligned_rmse",
            "correlation",
            "amplitude_error_pct",
            "horizontal_error",
            "frequency_error",
            "size_only_rmse",
            "predicted_rms",
            "measured_rms",
        ]
        tables.append(
            summary[cols]
            .reset_index()
            .assign(
                scope=scope, clips=data.clip_id.nunique(), people=data.subject.nunique()
            )
        )
        paired.extend(comparisons(people, scope))
        print(scope, "fixed gain\n", summary.loc["fixed", cols].round(6).to_string())
    for (setting, method, condition), g in scores.groupby(
        ["setting", "method", "condition"]
    ):
        group = g.groupby("subject").mean(numeric_only=True)
        for field in ("horizontal", "frequency"):
            xy = group[["measured_" + field, "predicted_" + field]].dropna()
            agreement.append(
                {
                    "setting": setting,
                    "method": method,
                    "condition": condition,
                    "feature": field,
                    "people": len(xy),
                    "icc": m.p.icc(*xy.values.T),
                }
            )
    return (
        pd.concat(tables, ignore_index=True),
        pd.DataFrame(paired),
        pd.DataFrame(agreement),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    print(
        "CPU",
        platform.system(),
        platform.machine(),
        args.workers,
        "workers",
        platform.python_version(),
        np.__version__,
        pd.__version__,
        scipy.__version__,
    )
    catalog = f.catalog()
    counts = inventory(catalog)
    print(counts.to_string(index=False))
    sway = catalog.query("task == 'sway'")
    development = sway.query("cohort == 'development'")
    evaluation = sway.query("cohort == 'evaluation'")
    assert not set(development.subject) & set(evaluation.subject)
    with ProcessPoolExecutor(args.workers) as pool:
        dev, d_pairs = run_split(pool, development)
        gains = (
            dev.groupby(["method", "subject"]).ratio.median().groupby("method").median()
        )
        gains = gains.clip(lower=0.15)
        original = pd.read_csv(m.OUT / "calibration.csv", dtype={"sensor": str})
        original = original[original.sensor == LUMBAR]
        assert set(original.subject) == set(development.subject)
        np.testing.assert_allclose(
            gains["current"], original.groupby("subject").ratio.median().median()
        )
        test, t_pairs = run_split(pool, evaluation, gains)
    info = pd.DataFrame(
        [
            dict(cohort=cohort, **coverage(data, diag))
            for cohort, data, diag in [
                ("development", dev, d_pairs),
                ("evaluation", test, t_pairs),
            ]
        ]
    )
    print(info.to_string(index=False))
    summary, paired, icc = summarize(test)
    # Independent, stored results from the published workflow.
    reference = ROOT / "results/tables/standing_calibration.csv"
    published = pd.read_csv(reference, index_col="method").loc["routed"]
    current = summary.query(
        "scope=='all' and method=='current' and setting=='fixed'"
    ).iloc[0]
    np.testing.assert_allclose(
        [current.correlation, current.amplitude_error_pct],
        [published.waveform_r, published.amplitude_error_pct],
        rtol=0,
        atol=1e-7,
    )
    print(
        "Current path, exported acceleration, correlation and amplitude checks passed."
    )
    OUT.mkdir(exist_ok=True)
    for name, table in [
        ("inventory", counts),
        ("coverage", info),
        ("scores", summary),
        ("paired", paired),
        ("icc", icc),
    ]:
        table.to_csv(OUT / (name + ".csv"), index=False)
    files = [
        *sorted(HERE.glob("*.py")),
        HERE / "run_local.sh",
        Path(m.__file__),
        Path(m.p.__file__),
        RIG_FILE,
        m.OUT / "calibration.csv",
        m.OUT / "virtual_imu_catalog.csv",
    ]
    with (OUT / "inputs.sha256").open("w") as file:
        for path in files:
            print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, file=file)


if __name__ == "__main__":
    main()
