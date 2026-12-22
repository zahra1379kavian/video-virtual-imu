"""Read-only comparison on the study's cached AllTracker and worn IMU data."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SWAY = (
    ROOT / "sensor_reconstruction/track_fusion/experiments/reconstruction/sway_analysis"
)
sys.path[:0] = [str(HERE), str(SWAY), str(ROOT)]

from paths import WORK  # Adds the study scripts to the import path.
from standing_calibration import ACC, LUMBAR, f, m

# The study loader places the project's movement feature modules on sys.path.
# isort: split
from imu_feature_math import sway_signals
from sway_extraction import regular_sway
from sway_math import spectral_features
from trace_spline import add_translation, paper_position, trajectory

CUTOFFS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
GYRO = "Gyroscope"


def lumbar(trial):
    return trial["sensors"][LUMBAR]["values"]


def reconstruct(base, part, cutoff, *, numerical=False):
    """Fit only the observed interval. Scores must lie within this interval."""
    height, support, xy = part
    t, original = base["video_t"], lumbar(base)
    sl = m.p.longest(support)
    pos, acc = trajectory(t[sl], xy[sl], cutoff, finite_difference=numerical)
    # Keep the original time grid and mean pose for standing_values. Edge padding
    # avoids a spurious jump in the angular rate at the first/last observation.
    pad = ((sl.start, len(t) - sl.stop), (0, 0))
    position = np.pad(pos, pad, mode="edge")
    tilt = m.p.standing_values(original, position, height, np.diff(t), -1.0)
    values = add_translation(tilt, original["Orientation"], np.pad(acc, pad))
    return values, tilt, position


def candidates(base, part, cutoff, force_gain):
    """Use the same video path, lever and static orientation for each control."""
    values, tilt, position = reconstruct(base, part, cutoff)
    yield "Spline", values, position
    yield "SmoothTilt", tilt, position
    # Secondary magnitude check. Keep the mean force and angular rate fixed.
    offset = values[ACC][m.p.longest(part[1])].mean(axis=0)
    scaled = offset + force_gain * (values[ACC] - offset)
    yield "SplineScaled", values | {ACC: scaled}, position
    control, _, filtered = reconstruct(base, part, cutoff, numerical=True)
    yield "ButterFD", control, filtered


def measures(t, fs, values):
    horizontal = sway_signals(values[ACC], fs)["acceleration"]
    grid, sampled = regular_sway(t, horizontal, prefiltered=True)
    features = spectral_features(grid, sampled, 10, ["AP", "ML"], "m²/s⁴")
    hz = next(r["value"] for r in features if r["measure"] == "spectral_30_planar")
    if hz is None or not np.isfinite(hz):
        raise ValueError("Mean frequency unavailable on a matched window")
    return horizontal, hz, m.p.rms(horizontal)


def score(t, fs, signals):
    """Compare signed horizontal signals without fitting a lag, gain or axis map."""
    reference, hz, size = measures(t, fs, signals["Worn"])
    for name, values in signals.items():
        if name == "Worn":
            continue
        a, estimate, amplitude = measures(t, fs, values)
        yield {
            "method": name,
            "worn_hz": hz,
            "estimated_hz": estimate,
            "hz_error": abs(estimate - hz),
            "rms_error": abs(amplitude - size),
            "force_rmse": np.sqrt(np.mean((a - reference) ** 2)),
            "signed_r": np.corrcoef(a.ravel(), reference.ravel())[0, 1],
            "gyro_rmse_deg": np.degrees(
                np.sqrt(np.mean((values[GYRO] - signals["Worn"][GYRO]) ** 2))
            ),
        }


def participant_clip(row, cutoff, gain, force_gain):
    """Use exactly the central 20 seconds of each paired clip or exclude it."""
    tuning = cutoff is None
    assert row["cohort"] == ("development" if tuning else "evaluation")
    worn, base, routed = f.unpack(row)
    t, fs = base["video_t"], base["fs"]
    n = round(20 * fs)
    if len(t) < n:
        return []
    start = (len(t) - n) // 2
    window = slice(start, start + n)
    for trial in (base, worn, routed):
        np.testing.assert_allclose(trial["video_t"], t, rtol=0, atol=1e-7)
        sensor = trial["sensors"][LUMBAR]
        if not (trial["valid"] & sensor["valid"])[window].all():
            return []
    _, kin = m.fusion.body(row)
    parts = m.displacement(row, base, kin, *m.cameras(row))
    if LUMBAR not in parts:
        return []
    part = parts[LUMBAR]
    height, support, xy = part
    sl = m.p.longest(support)
    if sl.start > start or sl.stop < window.stop:
        return []

    signals = {"Worn": lumbar(worn)}
    if tuning:
        for hz in CUTOFFS:
            signals[hz], _, _ = reconstruct(base, part, hz)
    else:
        signals.update(Body=lumbar(base), Routed=lumbar(routed))
        for name, scale in [("Tilt", gain), ("Inverted", -gain), ("Unit", -1.0)]:
            signals[name] = m.p.standing_values(
                lumbar(base), xy, height, np.diff(t), scale
            )
        for name, values, _ in candidates(base, part, cutoff, force_gain=force_gain):
            signals[name] = values
        # The study's routed standing accelerometer should reproduce calibrated tilt.
        np.testing.assert_allclose(
            signals["Routed"][ACC][window], signals["Tilt"][ACC][window], atol=1e-6
        )
    matched = {
        name: {key: values[key][window] for key in (ACC, GYRO)}
        for name, values in signals.items()
    }
    if not all(
        np.isfinite(x).all() for values in matched.values() for x in values.values()
    ):
        return []
    meta = {k: row[k] for k in ("subject", "condition", "clip_id")}
    results = [meta | result for result in score(t[window], fs, matched)]
    if tuning:
        # Same passband and participant weighting as the project's tilt gain.
        sizes = {
            name: m.p.rms(m.p.band(values[ACC], fs, 0.1, 1.0))
            for name, values in matched.items()
        }
        for result in results:
            result["ratio"] = sizes["Worn"] / sizes[result["method"]]
    return results


def cohort(pool, catalog, cutoff=None, gain=None, force_gain=None):
    name = "development" if cutoff is None else "evaluation"
    rows = catalog[catalog.cohort == name].to_dict("records")
    job = partial(participant_clip, cutoff=cutoff, gain=gain, force_gain=force_gain)
    clips = pd.DataFrame([r for batch in pool.map(job, rows) for r in batch])
    if clips.empty:
        raise ValueError(f"No supported {name} windows")
    counts = clips.groupby("subject").condition.nunique()
    paired = clips[clips.subject.isin(counts[counts == 2].index)]
    print(
        name,
        len(rows),
        "clips,",
        clips.clip_id.nunique(),
        "eligible,",
        paired.clip_id.nunique(),
        "in",
        paired.subject.nunique(),
        "complete pairs",
    )
    if paired.empty:
        raise ValueError(f"No paired {name} participants")
    return (
        paired.groupby(["method", "subject", "condition"])
        .mean(numeric_only=True)
        .reset_index()
    )


def summarize(paired, typical):
    # Participant is the unit of comparison, with equal weight per eye condition.
    people = paired.groupby(["method", "subject"]).mean(numeric_only=True)
    table = people.groupby("method").mean()
    for condition, group in paired.groupby("condition"):
        table["icc_" + condition] = {
            key: m.p.icc(g.worn_hz, g.estimated_hz)
            for key, g in group.groupby("method")
        }
    comparisons = []
    for metric in ["hz_error", "rms_error", "force_rmse"]:
        errors = people[metric].unstack("method")
        if metric == "hz_error":
            ref = paired[paired.method == "Tilt"].set_index("subject")
            errors["DevMedian"] = abs(ref.worn_hz - typical).groupby(level=0).mean()
        for other in errors.columns.drop("Spline"):
            diff = errors.Spline - errors[other]
            boot = (
                np.random.default_rng(20261222)
                .choice(diff, (2000, len(diff)))
                .mean(axis=1)
            )
            lo, hi = np.quantile(boot, [0.025, 0.975])
            comparisons.append(
                {
                    "metric": metric,
                    "baseline": other,
                    "participants": len(diff),
                    "baseline_mean": errors[other].mean(),
                    "spline_mean": errors.Spline.mean(),
                    "difference": diff.mean(),
                    "lo": lo,
                    "hi": hi,
                    "improved": (diff < -1e-12).sum(),
                }
            )
    return table, pd.DataFrame(comparisons)


def renders(cutoff, force_gain, dest):
    import controlled as c
    from trace_controlled import compare

    extra = partial(candidates, cutoff=cutoff, force_gain=force_gain)
    scores = pd.DataFrame(
        [r for case in c.CASES for r in compare(*case, extra_sources=extra)]
    )
    scores.to_csv(dest / "rendered.csv", index=False)
    cols = ["acc", "gyro", "lateral_r"]
    moving = scores[scores.mm > 0]
    print("Rendered moving medians\n", moving.groupby("method")[cols].median().round(5))
    print("Stationary\n", scores[scores.mm == 0].set_index("method")[cols[:2]].round(6))
    print(
        "Median force RMSE by drive frequency\n",
        moving.pivot_table(index="hz", columns="method", values="acc", aggfunc="median")
        .round(5)
        .to_string(),
    )
    # Fit ideal 10 Hz samples over a whole render, without any tracking error.
    t = c.TIMES[::3]
    for hz in sorted(moving.hz.unique()):
        x = np.sin(2 * np.pi * hz * t)
        print(
            "Ten controls, Hz and relative position RMSE",
            hz,
            c.rms(paper_position(t, x) - x) / c.rms(x),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = f.catalog().query("task == 'sway'")
    dev = set(catalog[catalog.cohort == "development"].subject)
    assert not dev.intersection(catalog[catalog.cohort == "evaluation"].subject)
    gain = (
        pd.read_csv(WORK / "standing/gains.csv", dtype={"sensor": str})
        .set_index("sensor")
        .loc[LUMBAR, "tilt"]
    )
    with ProcessPoolExecutor(args.workers) as pool:
        training = cohort(pool, catalog)
        settings = training.groupby("method").hz_error.mean().to_frame()
        settings["force_gain"] = (
            training.groupby(["method", "subject"])
            .ratio.median()
            .groupby("method")
            .median()
            .clip(lower=0.15)
        )
        cutoff = float(settings.hz_error.idxmin())
        force_gain = settings.loc[cutoff, "force_gain"]
        print(
            "Development\n",
            settings,
            "\nSelected Hz",
            cutoff,
            "tilt gain",
            gain,
            flush=True,
        )
        settings.rename_axis("cutoff_hz").to_csv(args.output / "development.csv")
        typical = training[training.method == cutoff].worn_hz.median()
        paired = cohort(pool, catalog, cutoff, gain, force_gain)
    results, comparisons = summarize(paired, typical)
    print(results.round(5).to_string())
    print("Spline minus baseline\n", comparisons.round(6).to_string(index=False))
    results.to_csv(args.output / "evaluation.csv")
    comparisons.to_csv(args.output / "comparisons.csv", index=False)
    renders(cutoff, force_gain, args.output)


if __name__ == "__main__":
    main()
