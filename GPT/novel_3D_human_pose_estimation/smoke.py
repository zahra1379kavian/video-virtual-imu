"""Compare schedule scores on the exact same worn samples. Save aggregates only."""

import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from sampling import SEED, SITES, f, m, phase_folder, sample
from temporal import LOCKED, STAGGERED, complete
from standing_calibration import ACC, align
from imu_feature_math import sway_signals
from sway_extraction import regular_sway
from sway_math import spectral_features

HERE = Path(__file__).resolve().parent
METRICS = ["rmse", "correlation", "horizontal_rms_error", "frequency_error_hz"]


def read_views(row, root, frames, directory):
    """Each choice of phase has its own tracker outputs, geometry and background."""
    bank = {s: {} for s in SITES}
    counts = []
    for phase in range(3):
        folder = phase_folder(directory, phase)
        for v in frames.itertuples():
            path = folder / (v.view_id + ".npz")
            with np.load(path) as a, np.load(root / "tracks" / path.name) as b:
                idx = np.arange(phase, len(b["times"]), 3)
                np.testing.assert_array_equal(a["indices"], idx)
                np.testing.assert_array_equal(a["times"], b["times"][idx])
                counts.append(len(idx))
        paths = m.p.view_paths(
            row,
            frames=frames,
            background_root=root,
            track_folder=folder,
            trackers=("alltracker",),
        )
        for s in SITES:
            for v in paths[s]:
                bank[s][v[0], phase] = v
    return bank, counts


def attenuation(views, weights, grid, fs):
    """Study displacement() attenuation, fixed across interpolation methods."""
    estimates, pairs = [], []
    for i, a in enumerate(views):
        for b in views[:i]:
            keep = (a[2] >= b[2][0]) & (a[2] <= b[2][-1])
            if keep.sum() < 24:
                raise ValueError("Insufficient overlap for the three-camera comparison")
            rate = 1 / np.median(np.diff(a[2]))
            x = a[3][0][keep]
            y = m.p.interp(a[2][keep], b[2], b[3][0])
            power = m.p.powers(x, rate) + m.p.powers(y, rate)
            estimates.append(m.p.powers(x - y, rate) / np.maximum(power, 1e-20))
            pairs.append(a[1] * b[1])
    frac = np.clip(np.average(estimates, axis=0, weights=pairs), 0, 1)
    effective = weights.sum() ** 2 / (weights @ weights)
    frac /= np.maximum(effective * (1 - frac) + frac, 1e-12)
    hz = np.fft.rfftfreq(len(grid), 1 / fs)
    gain = np.ones_like(hz)
    for j, (lo, hi) in enumerate(m.p.BINS):
        gain[(hz >= lo) & (hz < hi)] = np.sqrt(1 - frac[j])
    return gain[:, None]


def fuse(views, grid, fs, staggered):
    w = np.array([v[1] for v in views])
    times = [v[2] for v in views]
    paths = [v[3][0] for v in views]
    active = np.stack([(grid >= t[0]) & (grid <= t[-1]) for t in times]) * w[:, None]
    gain = attenuation(views, w, grid, fs)
    for method in (["linear", "own", "cross"] if staggered else ["linear"]):
        paths_on_grid = complete(grid, times, paths, method)
        fused = np.einsum("ct,cti->ti", active, paths_on_grid)
        fused /= np.maximum(active.sum(0)[:, None], 1e-20)
        yield method, np.fft.irfft(np.fft.rfft(fused, axis=0) * gain, n=len(grid), axis=0)


def predictions(bank, cameras, grid, fs, original):
    """The extra-budget diagnostic averages three synchronous displacement estimates."""
    locked = []
    for phases in LOCKED + STAGGERED:
        views = [bank[c, p] for c, p in zip(cameras, phases)]
        for method, x in fuse(views, grid, fs, phases in STAGGERED):
            if phases == LOCKED[0]:
                np.testing.assert_allclose(x, original, rtol=0, atol=1e-10)
                yield "current", x
            if phases in LOCKED:
                locked.append(x)
                yield "same_start", x
            else:
                if phases == (0, 1, 2) and method == "linear":
                    yield "fixed_012", x
                yield {"linear": "staggered", "own": "own", "cross": "cross"}[method], x
    yield "three_pass", np.mean(locked, axis=0)


def sway(t, fs, acceleration):
    horizontal = sway_signals(acceleration, fs)["acceleration"]
    grid, sampled = regular_sway(t, horizontal, prefiltered=True)
    rows = spectral_features(grid, sampled, 10, ["AP", "ML"], "m²/s⁴")
    hz = next(r["value"] for r in rows if r["measure"] == "spectral_30_planar")
    return m.p.rms(horizontal), hz


def score(t, fs, estimate, worn):
    x, y = m.p.band(np.stack([estimate, worn], axis=1), fs, 0.1, 6).transpose(1, 0, 2)
    aligned = align(x, y)
    rms, hz = sway(t, fs, estimate)
    target_rms, target_hz = sway(t, fs, worn)
    return dict(
        rmse=np.sqrt(np.mean((aligned - y) ** 2)),
        correlation=np.corrcoef(aligned.ravel(), y.ravel())[0, 1],
        horizontal_rms_error=abs(rms - target_rms),
        frequency_error_hz=abs(hz - target_hz),
    )


def evaluate(row, directory, gains):
    root, frames = m.cameras(row)
    bank, counts = read_views(row, root, frames, directory)
    cameras = sorted(frames.camera)
    worn, base, routed = f.unpack(row)
    grid, fs = base["video_t"], base["fs"]
    _, kin = m.fusion.body(row)
    original = m.displacement(row, base, kin, root, frames)
    valid = np.ones(len(grid), bool)
    for trial in (base, worn, routed):
        np.testing.assert_allclose(grid, trial["video_t"], rtol=0, atol=1e-7)
        valid &= trial["valid"]
        for s in SITES:
            sensor = trial["sensors"][s]
            valid &= sensor["valid"] & np.isfinite(sensor["values"][ACC]).all(axis=1)
    for options in bank.values():
        if len(options) != 9:
            raise ValueError(
                f"Only {len(options)}/9 usable tracks. Cannot balance camera phases."
            )
        for v in options.values():
            valid &= (grid >= v[2][0]) & (grid <= v[2][-1])
    sl = m.p.longest(valid)
    n = round(20 * fs)
    if sl.stop - sl.start < n:
        raise ValueError("Insufficient common time")
    start = (sl.start + sl.stop - n) // 2
    window = slice(start, start + n)
    records = []
    for s, site in SITES.items():
        lever, support, current = original[s]
        values = base["sensors"][s]["values"]
        target = worn["sensors"][s]["values"][ACC][window]
        for label, path in predictions(bank[s], cameras, grid, fs, current):
            signal = m.p.standing_values(values, path, lever, np.diff(grid), gains[s])[ACC]
            if label == "current":
                saved = routed["sensors"][s]["values"][ACC]
                np.testing.assert_allclose(
                    np.where(support[:, None], signal, values[ACC]), saved, rtol=0, atol=1e-7
                )
            scores = score(grid[window], fs, signal[window], target)
            records.append(dict(subject=row["subject"], site=site, method=label, **scores))
    uncertainty = frames.loc[frames.camera != frames.reference_camera, "clock_uncertainty_s"]
    return records, counts, uncertainty.tolist()


def summarize(records):
    scores = pd.DataFrame(records)
    if not np.isfinite(scores[METRICS]).all().all():
        raise ValueError("Non-finite metric")
    expected = {
        "current": 1,
        "fixed_012": 1,
        "same_start": 3,
        "staggered": 6,
        "own": 6,
        "cross": 6,
        "three_pass": 1,
    }
    for _, group in scores.groupby(["site", "subject"]):
        if group.method.value_counts().to_dict() != expected:
            raise ValueError("Incomplete or duplicated schedules")
    people = scores.groupby(["site", "subject", "method"])[METRICS].mean()
    means = people.groupby(["site", "method"]).mean()
    differences = []
    comparisons = [
        ("fixed_012", "current"),
        ("staggered", "current"),
        ("staggered", "same_start"),
        ("cross", "staggered"),
        ("cross", "own"),
        ("cross", "current"),
        ("three_pass", "current"),
        ("three_pass", "same_start"),
    ]
    for site, data in people.groupby(level="site"):
        for metric in METRICS:
            table = data[metric].unstack("method")
            for method, control in comparisons:
                delta = (table[method] - table[control]).to_numpy()
                boot = (
                    np.random.default_rng(SEED).choice(delta, (5000, len(delta))).mean(axis=1)
                )
                lo, hi = np.quantile(boot, [0.025, 0.975])
                wins = (delta > 0) if metric == "correlation" else (delta < 0)
                differences.append(
                    dict(
                        site=site,
                        metric=metric,
                        method=method,
                        control=control,
                        people=len(delta),
                        delta=delta.mean(),
                        low=lo,
                        high=hi,
                        improved=wins.sum(),
                    )
                )
    return means, pd.DataFrame(differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    rows = sample(args.count)
    cal = pd.read_csv(m.OUT / "calibration.csv", dtype={"sensor": str})
    assert not set(cal.subject) & {r["subject"] for r in rows}
    gains = (
        cal.groupby(["subject", "sensor"])
        .ratio.median()
        .groupby("sensor")
        .median()
        .clip(lower=0.15)
    )
    records, counts, clocks = [], [], []
    for i, row in enumerate(rows, 1):
        values, sizes, bounds = evaluate(row, args.directory, gains)
        records.extend(values)
        counts.extend(sizes)
        clocks.extend(bounds)
        print(f"Verified and scored {i}/{len(rows)} clips", flush=True)
    means, differences = summarize(records)
    print(
        f"{len(counts)} tracks, {sum(counts)} frames, median clock bound {np.median(clocks):.3f} s"
    )
    print(means.round(7).to_string())
    args.out.mkdir(parents=True, exist_ok=True)
    means.to_csv(args.out / "scores.csv")
    differences.to_csv(args.out / "paired.csv", index=False)
    sources = [
        *sorted(HERE.glob("*.py")),
        Path(m.__file__),
        Path(m.p.__file__),
        m.p.EXT / "multisite_tracking/tracking.py",
        m.OUT / "calibration.csv",
        m.OUT / "virtual_imu_catalog.csv",
        m.STORAGE / "upstream/checkpoints/alltracker.pth",
    ]
    receipt = dict(
        seed=SEED,
        participants=len(rows),
        conditions=Counter(r["condition"] for r in rows),
        sites=list(SITES.values()),
        seconds_per_clip=20,
        baseline_checks=len(rows) * len(SITES),
        camera_phase_tracks=len(counts),
        frames=sum(counts),
        new_frames=sum(sum(counts[i + 3 : i + 9]) for i in range(0, len(counts), 9)),
        median_nonreference_bound_ms=1000 * float(np.median(clocks)),
        calibration_gains={name: float(gains[s]) for s, name in SITES.items()},
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    )
    (args.out / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
