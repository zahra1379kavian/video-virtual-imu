"""Paired comparisons on the study's standing clips. Only aggregates leave scratch."""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from paired import comparison
from repair import PatchCorrector
from replay import METHODS, replay

# isort: split
from standing_calibration import ACC, LUMBAR, f, m

# The study loader adds the feature modules to sys.path.
# isort: split
from imu_feature_math import sway_signals
from sway_extraction import regular_sway
from sway_math import spectral_features

HERE = Path(__file__).resolve().parent
SITES = {"6360": "lumbar", "7490": "sternum"}
GYRO = "Gyroscope"


def sway(time, fs, accel):
    horizontal = sway_signals(accel, fs)["acceleration"]
    grid, data = regular_sway(time, horizontal, prefiltered=True)
    features = spectral_features(grid, data, 10, ["AP", "ML"], "m²/s⁴")
    freq = next(r["value"] for r in features if r["measure"] == "spectral_30_planar")
    return np.array([m.p.rms(horizontal), freq], dtype=float)


def wave_errors(worn, alternatives, sl, fs, signal):
    """Study followup.waveform, with identical samples for all alternatives."""
    stack = np.stack([worn, *alternatives.values()], axis=1)[sl]
    target, *pred = m.p.band(stack, fs, 0.1, 6).transpose(1, 0, 2)
    factor = 180 / np.pi if signal == GYRO else 1
    return {k: factor * f.rmse(v, target) for k, v in zip(alternatives, pred)}


def evaluate(job):
    row, routes, gains, folder, wait = job
    root, frames = m.cameras(row)
    diagnostics = {s: Counter() for s in m.SITES}
    checks = []
    for view in frames.itertuples():
        # Capture publishes each complete view with an atomic rename.
        filename = view.view_id + ".npz"
        deadline = time.monotonic() + wait
        while wait and not (folder / "raw" / filename).exists() and time.monotonic() < deadline:
            time.sleep(1)
        counts, check = replay(filename, folder, MODEL, m.SITES)
        checks.append(check)
        for s in m.SITES:
            diagnostics[s].update(counts[s])
    # Require a matched tracker replay before attributing a difference to repair.
    if any(c["mask_diff"] or c["max_diff_px"] > 1e-6 for c in checks):
        raise ValueError("Tracker replay differs from the study cache")
    real, base, saved = f.unpack(row)
    _, kin = m.fusion.body(row)
    t, fs = base["video_t"], base["fs"]
    for trial in (real, saved):
        np.testing.assert_allclose(t, trial["video_t"], atol=1e-7, rtol=0)
    trials = {}
    support = {}
    for key in METHODS:
        track_dir = folder / ("raw" if key == "current" else key)
        with patch.object(m, "TRACKING", track_dir):
            parts = m.displacement(row, base, kin, root, frames)
        trials[key] = m.tilt_values(base, parts, gains)
        support[key] = {s: part[1] for s, part in parts.items()}

    start = (len(t) - round(20 * fs)) // 2
    window = slice(start, start + round(20 * fs))
    meta = {k: row[k] for k in ("subject", "condition", "clip_id")}
    rows = []
    verified = 0
    for sensor in m.SITES:
        if sensor in m.p.FEET.values():
            continue  # the tilt route uses a static foot, independent of the tracks
        for signal in (ACC, GYRO):
            routed = routes[sensor, signal] == "tilt"
            current = saved["sensors"][sensor]["values"][signal]
            if routed:
                estimates = {
                    k: trial["sensors"][sensor]["values"][signal] for k, trial in trials.items()
                }
                np.testing.assert_allclose(estimates["current"], current, rtol=0, atol=1e-7)
                verified += 1
            else:
                estimates = dict.fromkeys(METHODS, current)
            target = real["sensors"][sensor]["values"][signal]
            valid = np.ones(len(t), bool)
            for trial in (real, base, saved):
                item = trial["sensors"][sensor]
                valid &= trial["valid"] & item["valid"] & np.isfinite(item["values"][signal]).all(1)
            if not all(np.isfinite(x).all() for x in estimates.values()):
                raise ValueError("Invalid reconstruction")
            sl = m.p.longest(valid)
            if sl.stop - sl.start < 2.5 * fs:
                continue
            detail = meta | {"sensor": sensor, "routed_tilt": routed}
            metric = "acc_rmse_m_s2" if signal == ACC else "gyro_rmse_deg_s"
            rows.append(
                detail | {"metric": metric} | wave_errors(target, estimates, sl, fs, signal)
            )
            if signal != ACC or sensor != LUMBAR or start < 0 or not valid[window].all():
                continue
            if not all(
                sensor in masks and masks[sensor][window].all() for masks in support.values()
            ):
                continue
            truth = sway(t[window], fs, target[window])
            errors = {k: abs(sway(t[window], fs, v[window]) - truth) for k, v in estimates.items()}
            for i, metric in enumerate(("sway_rms_mae_m_s2", "frequency_mae_hz")):
                rows.append(detail | {"metric": metric} | {k: v[i] for k, v in errors.items()})
    return rows, diagnostics, checks, verified


def summarize(scores):
    """Average sites, then clips within condition, then conditions within person."""
    records = []
    for metric, subset in scores.groupby("metric"):
        scopes = {label: subset[subset.sensor == sid] for sid, label in SITES.items()}
        if metric.startswith(("acc_", "gyro_")):
            scopes["all_nonfoot"] = subset
            scopes["tilt_nonfoot"] = subset[subset.routed_tilt]
        else:
            # A paired open/closed feature comparison, as in the other sway probes.
            scopes["lumbar"] = subset.groupby("subject").filter(
                lambda x: x.condition.nunique() == 2
            )
        for scope, group in scopes.items():
            if group.empty:
                continue
            people = (
                group.groupby(["subject", "condition", "clip_id"])[list(METHODS)]
                .mean()
                .groupby(["subject", "condition"])
                .mean()
                .groupby("subject")
                .mean()
            )
            for method, control in [
                ("visibility", "current"),
                ("linear", "current"),
                ("smooth", "current"),
                ("repair", "current"),
                ("repair", "linear"),
                ("repair", "smooth"),
            ]:
                records.append(
                    {
                        "scope": scope,
                        "metric": metric,
                        "clips": group.clip_id.nunique(),
                        **comparison(people, method, control),
                    }
                )
    return pd.DataFrame(records)


def setup(folder):
    global MODEL
    torch.set_num_threads(1)
    MODEL = PatchCorrector()
    MODEL.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    MODEL.eval()


def jobs(folder, wait):
    clips = f.catalog().query("task == 'sway' and cohort == 'evaluation'").sort_values("clip_id")
    cal = pd.read_csv(m.OUT / "calibration.csv", dtype={"sensor": str})
    assert not set(cal.subject) & set(clips.subject)
    gains = (
        cal.groupby(["subject", "sensor"])
        .ratio.median()
        .groupby("sensor")
        .median()
        .clip(lower=0.15)
        .to_dict()
    )
    routes = pd.read_csv(m.OUT / "routes.csv.gz", dtype={"sensor": str})
    for row in clips.to_dict("records"):
        decisions = routes[routes.clip_id == row["clip_id"]].set_index(["sensor", "signal"])
        assert len(decisions) == len(m.SITES) * 2
        assert all(decisions.at[(s, ACC), "pathway"] == "tilt" for s in SITES)
        yield row, decisions.pathway.to_dict(), gains, folder, wait


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument(
        "--wait-seconds", type=int, default=0, help="Allow concurrent camera replay"
    )
    args = parser.parse_args()
    tasks = list(jobs(args.folder, args.wait_seconds))
    rows, checks, verified = [], [], 0
    counts = {s: Counter() for s in m.SITES}
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(args.folder,)) as pool:
        for i, (metrics, diagnostics, info, matched) in enumerate(pool.map(evaluate, tasks), 1):
            rows.extend(metrics)
            checks.extend(info)
            verified += matched
            for s, c in diagnostics.items():
                counts[s].update(c)
            if i % 10 == 0 or i == len(tasks):
                print(f"Scored {i}/{len(tasks)} clips")
    scores = pd.DataFrame(rows)
    assert np.isfinite(scores[list(METHODS)]).all().all()
    summary = summarize(scores)
    print(summary.query("method == 'repair' and control == 'current'").to_string(index=False))
    files = [
        *HERE.glob("*.py"),
        HERE / "run_local.sh",
        Path(m.__file__),
        Path(f.__file__),
        Path(m.p.__file__),
        Path(m.fusion.__file__),
        m.p.EXT / "motion.py",
        m.p.EXT / "walking_reconstruction/tracking.py",
        m.p.EXT / "tracker_benchmark/tracker_pilot.py",
        m.OUT / "calibration.csv",
        m.OUT / "routes.csv.gz",
        m.OUT / "virtual_imu_catalog.csv",
        m.STORAGE / "upstream/checkpoints/alltracker.pth",
    ]
    receipt = {
        "clips": len(tasks),
        "participants": scores.subject.nunique(),
        "views": len(checks),
        "frames": sum(c["frames"] for c in checks),
        "verified_tilt_signals": verified,
        "max_tracker_difference_px": max(c["max_diff_px"] for c in checks),
        "mask_mismatches": sum(c["mask_diff"] for c in checks),
        "training": json.loads((args.folder / "synthetic.json").read_text()),
        "sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in files},
    }
    args.output.mkdir(exist_ok=True, parents=True)
    summary.to_csv(args.output / "paired.csv", index=False)
    tracking = pd.DataFrame.from_dict(counts, orient="index").fillna(0).astype(int)
    tracking.insert(0, "site", tracking.index.map(m.PART))
    tracking.to_csv(args.output / "tracking.csv", index_label="sensor")
    (args.output / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
