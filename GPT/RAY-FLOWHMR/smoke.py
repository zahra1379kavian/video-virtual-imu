"""Replay the published moving-task accelerometers and test depth regularization."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy
from scipy.spatial.transform import Rotation

from rays import acceleration, corrections, fit_camera, intrinsics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / "sensor_reconstruction/track_fusion/experiments/reconstruction/study"
sys.path[:0] = [str(ROOT), str(STUDY)]
import followup as f  # noqa: E402
import imu_feature_math as imu  # noqa: E402
from motion import POSE_2D, POSE_3D  # noqa: E402
from sensor_reconstruction import compare_pilot  # noqa: E402

m = f.m
ACC = "Accelerometer"
TASKS = ("walk", "tug", "turn_360")
METRICS = ("rmse", "amplitude_mae", "matched_rmse", "predicted_rms", "worn_rms")
SEED = 40758


def primary_camera(row, raw):
    root, views = m.cameras(row)
    primary = views[views.camera == row["camera"]]
    if primary.empty:
        return None, np.nan
    if len(primary) != 1:
        raise ValueError("Expected a single body source view")
    path = root / "tracks" / (primary.view_id.iloc[0] + ".npz")
    with np.load(path) as data:
        t = data["times"]  # already on the reference video clock
        keep = (t >= raw["times"][0]) & (t <= raw["times"][-1])
        xy = data["xy"][keep][:, POSE_2D].astype(float)
    joints = m.p.interp(t[keep], raw["times"], raw["joints"][:, POSE_3D])
    return fit_camera(joints, xy, intrinsics())


def values(trial, key):
    return np.stack([trial["sensors"][s]["values"][key] for s in m.SITES], axis=1)


def predict(row, base, hz):
    """Keep scale, axes, sensor clock and orientations exactly as simulated."""
    raw, _ = m.fusion.body(row)
    # Differentiate on the simulator's unrounded clock. The study scorer uses
    # base["fs"], which is derived from timestamps rounded to microseconds.
    t = base["video_t"]
    fs = 1 / np.median(np.diff(raw["times"]))
    ix = np.searchsorted(raw["times"], t - 1e-7)
    np.testing.assert_allclose(raw["times"][ix], t, rtol=0, atol=1e-7)
    np.testing.assert_allclose(np.diff(raw["times"]), 1 / fs, rtol=0, atol=1e-7)
    x = np.stack([raw[s + "_position"] for s in m.SITES], axis=1)
    root = raw["joints"][:, 0]
    q = values(base, "Orientation").reshape(-1, 4)
    rotation = Rotation.from_quat(q, scalar_first=True).as_matrix()
    rotation = rotation.reshape(len(t), len(m.SITES), 3, 3)

    def simulate(position):
        force = acceleration(position, fs)[ix] + np.array([0, 0, 9.80665])
        return np.einsum("tsij,tsi->tsj", rotation, force)

    current = values(base, ACC)
    replay = simulate(x)
    # Some recovered clips used the epoch clock for simulation. Check both
    # recorded rates against the archived *virtual* signal, never the wearer.
    used_epoch = np.max(np.abs(replay - current)) > 1e-6
    if used_epoch:
        fs = base["fs"]
        replay = simulate(x)
    error = np.max(np.abs(replay - current))
    np.testing.assert_allclose(replay, current, rtol=0, atol=1e-6)
    camera, fit_error = primary_camera(row, raw)
    if camera is not None and np.min((x - camera.center) @ camera.rotation[2]) < 0.1:
        camera = None
    checks = dict(camera=camera is not None, fit_px=fit_error, replay_error=error, epoch=used_epoch,
                  max_ray_px=np.nan, xyz_shift_px=np.nan, depth_shift_mm=np.nan)
    estimates = {"current": current}
    if camera is None:
        for name in ("ray", "travel", "transverse", "xyz", "root_ray", "root_xyz"):
            estimates[name] = current
        return estimates, checks

    changes = corrections(x, root, camera, fs, hz)
    for name, dx in changes.items():
        estimates[name] = simulate(x + dx)
    uv = camera.project(x)
    drift = np.linalg.norm(camera.project(x + changes["ray"]) - uv, axis=-1)
    checks["max_ray_px"] = drift.max()
    checks["xyz_shift_px"] = np.mean(np.linalg.norm(camera.project(x + changes["xyz"]) - uv, axis=-1))
    checks["depth_shift_mm"] = 1000 * np.mean(np.linalg.norm(changes["ray"], axis=-1))
    if checks["max_ray_px"] > 1e-7:
        raise ValueError("The depth correction changed a projected sensor position")
    return estimates, checks


def rms(x):
    return np.sqrt(np.mean(x**2))


def score_site(trials, estimates, j, sid):
    worn, base, _ = trials
    valid = np.logical_and.reduce([
        b["valid"] & b["sensors"][sid]["valid"]
        & np.isfinite(b["sensors"][sid]["values"][ACC]).all(axis=1)
        for b in trials
    ])
    sl = m.p.longest(valid)
    if sl.stop - sl.start < 2.5 * base["fs"]:
        return []
    target = worn["sensors"][sid]["values"][ACC][sl]
    stacked = np.stack([target, *[x[sl, j] for x in estimates.values()]], axis=1)
    if not np.isfinite(stacked).all():
        raise ValueError("Nonfinite estimate")
    # Same matched interval and rotation fit as study/followup.waveform.
    y, *preds = m.p.band(stacked, base["fs"], 0.1, 6).transpose(1, 0, 2)
    reference_rms = rms(y)
    current_rms = rms(preds[0])
    rows = []
    for method, x in zip(estimates, preds):
        size = rms(x)
        # Give each method the current *video* signal's amplitude to isolate shape.
        matched = x * (current_rms / max(size, 1e-12))
        rows.append(dict(
            method=method, site=m.PART[sid], rmse=f.rmse(x, y),
            amplitude_mae=abs(size - reference_rms), matched_rmse=f.rmse(matched, y),
            predicted_rms=size, worn_rms=reference_rms,
        ))
    return rows


def walking_features(row, worn, routed, estimates):
    """Freeze phase labels and thresholds. Only replace foot accelerations."""
    video = routed | {"sensors": {
        s: v | {"attrs": v["attrs"] | m.virtual_mount(s)}
        for s, v in routed["sensors"].items()
    }}
    phase = compare_pilot.extract(video)
    reference_phase = compare_pilot.extract(worn)
    table, _ = m.p.read(m.OUT / "clips" / (row["clip_id"] + ".pkl"))
    results = []
    for name in ("worn", "current", "ray", "xyz", "travel", "root_ray", "root_xyz"):
        if name == "worn":
            strides, _ = imu.foot_strides(worn, reference_phase)
        else:
            trial = m.p.replace(video, {
                s: {ACC: estimates[name][:, m.SITES.index(s)]} for s in imu.FOOT_SENSORS.values()
            })
            strides, _ = imu.foot_strides(trial, phase)
        for side in imu.FOOT_SENSORS:
            kept = [s for s in strides if s["straight"] and s["side"] == side]
            result = dict(method=name, side=side, strides=len(kept))
            for feature, field in [("gait_speed", "speed_m_s"), ("stride_length", "length_m")]:
                value = np.mean([s[field] for s in kept]) if kept else np.nan
                if name in ("worn", "current"):
                    method = "routed" if name == "current" else name
                    saved = table.loc[
                        (table.method == method) & (table.feature == feature)
                        & (table.side == side) & (table.measure == "mean"), "value"
                    ].item()
                    np.testing.assert_allclose(value, float(saved), rtol=0, atol=1e-8)
                result[feature] = value
            results.append(result)
    return results


def score_clip(row, hz):
    worn, base, routed = f.unpack(row)
    for trial in (worn, routed):
        np.testing.assert_allclose(trial["video_t"], base["video_t"], rtol=0, atol=1e-7)
    estimates, checks = predict(row, base, hz)
    np.testing.assert_array_equal(estimates["current"], values(routed, ACC))
    batch = []
    for j, sid in enumerate(m.SITES):
        batch.extend(score_site((worn, base, routed), estimates, j, sid))
    meta = {k: row[k] for k in ("subject", "clip_id", "task")}
    gait = walking_features(row, worn, routed, estimates) if row["task"] == "walk" else []
    return (meta | checks | {"scored": bool(batch)},
            [meta | r for r in batch], [meta | r for r in gait])


def contrast(x, control):
    d = (x - control).to_numpy()
    rng = np.random.default_rng(SEED)
    boot = rng.choice(d, (5000, len(d)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(delta=d.mean(), low=lo, high=hi, improved=int((d < -1e-10).sum()),
                worse=int((d > 1e-10).sum()))


def summarize(df):
    scores, paired = [], []
    for task, block in df.groupby("task"):
        for site, group in [("all", block), *block.groupby("site")]:
            clips = group.groupby(["subject", "clip_id", "method"])[list(METRICS)].mean()
            people = clips.groupby(["subject", "method"]).mean()
            meta = dict(task=task, site=site, people=group.subject.nunique(),
                        clips=group.clip_id.nunique(), site_clips=sum(group.method == "current"))
            for method, result in people.groupby("method").mean().iterrows():
                scores.append(meta | dict(method=method) | result.to_dict())
            for metric in ("rmse", "amplitude_mae", "matched_rmse"):
                table = people[metric].unstack()
                for method, control in [
                    *((k, "current") for k in table if k != "current"),
                    ("ray", "xyz"), ("ray", "travel"), ("root_ray", "root_xyz"),
                ]:
                    paired.append(meta | dict(metric=metric, method=method, control=control)
                                  | contrast(table[method], table[control]))
    return pd.DataFrame(scores), pd.DataFrame(paired)


def summarize_gait(df):
    results = []
    for metric in ("gait_speed", "stride_length"):
        wide = df.pivot(index=["subject", "clip_id", "side"], columns="method", values=metric)
        common = wide.dropna()
        errors = common.drop(columns="worn").sub(common.worn, axis=0).abs()
        people = errors.groupby(level="subject").mean()
        for name in people:
            results.append(dict(
                feature=metric, method=name, people=len(people), common_feet=len(common),
                worn_feet=wide.worn.count(), paired_feet=wide[["worn", name]].dropna().shape[0],
                mae=people[name].mean(), **contrast(people[name], people.current),
            ))
    return pd.DataFrame(results)


def verify_summary(checks):
    return checks.groupby("task").agg(
        attempted=("clip_id", "size"), scored=("scored", "sum"),
        used_epoch=("epoch", "sum"),
        camera_fits=("camera", "sum"), median_fit_px=("fit_px", "median"),
        max_replay_error=("replay_error", "max"), max_ray_px=("max_ray_px", "max"),
        mean_xyz_shift_px=("xyz_shift_px", "mean"), mean_depth_shift_mm=("depth_shift_mm", "mean"),
    ).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--hz", type=float, default=3)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if args.output.resolve() == HERE and (args.development or args.hz != 3):
        parser.error("Use a separate --output for variant runs")
    cv2.setNumThreads(1)
    cohort = "development" if args.development else "evaluation"
    catalog = f.catalog()
    rows = catalog[catalog.task.isin(TASKS) & (catalog.cohort == cohort)]
    assert not set(rows.subject) & set(catalog[catalog.cohort != cohort].subject)
    checks, data, gait = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (check, batch, features) in enumerate(pool.map(
            partial(score_clip, hz=args.hz), rows.to_dict("records")
        ), 1):
            checks.append(check)
            data.extend(batch)
            gait.extend(features)
            if i % 100 == 0 or i == len(rows):
                print(f"Processed {i}/{len(rows)} clips")
    scores, paired = summarize(pd.DataFrame(data))
    walking = summarize_gait(pd.DataFrame(gait))
    verification = verify_summary(pd.DataFrame(checks))
    print(verification.to_string(index=False))
    print(scores.query("site == 'all'").to_string(index=False))
    print(walking.to_string(index=False))
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, table in [("scores", scores), ("paired", paired), ("coverage", verification),
                            ("gait", walking)]:
        table.to_csv(args.output / (filename + ".csv"), index=False, float_format="%.10g")
    sources = [Path(__file__), HERE / "rays.py", STUDY / "followup.py",
               STUDY / "reconstruct_virtual_imus.py", STUDY.parent / "motion_fusion/fuse_body_and_tracks.py",
               Path(imu.__file__), m.OUT / "virtual_imu_catalog.csv"]
    run = dict(
        cohort=cohort, cutoff_hz=args.hz, seed=SEED, participants=rows.subject.nunique(),
        workers=args.workers, backend="CPU", python=sys.version.split()[0], numpy=np.__version__,
        pandas=pd.__version__, opencv=cv2.__version__, scipy=scipy.__version__,
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    )
    (args.output / "verification.json").write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    main()
