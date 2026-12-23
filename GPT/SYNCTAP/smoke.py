"""Video-only clock experiment and matched replay of the standing lumbar route."""

import json
import platform
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy
from scipy.signal import savgol_filter
from timing import FPS, at, common, estimate, resample

from GPT.GEOMVT.geometry import fundamental, sampson

HERE = Path(__file__).resolve().parent
STUDY = (
    HERE.parents[1]
    / "sensor_reconstruction/track_fusion/experiments/reconstruction/study"
)
sys.path.insert(0, str(STUDY))
from standing_calibration import ACC, LUMBAR, align, f, m

# The study import puts the tracking module on the search path.
# isort: split
from shared.inputs import pose
from walking_imu import walking_trials

from study_paths import TRACKING_CACHE

METHODS = ("recorder", "velocity", "epi_init", "sampson")
RIG_FILE = TRACKING_CACHE / "stage_6_7/results/camera_rigs.json"
BODY = slice(5, 17)
FEET = slice(17, 23)


def view_pair(group, edge, rig):
    rows = group.set_index("camera")
    a, b = edge["a"], edge["b"]
    cams = rig["cameras"]
    F = fundamental(cams[a]["K"], cams[b]["K"], np.array(edge["matrix"]))
    tracks = []
    for cam in (a, b):
        t, xy = pose(rows.loc[cam, "pose"])
        tracks.append((t + rows.loc[cam, "camera_offset_s"], xy))
    return F, *tracks


def fits(F, a, b, start, stop, injected=0.0):
    """Apply injected errors to the input timestamps, before interpolation."""
    grid = np.arange(start, stop, 1 / FPS)
    x = resample(a[0], a[1][:, BODY], grid)
    y = resample(b[0] + injected / FPS, b[1][:, BODY], grid)
    return dict(recorder=0.0, **estimate(F, x, y))


def use(d):
    """Record inability to estimate separately, retaining the recorder in that case."""
    return d if np.isfinite(d) else 0.0


def test_feet(F, a, b, mid, stop, offsets):
    """No joints or frames used for timing fitting enter this comparison."""
    grid = np.arange(mid + 1, stop, 1 / FPS)
    x, y = [resample(t, xy[:, FEET], grid) for t, xy in (a, b)]
    vx, vy = [
        savgol_filter(z, 7, 2, deriv=1, axis=0, mode="constant", cval=np.nan)
        for z in (x, y)
    ]
    t, j = np.where(common(vx, vy))
    if len(t) < 60:
        return []
    scores = []
    for method, raw in (offsets | {"reversed": -offsets["epi_init"]}).items():
        d = use(raw)
        d2, _ = sampson(F, x[t, j], at(y, t, j, d))
        r = np.corrcoef(vx[t, j, 1], at(vy, t, j, d)[:, 1])[0, 1]
        scores.append(
            {
                "method": method,
                "correction_ms": abs(d) * 1000 / FPS,
                "foot_px": np.median(np.sqrt(d2)),
                "vertical_r": r,
                "estimated": np.isfinite(raw),
                "points": len(t),
            }
        )
    return scores


def movement(cameras, rigs):
    transfer = defaultdict(lambda: defaultdict(list))
    native, injected, coverage = [], [], []
    walking = {}
    moving = cameras[cameras.task.ne("sway")]
    for (subject, task, _), group in moving.groupby(["subject", "task", "condition"]):
        rig = rigs.get(subject, {})
        for edge in rig.get("edges", []):
            ca, cb = edge["a"], edge["b"]
            if not edge["accepted"] or not {ca, cb} <= set(group.camera):
                continue
            F, a, b = view_pair(group, edge, rig)
            start, stop = max(a[0][0], b[0][0]), min(a[0][-1], b[0][-1])
            mid = (start + stop) / 2
            end = mid - 1 if task == "walk" else stop
            baseline = fits(F, a, b, start, end)
            coverage.append(
                dict(
                    task=task,
                    pairs=1,
                    **{
                        k: int(np.isfinite(v))
                        for k, v in baseline.items()
                        if k != "recorder"
                    },
                )
            )
            # Transfer a residual relative to each recording's own recorder clock.
            for name, d in baseline.items():
                if np.isfinite(d):
                    transfer[subject, ca, cb][name].append(d)
            if task != "walk":
                continue
            assert subject not in walking
            walking[subject] = (ca, cb, mid + 1, use(baseline["epi_init"]) / FPS)
            held = test_feet(F, a, b, mid, stop, baseline)
            native.extend(dict(subject=subject, **r) for r in held)
            for shift in (-2.5, -1, -0.5, 0.5, 1, 2.5):
                est = fits(F, a, b, start, end, shift)
                for method, d in est.items():
                    # Only the *change* in offset is known. Also report distance
                    # to the unperturbed recorder as an explicitly noisy proxy.
                    delta = use(d) - use(baseline[method])
                    injected.append(
                        {
                            "subject": subject,
                            "method": method,
                            "frames": abs(shift),
                            "change_error_ms": abs(shift + delta) * 1000 / FPS,
                            "recorder_distance_ms": abs(shift + use(d)) * 1000 / FPS,
                            "estimated": np.isfinite(d),
                        }
                    )
    return (
        transfer,
        walking,
        pd.DataFrame(native),
        pd.DataFrame(injected),
        pd.DataFrame(coverage),
    )


def stand_offsets(row, views, rig, transfer):
    """Use direct reference edges only. Never move the reference or bridge components."""
    ref = row["reference_camera"]
    shifts = {k: {} for k in (*METHODS, "quiet_epi_init", "quiet_sampson")}
    for edge in rig.get("edges", []):
        a, b = edge["a"], edge["b"]
        if not edge["accepted"] or ref not in (a, b) or not {a, b} <= set(views.camera):
            continue
        other, sign = (b, 1) if ref == a else (a, -1)
        for k, values in transfer.get((row["subject"], a, b), {}).items():
            if k != "recorder":
                shifts[k][other] = sign * np.median(values) / FPS
        F, x, y = view_pair(views, edge, rig)
        local = fits(F, x, y, row["paired_start_s"], row["paired_end_s"])
        for k in ("epi_init", "sampson"):
            if np.isfinite(local[k]):
                shifts["quiet_" + k][other] = sign * local[k] / FPS
    return shifts


def replay(row, rig, transfer, gain):
    root, views = m.cameras(row)
    shifts = stand_offsets(row, views, rig, transfer)
    paths = m.p.view_paths(
        row,
        frames=views,
        background_root=root,
        track_folder=m.TRACKING,
        trackers=("alltracker",),
    )[LUMBAR]
    worn, base, routed = f.unpack(row)
    _, kin = m.fusion.body(row)
    fs = base["fs"]
    valid = np.ones(len(base["video_t"]), dtype=bool)
    for trial in (worn, base, routed):
        np.testing.assert_allclose(base["video_t"], trial["video_t"], atol=1e-7, rtol=0)
        sensor = trial["sensors"][LUMBAR]
        valid &= (
            trial["valid"] & sensor["valid"] & np.isfinite(sensor["values"][ACC]).all(1)
        )
    sl = m.p.longest(valid)
    assert sl.stop - sl.start >= 2.5 * fs
    target = m.p.band(worn["sensors"][LUMBAR]["values"][ACC][sl], fs, 0.1, 6)
    exported = routed["sensors"][LUMBAR]["values"][ACC][sl]
    records = []
    for method, shift in shifts.items():
        # Feed cached tracks back through the actual fusion (including support
        # masks and frequency gains) without changing the archive or the router.
        shifted = [
            (cam, w, t + shift.get(cam, 0.0), *rest) for cam, w, t, *rest in paths
        ]
        with patch.object(m.p, "view_paths", return_value={LUMBAR: shifted}):
            parts = m.displacement(row, base, kin, root, views)
        prediction = m.tilt_values(base, parts, {LUMBAR: gain})
        x = prediction["sensors"][LUMBAR]["values"][ACC][sl]
        changed = [abs(shift[v[0]]) for v in paths if v[0] in shift]
        if not changed:
            np.testing.assert_allclose(x, exported, rtol=0, atol=1e-7)
        est = m.p.band(x, fs, 0.1, 6)
        aligned = align(est, target)
        records.append(
            {
                "subject": row["subject"],
                "condition": row["condition"],
                "clip": row["clip_id"],
                "method": method,
                "applied": bool(changed),
                "correction_ms": 1000 * max(changed, default=0.0),
                "rmse": np.sqrt(np.mean((aligned - target) ** 2)),
                "correlation": np.corrcoef(aligned.ravel(), target.ravel())[0, 1],
                "amplitude_error": abs(
                    np.sqrt(np.mean(est**2)) - np.sqrt(np.mean(target**2))
                ),
            }
        )
    return records


def paired(frame, metrics, scope):
    """Equal people, averaging clips per eye condition first if applicable."""
    keys = ["method", "subject"]
    people = (
        frame.groupby(keys + ["condition"])[metrics].mean().groupby(level=keys).mean()
        if "condition" in frame
        else frame.groupby(keys)[metrics].mean()
    )
    for metric in metrics:
        table = people[metric].unstack("method")
        assert np.isfinite(table.values).all()
        for method in table:
            diff = (table[method] - table.recorder).to_numpy()
            low, high = np.quantile(
                np.random.default_rng(20150)
                .choice(diff, (5000, len(diff)))
                .mean(axis=1),
                [0.025, 0.975],
            )
            better = (
                diff > 1e-10
                if metric in ("vertical_r", "correlation")
                else diff < -1e-10
            )
            yield {
                "scope": scope,
                "method": method,
                "metric": metric,
                "people": len(diff),
                "clips": len(frame[frame.method == method]),
                "mean": table[method].mean(),
                "delta": diff.mean(),
                "low": low,
                "high": high,
                "improved": better.sum(),
                "tied": (np.abs(diff) <= 1e-10).sum(),
            }


def summarize(native, injected, coverage, standing):
    support = coverage.groupby("task").sum().reset_index()
    changes = (
        injected.groupby(["method", "frames"])
        .agg(
            trials=("estimated", "size"),
            estimated=("estimated", "sum"),
            mae_ms=("change_error_ms", "mean"),
            median_ms=("change_error_ms", "median"),
            mean_distance_to_recorder_ms=("recorder_distance_ms", "mean"),
        )
        .reset_index()
    )
    walks = pd.DataFrame(paired(native, ["foot_px", "vertical_r"], "second_half"))
    moves = (
        native.groupby("method")
        .agg(estimated=("estimated", "sum"), median_abs_ms=("correction_ms", "median"))
        .reset_index()
    )
    walks = walks.merge(moves, on="method")
    metrics = ["rmse", "correlation", "amplitude_error"]
    comparisons = list(paired(standing, metrics, "all"))
    for method, g in standing[standing.applied].groupby("method"):
        subset = standing[
            standing["clip"].isin(g["clip"])
            & standing.method.isin(["recorder", method])
        ]
        comparisons.extend(paired(subset, metrics, method + "_applied"))
    sway = pd.DataFrame(comparisons)
    applied = (
        standing[standing.applied]
        .groupby("method")
        .agg(
            clips=("clip", "size"),
            people=("subject", "nunique"),
            median_abs_ms=("correction_ms", "median"),
        )
        .reset_index()
    )
    for name, frame in [
        ("motion_support", support),
        ("injections", changes),
        ("walking", walks),
        ("standing_support", applied),
        ("standing", sway),
    ]:
        print(name)
        print(
            frame[frame.metric.eq("rmse")].round(7).to_string(index=False)
            if name == "standing"
            else frame.round(6).to_string(index=False)
        )
        frame.to_csv(HERE / (name + ".csv"), index=False)


def main():
    print(
        platform.system(),
        platform.machine(),
        platform.python_version(),
        np.__version__,
        scipy.__version__,
        pd.__version__,
        flush=True,
    )
    rigs = json.loads(RIG_FILE.read_text())
    catalog = f.catalog().query("cohort=='evaluation'")
    cameras = pd.concat([m.cameras(r)[1] for r in catalog.to_dict("records")])
    keys = ["subject", "task", "condition", "camera"]
    assert cameras.groupby(keys).pose.nunique().max() == 1
    assert cameras.groupby(keys).camera_offset_s.agg(np.ptp).max() < 1e-6
    transfer, walking, native, injected, coverage = movement(
        cameras.drop_duplicates(keys), rigs
    )
    print(
        "Moving recording pairs",
        len(coverage),
        "walks tested",
        native.subject.nunique(),
        "shift tests per method",
        len(injected) // len(METHODS),
        flush=True,
    )
    assert injected.subject.nunique() == coverage.task.eq("walk").sum()
    assert len(native) == (len(METHODS) + 1) * native.subject.nunique()
    print(
        "Walks without 60 held-out foot points",
        injected.subject.nunique() - native.subject.nunique(),
    )
    dynamic = walking_trials(catalog, walking)
    print(
        "Scored walking sites", int(dynamic[dynamic.method.eq("recorder")].sites.sum())
    )
    results = pd.DataFrame(paired(dynamic, ["rmse"], "walking"))
    print(results.to_string(index=False))
    results.to_csv(HERE / "walking_imu.csv", index=False)
    calibration = pd.read_csv(m.OUT / "calibration.csv", dtype={"sensor": str})
    assert not set(calibration.subject) & set(catalog.subject)
    gain = (
        calibration[calibration.sensor.eq(LUMBAR)]
        .groupby("subject")
        .ratio.median()
        .median()
    )
    standing = []
    sway = catalog.query("task=='sway'")
    for i, row in enumerate(sway.to_dict("records"), 1):
        standing.extend(replay(row, rigs.get(row["subject"], {}), transfer, gain))
        if i % 15 == 0 or i == len(sway):
            print(
                "Verified standing clips", i, "of", len(sway), "gain", gain, flush=True
            )
    summarize(native, injected, coverage, pd.DataFrame(standing))


if __name__ == "__main__":
    main()
