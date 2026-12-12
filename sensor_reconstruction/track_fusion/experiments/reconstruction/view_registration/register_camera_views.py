"""Replace root travel with registered multi-view pelvis and shoulder observations.

Corrected 8 December 2026. The first version stopped the step on a median over five development TUG clips of
which four had no multi-camera path: their scores were the baseline, so the stop rule tested the baseline.
Now every clip keeps three scores on the same samples (path, baseline, Stage 9 route). The stop rule uses only
clips that have a path, and it is applied only when at least 3 development people have one. Otherwise the
step is "not decidable" on the development people, and the remaining clips are run and reported as exploratory.
"""

import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *
import cv2
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation
from camera_geometry.smoother import register
from shared.inputs import pose
from itertools import combinations

RIG = json.loads((TRACKING_CACHE / "stage_6_7/results/camera_rigs.json").read_text())


def job(row):
    cv2.setNumThreads(1)
    t = np.arange(row["paired_start_s"], row["paired_end_s"], 1 / 30)
    views = []
    rig = RIG.get(row["subject"], {}).get("cameras", {})
    meta = {k: row[k] for k in CLIP_KEYS}
    candidates = MAN[
        (MAN.clip_id == row["clip_id"])
        & MAN.camera_offset_s.notna()
        & MAN.camera.isin(rig)
        & MAN.status.ne("missing_pose_or_video")
    ]
    for v in candidates.itertuples():
        vt, xy = pose(v.pose)
        vt += v.camera_offset_s
        idx = np.searchsorted(vt, t).clip(0, len(vt) - 1)
        idx -= abs(vt[np.maximum(0, idx - 1)] - t) < abs(vt[idx] - t)
        pts = xy[idx].copy()
        pts[abs(t - vt[idx]) > 0.04] = np.nan
        views.append(dict(row=v, t=t, xy=pts))
    with np.load(Path(row["clip"]) / "simulation/kinematics.npz") as f:
        kin = {k: f[k] for k in ["times", "joints"]}
    scale = (
        row["height_m"] / row["mesh_height_m"]
        if np.isfinite(row["height_m"] * row["mesh_height_m"])
        else 1.0
    )
    poses, quality = register(views, kin, rig, scale) if views else ({"rig": {}}, [])
    accepted = {v["camera"] for v in quality if v["geometry"] == "rig" and v["usable"]}
    paths = []
    multi = np.zeros(len(t), bool)
    for a, b in combinations(views, 2):
        ca, cb = a["row"].camera, b["row"].camera
        if rig[ca]["anchor"] != rig[cb]["anchor"]:
            continue
        points = [v["xy"][:, [11, 12, 5, 6]].astype(float) for v in [a, b]]
        ok = np.isfinite(points).all((0, 3))
        multi |= ok[:, :2].all(1) & ok[:, 2:].all(1)
        if ca not in accepted or cb not in accepted or not ok.any():
            continue
        P = [K @ H[:3] for H, K in [poses["rig"][c] for c in [ca, cb]]]
        h = cv2.triangulatePoints(*P, points[0][ok].T, points[1][ok].T).T
        xyz = h[:, :3] / h[:, 3:]
        for mat, px in zip(P, points):
            uv = np.column_stack([xyz, np.ones(len(xyz))]) @ mat.T
            err = np.linalg.norm(uv[:, :2] / uv[:, 2:] - px[ok], axis=1)
            xyz[(uv[:, 2] <= 0.25) | (err > 12)] = np.nan
        path = np.full((*ok.shape, 3), np.nan)
        path[ok] = xyz
        paths.append(path)
    result = meta | dict(
        checked_views=len(views),
        overlap_s=multi.sum() / 30,
        registered=len(accepted),
        triangulated_s=0.0,
        used_seconds=0.0,
        score=np.nan,
    )
    if not paths:
        return result
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        observed = np.nanmedian(paths, axis=0)
        coarse = interp(t, kin["times"], kin["joints"][:, [1, 2, 16, 17]]) * scale
        delta = np.nanmedian(observed - coarse, axis=1)
    good = np.isfinite(delta).all(1)
    result["triangulated_s"] = good.sum() / 30
    # Restrict derivatives to continuously observed multi-view paths.
    corr = np.zeros_like(delta)
    used = np.zeros(len(t), bool)
    for sl in available_runs(good):
        if sl.stop - sl.start < 30:
            continue
        path = sosfiltfilt(butter(3, 2, fs=30, output="sos"), delta[sl], axis=0)
        corr[sl] = np.gradient(np.gradient(path, 1 / 30, axis=0), 1 / 30, axis=0)
        used[sl.start + 5 : sl.stop - 5] = True
    if not used.any():
        return result
    ts = trials(row)
    base = ts["baseline"]
    native = base["video_t"]
    add = interp(native, t, corr)
    mask = np.interp(native, t, used.astype(float), left=0, right=0) > 0.999
    changes = {}
    for s, v in base["sensors"].items():
        vals = v["values"]
        R = Rotation.from_quat(vals["Orientation"][:, [1, 2, 3, 0]])
        changes[s] = {
            "Accelerometer": vals["Accelerometer"] + mask[:, None] * R.inv().apply(add)
        }
    trial = replace(base, changes)
    # Score the three routes only where the path exists, so the comparison is on the same samples.
    inside = {
        name: x | dict(valid=x["valid"] & mask)
        for name, x in [
            ("real", ts["real"]),
            ("path", trial),
            ("baseline", base),
            ("prior", ts["cotracker"]),
        ]
    }
    score = pd.DataFrame(signal_scores(meta, inside.pop("real"), inside))
    if score.empty:
        # The path covers too few valid worn-IMU samples to be scored.
        return result | dict(used_seconds=mask.sum() / base["fs"])
    z = score.query(
        "sensor=='6360' and signal=='Accelerometer' and band=='slow'"
    ).set_index("method")
    if "path" not in z.index:
        return result | dict(used_seconds=mask.sum() / base["fs"])
    result.update(
        score=z.at["path", "waveform_share"],
        baseline=z.at["baseline", "waveform_share"],
        prior=z.at["prior", "waveform_share"],
        used_seconds=mask.sum() / base["fs"],
    )
    dump(cache(6, row), changes)
    if row["task"] == "walk":
        w = pd.concat(
            [
                features(row, m, v)
                for m, v in [
                    ("real", ts["real"]),
                    ("prior", ts["cotracker"]),
                    ("path", trial),
                ]
            ]
        )
        w[w.feature.isin(["gait_speed", "gait_acceleration_rms"])].to_csv(
            STAGES[6] / (row["clip_id"] + ".csv"), index=False
        )
    return result


def main():
    x = catalog().query("task in ['walk','tug']")
    # Coverage is measured for the full catalogue before applying the development gate.
    cov = []
    for row in x.to_dict("records"):
        rig = RIG.get(row["subject"], {}).get("cameras", {})
        overlap = []
        for v in MAN[
            (MAN.clip_id == row["clip_id"])
            & MAN.camera_offset_s.notna()
            & MAN.camera.isin(rig)
            & MAN.status.ne("missing_pose_or_video")
        ].itertuples():
            with h5py.File(v.pose) as f:
                t = f["timestamps"][:] + v.camera_offset_s
                ok = f["track_id"][:] >= 0
            grid = np.arange(row["paired_start_s"], row["paired_end_s"], 1 / 30)
            ix = np.searchsorted(t, grid).clip(0, len(t) - 1)
            overlap.append(
                (rig[v.camera]["anchor"], (abs(t[ix] - grid) < 0.045) & ok[ix])
            )
        seconds = max(
            (
                np.sum(np.sum([v for a, v in overlap if a == anchor], axis=0) >= 2) / 30
                for anchor, _ in overlap
            ),
            default=0.0,
        )
        cov.append({k: row[k] for k in CLIP_KEYS} | dict(synced_rig_overlap_s=seconds))
    pd.DataFrame(cov).to_csv(STAGES[6] / "coverage.csv", index=False)
    dev = x.query("cohort=='development' and task=='tug'")
    p = pd.DataFrame(pool_map(job, dev.to_dict("records"), 5))
    p.to_csv(STAGES[6] / "development.csv", index=False)
    covered = p[p.score.notna()]
    people = covered.subject.nunique()
    median = covered.score.median() if people else np.nan
    decision = (
        "not_decidable" if people < 3 else "stop" if median < 0.25 else "continue"
    )
    record = dict(
        development_tug_clips=len(p),
        development_people_with_path=int(people),
        development_median_path_score=None if not people else float(median),
        development_baseline_same_samples=None
        if not people
        else float(covered.baseline.median()),
        development_stage9_same_samples=None
        if not people
        else float(covered.prior.median()),
        development_decision=decision,
        rule="stop if the median path score is below 0.25 on at least 3 development people with a path",
    )
    print(record, flush=True)
    if decision != "stop":
        rest = x[~x.clip_id.isin(dev.clip_id)]
        a = pd.DataFrame(pool_map(job, rest.to_dict("records"), 12))
        a["clip_seconds"] = a.clip_id.map(
            (x.paired_end_s - x.paired_start_s).set_axis(x.clip_id)
        )
        a.to_csv(STAGES[6] / "evaluation.csv", index=False)
        rows = []
        for (task, cohort), g in a.groupby(["task", "cohort"]):
            got = g[g.score.notna()]
            rows.append(
                dict(
                    task=task,
                    cohort=cohort,
                    clips=len(g),
                    people=g.subject.nunique(),
                    clips_with_path=len(got),
                    people_with_path=got.subject.nunique(),
                    median_seconds_with_path=got.used_seconds.median(),
                    share_of_clip=(got.used_seconds / got.clip_seconds).median(),
                    path=got.groupby("subject").score.median().median(),
                    baseline=got.groupby("subject").baseline.median().median(),
                    stage9=got.groupby("subject").prior.median().median(),
                    path_better_than_baseline=int(
                        (
                            got.groupby("subject").score.median()
                            > got.groupby("subject").baseline.median()
                        ).sum()
                    ),
                )
            )
        summary = pd.DataFrame(rows)
        summary.to_csv(STAGES[6] / "summary.csv", index=False)
        print(summary.round(3).to_string(index=False), flush=True)
        tug = summary.query("task=='tug' and cohort=='evaluation'")
        n = int(tug.people_with_path.iloc[0])
        # Fewer than 3 people cannot test a rule written for 34. The path is also compared with the baseline on the same samples.
        result = (
            "not_testable" if n < 3 else "pass" if tug.path.iloc[0] >= 0.40 else "miss"
        )
        record.update(
            evaluation_tug_people=int(tug.people.iloc[0]),
            evaluation_tug_people_with_path=n,
            evaluation_tug_median_path_score=float(tug.path.iloc[0]) if n else None,
            evaluation_tug_baseline_same_samples=float(tug.baseline.iloc[0])
            if n
            else None,
            evaluation_tug_stage9_same_samples=float(tug.stage9.iloc[0]) if n else None,
            evaluation_people_where_path_beats_baseline=int(
                tug.path_better_than_baseline.iloc[0]
            ),
            evaluation_result=result,
            label="exploratory: the development people could not decide this step",
        )
        walk = sorted(STAGES[6].glob("*_walk*.csv")) or [
            f
            for f in STAGES[6].glob("*.csv")
            if f.name
            not in [
                "coverage.csv",
                "development.csv",
                "evaluation.csv",
                "summary.csv",
                "walking.csv",
            ]
        ]
        if walk:
            w = pd.concat(pd.read_csv(f) for f in walk)
            wide = (
                w.pivot_table(
                    index=["subject", "cohort", "feature", "sensors", "side"],
                    columns="method",
                    values="value",
                )
                .reset_index()
                .dropna(subset=["real", "path", "prior"])
            )
            wide["path_error"] = (wide.path - wide.real).abs()
            wide["stage9_error"] = (wide.prior - wide.real).abs()
            wide.to_csv(STAGES[6] / "walking.csv", index=False)
            print(
                wide.groupby(["cohort", "feature"])[["path_error", "stage9_error"]]
                .agg(["median", "size"])
                .round(3)
                .to_string(),
                flush=True,
            )
    (STAGES[6] / "decision.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    import h5py

    main()
