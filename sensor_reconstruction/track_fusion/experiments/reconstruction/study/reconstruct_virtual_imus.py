"""Four video-derived pathways and participant-held-out, per-signal waveform-loss routing."""

from study_paths import PAPER_OUTPUT

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# Load the project's full IMU extractor before the archived reconstruction imports its older copy.
sys.path.insert(0, str(HERE.parents[4] / "movement_features/main_code"))
import extract_imu_features as extractor

sys.path.insert(0, str(HERE.parent))
import fusion_workflow as p
import simulate_track_imu as run
from motion import SWAY_EDGES
from importlib.util import spec_from_file_location, module_from_spec
from shared.evaluation import normalize_feature_ids
from shared.inputs import STORAGE


def module(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fusion = module("paper_fusion", p.STAGE_CODE[7] / "fuse_body_and_tracks.py")
standing = module(
    "paper_standing_measures", p.STAGE_CODE[4] / "evaluate_standing_features.py"
)
router = module("paper_router", p.ROOT / "expected_loss/loss_regression.py")
OUT = PAPER_OUTPUT
REC = OUT / "recovery"
TRACKING = OUT / "tracking"
SITES = list(p.PARTS)
PATHS = ["body", "tracks", "frozen", "tilt"]
SIGNALS = ["Accelerometer", "Gyroscope"]
PART = {
    "6360": "lumbar",
    "7490": "sternum",
    "7507": "forehead",
    "6306": "thigh",
    "6307": "thigh",
    "7450": "shank",
    "7464": "shank",
    "7469": "foot",
    "7452": "foot",
    "7457": "upper_arm",
    "7461": "upper_arm",
    "7468": "forearm",
    "7467": "forearm",
    "7449": "hand",
    "7445": "hand",
}
BANDS = [lo for lo, hi in fusion.BANDS]
INPUTS = (
    [
        f"{a}_{lo:.1f}"
        for a in ("movement", "disagreement", "fine_noise")
        for lo in BANDS
    ]
    + ["cameras"]
    + ["part_" + s for s in sorted(set(PART.values()))]
)


def catalog(include_bouts=False):
    rows = pd.concat([p.catalog(), pd.read_csv(REC / "catalog.csv")], ignore_index=True)
    extended = pd.read_csv(REC / "long_chair/catalog.csv")
    replaced = set(extended.supersedes.str.split("|", regex=False).explode())
    rows = pd.concat([rows[~rows.clip_id.isin(replaced)], extended], ignore_index=True)
    if include_bouts:
        replacements = pd.read_csv(REC / "bouts/extension_decisions.csv")
        previous = (
            replacements.loc[replacements.accepted, "supersedes"]
            .str.split("|", regex=False)
            .explode()
        )
        rows = rows[~rows.clip_id.isin(previous)]
        rows = pd.concat(
            [rows, pd.read_csv(REC / "bouts/catalog.csv")], ignore_index=True
        )
    return rows


@lru_cache(None)
def manifest(root):
    return pd.read_csv(root / "manifest.csv").query("status == 'ready'")


def cameras(row):
    root = REC if row["clip_id"].startswith("recover_") else p.RUN
    if row["clip_id"].startswith("long_chair_"):
        root = REC / "long_chair"
    if row["clip_id"].startswith("bout_"):
        root = REC / "bouts"
        key = row["clip_id"].rsplit("_", 1)[0]
        views = json.loads((root / "receipts" / (key + ".json")).read_text())["views"]
        frames = pd.DataFrame(
            [
                v
                for v in views
                if v["clip_id"] == row["clip_id"] and v["status"] == "ready"
            ],
            columns=p.MAN.columns,
        )
    else:
        frame = manifest(root)
        frames = frame[frame.clip_id == row["clip_id"]]
    if row["subject"] == "Sub006" and row["task"] in ("tug", "sit_to_stand"):
        frames = frames[frames.camera != "ch2"]
    for view in frames.view_id:
        if not (TRACKING / (view + ".npz")).is_file():
            raise FileNotFoundError(f"AllTracker output missing for {view}")
    return root, frames


@lru_cache(None)
def noise_shares():
    table = pd.read_csv(
        p.STAGES[2] / "single_camera_noise_settings.csv", dtype={"sensor": str}
    ).query("tracker == 'alltracker'")
    return table.pivot(index="sensor", columns="band", values="share")


def displacement(row, base, kin, root, frames):
    t = base["video_t"]
    views = p.view_paths(
        row,
        frames=frames,
        background_root=root,
        track_folder=TRACKING,
        trackers=("alltracker",),
    )
    floor = np.median(
        np.minimum(kin["7469_position"][:, 2], kin["7452_position"][:, 2])
    )
    parts = {}
    for sid, vv in views.items():
        if not vv:
            continue
        weights = np.array([v[1] for v in vv])
        masks = np.stack([(t >= v[2][0]) & (t <= v[2][-1]) for v in vv])
        support = masks.any(0)
        if support.mean() < 0.75:
            continue
        paths = np.stack([p.interp(t, v[2], v[3][0]) for v in vv])
        active = masks * weights[:, None]
        fused = np.einsum("ct,cti->ti", active, paths) / np.maximum(
            active.sum(0)[:, None], 1.0e-20
        )
        estimates, pair_weights = [], []
        for i, a in enumerate(vv):
            for b in vv[:i]:
                overlap = (a[2] >= b[2][0]) & (a[2] <= b[2][-1])
                if overlap.sum() < 24:
                    continue
                fs = 1 / np.median(np.diff(a[2]))
                x, y = a[3][0][overlap], p.interp(a[2][overlap], b[2], b[3][0])
                estimates.append(
                    p.powers(x - y, fs)
                    / np.maximum(p.powers(x, fs) + p.powers(y, fs), 1.0e-20)
                )
                pair_weights.append(a[1] * b[1])
        if estimates:
            frac = np.clip(np.average(estimates, axis=0, weights=pair_weights), 0, 1)
            effective = weights.sum() ** 2 / (weights @ weights)
            frac = frac / np.maximum(effective * (1 - frac) + frac, 1.0e-12)
        else:
            table = noise_shares()
            frac = table.reindex([sid]).iloc[0].fillna(table.median()).to_numpy()
        ft = np.fft.rfft(fused, axis=0)
        hz = np.fft.rfftfreq(len(t), 1 / base["fs"])
        for j, (lo, hi) in enumerate(p.BINS):
            ft[(hz >= lo) & (hz < hi)] *= np.sqrt(1 - frac[j])
        lever = max(0.16, np.median(kin[sid + "_position"][:, 2]) - floor)
        parts[sid] = lever, support, np.fft.irfft(ft, n=len(t), axis=0)
    return parts


def tilt_values(base, parts, gains):
    t = base["video_t"]
    changes = {
        s: p.standing_values(
            base["sensors"][s]["values"], None, 1.0, np.diff(t), 1.0, foot=True
        )
        for s in p.FEET.values()
    }
    for sid, (height, mask, x) in parts.items():
        orig = base["sensors"][sid]["values"]
        # Avoid differentiating steps into zero at the edges of camera support.
        # Only supported samples are used in the result below.
        if not mask.all():
            x = p.interp(t, t[mask], x[mask])
        values = p.standing_values(orig, x, height, np.diff(t), gains.get(sid, 1.0))
        changes[sid] = {
            k: np.where(mask[:, None], v, orig[k]) for k, v in values.items()
        }
    return p.replace(base, changes)


GAIN_COLUMNS = [f"gain_{lo:g}_{hi:g}" for lo, hi in zip(SWAY_EDGES, SWAY_EDGES[1:])]


def band_ratios(estimated, measured, fs):
    """Development-only ratios of vector RMS in each frequency band."""
    n = len(estimated)
    hz = np.fft.rfftfreq(n, 1 / fs)
    waves = np.stack([estimated, measured], axis=1)
    waves = (waves - waves.mean(axis=0)) * np.hanning(n)[:, None, None]
    power = np.abs(np.fft.rfft(waves, axis=0) / n) ** 2
    ratios = {}
    for key, lo, hi in zip(GAIN_COLUMNS, SWAY_EDGES, SWAY_EDGES[1:]):
        predicted, target = np.sqrt(power[(hz >= lo) & (hz < hi)].sum(axis=(0, 2)))
        ratios[key] = target / predicted if predicted > 1e-7 else np.nan
    return ratios


def gain_map(table, prefix=""):
    cols = [prefix + key for key in GAIN_COLUMNS]
    return dict(zip(table.index, table[cols].fillna(1.0).to_numpy()))


def fit_gains(calibration):
    medians = (calibration.groupby(["subject", "sensor"])[GAIN_COLUMNS].median()
               .groupby("sensor").median().clip(lower=0.15))
    return gain_map(medians)


def calibration(row):
    assert row["cohort"] == "development" and row["task"] == "sway"
    base, real = p.original(row), p.original(row, "real")
    _, kin = fusion.body(row)
    root, frames = cameras(row)
    parts = displacement(row, base, kin, root, frames)
    est = tilt_values(base, parts, {})
    rows = []
    for sid, (_, mask, _) in parts.items():
        actual = real["sensors"][sid]
        sl = p.longest(
            mask
            & real["valid"]
            & base["valid"]
            & actual["valid"]
            & base["sensors"][sid]["valid"]
        )
        if sl.stop - sl.start < 4 * base["fs"]:
            continue
        x = est["sensors"][sid]["values"]["Accelerometer"][sl]
        y = actual["values"]["Accelerometer"][sl]
        rows.append(dict(subject=row["subject"], clip_id=row["clip_id"], sensor=sid)
                    | band_ratios(x, y, base["fs"]))
    return rows


def predictors(records):
    if not records:
        return pd.DataFrame(columns=["sensor", *INPUTS, "mv"])
    r = pd.DataFrame(records).query("quantity == 'position'")
    mat = r.pivot(
        index="sensor", columns="lo", values=["movement", "disagreement", "fine_noise"]
    )
    mat.columns = [f"{a}_{lo:.1f}" for a, lo in mat.columns]
    mat = np.log10(mat.clip(lower=1.0e-5))
    mat["cameras"] = r.groupby("sensor").cameras.mean()
    for site in sorted(set(PART.values())):
        mat["part_" + site] = (mat.index.map(PART) == site).astype(float)
    mat = mat.reindex(columns=INPUTS).dropna()
    mat["mv"] = 0.5 * np.log10((10 ** mat.filter(regex="^movement_")).pow(2).sum(1))
    return mat.reset_index()


def clip_paths(row):
    name = row["clip_id"]
    dest = OUT / "work" / (name + ".pkl")
    if dest.exists():
        return
    root, frames = cameras(row)
    base = p.original(row)
    real = p.original(row, "real")
    np.testing.assert_array_equal(base["time_us"], real["time_us"])
    assert set(base["sensors"]) == set(SITES)
    t = base["video_t"]
    grid = np.arange(t[0], t[-1] + 1.0e-7, 1 / 30)
    raw, kin = fusion.body(row)
    views = fusion.observations(
        row, raw, kin, grid, frames, root, TRACKING, ("alltracker",)
    )
    model = fusion.settings()
    corr, bones, _, records = fusion.solve(
        views, kin, grid, "alltracker", name, "fine", model
    )
    tracks = p.replace(base, fusion.reconstruct(base, kin, grid, corr, bones))
    still = {
        k: v
        if k in ("times", "joints")
        else np.broadcast_to(np.median(v, axis=0), v.shape).copy()
        for k, v in kin.items()
    }
    static = p.replace(
        base,
        {
            s: p.standing_values(
                base["sensors"][s]["values"], None, 1.0, np.diff(t), 1.0, foot=True
            )
            for s in SITES
        },
    )
    corr, bones, _, _ = fusion.solve(
        views, still, grid, "alltracker", name, "fine", model
    )
    frozen = p.replace(static, fusion.reconstruct(static, still, grid, corr, bones))
    cal = pd.read_csv(OUT / "calibration.csv", dtype={"sensor": str})
    gains = fit_gains(cal[cal.subject != row["subject"]])
    parts = displacement(row, base, kin, root, frames)
    tilt = tilt_values(base, parts, gains)
    trials = dict(body=base, tracks=tracks, frozen=frozen, tilt=tilt)
    signals = {
        k: {s: v["values"].copy() for s, v in trial["sensors"].items()}
        for k, trial in trials.items()
    }
    x = predictors(records)
    obs = []
    for site in SITES:
        for signal in SIGNALS:
            worn = real["sensors"].get(site)
            if worn is None:
                continue
            vals = [worn["values"][signal], *[signals[m][site][signal] for m in PATHS]]
            support = (
                real["valid"]
                & worn["valid"]
                & base["valid"]
                & base["sensors"][site]["valid"]
            )
            sl = p.longest(support & np.isfinite(np.stack(vals)).all((0, 2)))
            if sl.stop - sl.start < 2.5 * base["fs"]:
                continue
            waves = p.band(
                np.stack([a[sl] for a in vals], axis=1), base["fs"], 0.1, 6.0
            )
            from shared.evaluation import held_half_share

            shares = [
                held_half_share(waves[:, i + 1], waves[:, 0]) for i in range(len(PATHS))
            ]
            if np.isfinite(shares).all():
                obs.append(
                    dict(sensor=site, signal=signal)
                    | {
                        "L_" + m: float(np.clip(1 - v, 0, 2))
                        for m, v in zip(PATHS, shares)
                    }
                )
    meta = {k: row[k] for k in p.CLIP_KEYS}
    design = x.assign(
        **meta, tilt_supported=x.sensor.isin(set(parts) | set(p.FEET.values()))
    )
    p.dump(
        dest,
        (
            signals,
            design,
            pd.DataFrame(obs, columns=["sensor", "signal", *["L_" + m for m in PATHS]]),
        ),
    )


def route_fold(job):
    held, training = job
    fitted = []
    for sig in SIGNALS:
        train = TRAIN[(TRAIN.signal == sig) & TRAIN.subject.isin(training)]
        test = VIDEO[(VIDEO.signal == sig) & VIDEO.subject.isin(held)].copy()
        assert not set(train.subject) & set(test.subject) and set(train.subject) == set(
            training
        )
        kind, risk = router.choose_kind(train, INPUTS, PATHS)
        pred = router.fit(kind, train, INPUTS, PATHS)(test)
        # The pendulum candidate already uses the body where no tilt can be observed.
        pred[~test.tilt_supported.to_numpy(bool), PATHS.index("tilt") - 1] = 0.0
        test["pathway"] = np.array(PATHS)[router.route(pred)]
        test["router"] = kind
        test["training_subjects"] = ",".join(sorted(training))
        fitted.append(
            test[
                [
                    "clip_id",
                    "subject",
                    "sensor",
                    "signal",
                    "pathway",
                    "router",
                    "training_subjects",
                ]
            ]
        )
    return pd.concat(fitted, ignore_index=True)


def set_data(train, video):
    global TRAIN, VIDEO
    TRAIN, VIDEO = train, video


def route(rows, workers, output):
    training, video = [], []
    for row in rows:
        _, x, losses = p.read(OUT / "work" / (row["clip_id"] + ".pkl"))
        training.append(x.merge(losses, on="sensor"))
        video.extend(x.assign(signal=sig) for sig in SIGNALS)
    train, xx = (
        pd.concat(training, ignore_index=True),
        pd.concat(video, ignore_index=True),
    )
    ev = {r["subject"] for r in rows if r["cohort"] == "evaluation"}
    dev = {r["subject"] for r in rows if r["cohort"] == "development"}
    assert len(ev) == 35 and len(dev) == 5 and not ev & dev
    jobs = [([s], sorted(ev - {s})) for s in sorted(ev)] + [(sorted(dev), sorted(ev))]
    with ProcessPoolExecutor(
        workers, initializer=set_data, initargs=(train, xx)
    ) as pool:
        predictions = pd.concat(pool.map(route_fold, jobs), ignore_index=True)
    grid = pd.DataFrame(
        [
            {k: r[k] for k in p.CLIP_KEYS} | dict(sensor=s, signal=sig)
            for r in rows
            for s in SITES
            for sig in SIGNALS
        ]
    )
    routed = grid.merge(
        predictions,
        on=["subject", "clip_id", "sensor", "signal"],
        how="left",
        validate="one_to_one",
    )
    routed["router"] = routed.router.fillna("insufficient track support")
    routed["pathway"] = routed.pathway.fillna("body")
    routed.to_csv(output / "routes.csv.gz", index=False)


@lru_cache(None)
def virtual_mount(site):
    from preprocessing.imu.preprocess_imu import (
        MOUNTING,
        body_frame,
        forward_candidates,
    )

    frame, _, _ = body_frame(
        np.asarray(MOUNTING[site]["up"]), forward_candidates(site, False)
    )
    return dict(
        R_body_from_sensor=frame,
        flipped=False,
        frame_source="WIMUSim nominal anatomical axes; no worn calibration",
    )


def write_signal(path, row, trial, route):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp.h5")
    with h5py.File(row["simulated_imu"]) as src, h5py.File(temp, "w") as h:
        h.attrs.update(dict(src.attrs))
        h.attrs.update(
            imu_source=str(path),
            reconstruction="AllTracker four-candidate waveform-loss router",
            source_body=str(row["simulated_imu"]),
            status="virtual_imu",
            clip_id=row["clip_id"],
        )
        g = h.create_group("Native")
        ids = np.searchsorted(src["Native/Time"][:], trial["time_us"])
        np.testing.assert_array_equal(src["Native/Time"][:][ids], trial["time_us"])
        for k in ("Time", "timestamps", "u", "valid"):
            g[k] = src["Native/" + k][:][ids]
        with h5py.File(row["real_aligned_imu"]) as ref:
            ref_t = ref["Native/Time"][:]
            samples = np.searchsorted(ref_t, trial["time_us"])
            np.testing.assert_array_equal(ref_t[samples], trial["time_us"])
            g["source_sample_index"] = ref["Native/source_sample_index"][:][samples]
        for s in SITES:
            v = trial["sensors"][s]
            group = g.create_group("Sensors/" + s)
            group.attrs.update(dict(src["Native/Sensors/" + s].attrs))
            group.attrs.update(virtual_mount(s))
            group.attrs.update(
                accelerometer_pathway=route[s, "Accelerometer"],
                gyroscope_pathway=route[s, "Gyroscope"],
            )
            group["valid"] = v["valid"]
            for k, a in v["values"].items():
                assert (
                    a.shape == (len(ids), 3 if k in SIGNALS else 4)
                    and np.isfinite(a).all()
                )
                group.create_dataset(k, data=a, compression="lzf")
            np.testing.assert_allclose(
                np.linalg.norm(v["values"]["Orientation"], axis=1), 1.0, atol=1.0e-5
            )
    temp.replace(path)


@lru_cache(None)
def participant_settings(subject, clinical_dir, trial_id):
    from clinical_features import read_anthropometry
    from muscle_features import measurement_config, merge_anthropometry

    config = json.loads(
        (p.ROOT.parents[3] / "movement_features/muscle_feature_config.json").read_text()
    )
    return merge_anthropometry(
        measurement_config(config, subject, "trials", trial_id),
        read_anthropometry(subject, clinical_dir),
    )


def movement_features(trial, row, tmp):
    from sensor_reconstruction import compare_pilot as ext

    if trial["attrs"].get("stage") == "simulated":
        # The virtual quaternion is expressed in the nominal frame. The recorded IMU has its own mount transform.
        trial = trial | dict(
            sensors={
                s: v | dict(attrs=v["attrs"] | virtual_mount(s))
                for s, v in trial["sensors"].items()
            }
        )
    if row["task"] in ("sit_to_stand", "tug"):
        source = Path(row["real_aligned_imu"])
        subject_root = next(
            folder for folder in source.parents if folder.name == row["subject"]
        )
        trial_id = row.get("trial_id", source.parent.name)
        settings = participant_settings(
            row["subject"], subject_root.parent / "Demographic_files", trial_id
        )
        results = ext.Features(trial, ext.extract(trial))
        ext.analyze_motion(results)
        ext.analyze_head_posture(results)
        if row["task"] == "tug":
            ext.analyze_freezing_index(results)
            ext.analyze_turns(results)
            ext.analyze_turn_coordination(results)
            ext.analyze_tug(results)
        ext.analyze_transitions(results, settings)
        values, details = results.rows, {}
    else:
        values, details = p.extract_features(trial, tmp)
    if row["task"] == "sway":
        extra = standing.map_values(trial)
        values.extend(
            dict(zip(p.FEATURE_KEYS, key))
            | dict(value=extra.get(key), signal_source="stage4")
            for key in standing.MAP_KEYS.values()
        )
    for obs in p.coordination_rows(
        row, {"real": trial}, trial["valid"], include_timing=True
    ):
        for feature, unit in [
            ("angular_speed_correlation", "r"),
            ("chest_to_lumbar_rate", "ratio"),
            ("arm_leg_lag_s", "s"),
            ("arm_leg_peak_correlation", "r"),
        ]:
            if feature in obs:
                values.append(
                    dict(
                        feature=feature,
                        unit=unit,
                        sensors=obs["sensor"] + ";" + obs["other"],
                        signal_source="sensor_coordination",
                        value=obs[feature],
                    )
                )
    return values, details


def extract(job):
    row, route, output = job
    name = row["clip_id"]
    signals, _, _ = p.read(OUT / "work" / (name + ".pkl"))
    base, real = p.original(row), p.original(row, "real")
    row["trial_id"] = real["alignment"].get("id", real["clean_path"].stem)
    changes = {}
    for s in SITES:
        gyro = signals[route[s, "Gyroscope"]][s]
        changes[s] = gyro | dict(
            Accelerometer=signals[route[s, "Accelerometer"]][s]["Accelerometer"]
        )
    path = (
        output
        / "virtual_imu"
        / row["subject"]
        / row["task"]
        / row["condition"]
        / (name + ".h5")
    )
    write_signal(path, row, p.replace(base, changes), route)
    saved = p.load_paired_clip(row, path)
    np.testing.assert_array_equal(saved["time_us"], real["time_us"])
    np.testing.assert_array_equal(saved["source_index"], real["source_index"])
    np.testing.assert_allclose(saved["t"], real["t"], atol=1.0e-7, rtol=0)
    np.testing.assert_allclose(saved["video_t"], real["video_t"], atol=1.0e-7, rtol=0)
    assert (saved["subject"], saved["task"], saved["condition"]) == (
        row["subject"],
        row["task"],
        row["condition"],
    )
    for s in SITES:
        for k, a in changes[s].items():
            np.testing.assert_array_equal(saved["sensors"][s]["values"][k], a)
    dfs, events = [], []
    for method, trial in [
        ("worn", real),
        ("routed", saved),
        ("body", base),
        ("tracks", p.replace(base, signals["tracks"])),
        ("frozen", p.replace(base, signals["frozen"])),
        ("tilt", p.replace(base, signals["tilt"])),
    ]:
        with TemporaryDirectory() as tmp:
            values, details = movement_features(trial, row, Path(tmp))
        frame = pd.DataFrame(values).reindex(
            columns=[*p.FEATURE_KEYS, "value", "n", "status", "notes"]
        )
        frame[p.FEATURE_KEYS] = frame[p.FEATURE_KEYS].fillna("").astype(str)
        frame = normalize_feature_ids(frame)
        frame["value"] = pd.to_numeric(frame.value, errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        dfs.append(frame.assign(method=method))
        if row["task"] == "walk":
            for group in ("strides", "temporal"):
                events.extend(
                    dict(item) | dict(method=method, event_table=group)
                    for item in details[group]
                )
    meta = {k: row[k] for k in p.CLIP_KEYS}
    p.dump(
        output / "clips" / (name + ".pkl"),
        (
            pd.concat(dfs, ignore_index=True).assign(**meta),
            pd.DataFrame(events).assign(**meta),
        ),
    )
    return meta | dict(
        samples=len(saved["time_us"]),
        sensors=len(saved["sensors"]),
        sampling_rate_hz=saved["fs"],
        virtual_imu=str(path),
        paired_start_s=saved["video_t"][0],
        paired_end_s=saved["video_t"][-1],
        real_aligned_imu=row["real_aligned_imu"],
        camera=row["camera"],
        reference_camera=row["reference_camera"],
        camera_clock_uncertainty_s=row["camera_clock_uncertainty_s"],
        source_body=row["simulated_imu"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["calibrate", "paths", "route", "extract"])
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--available", action="store_true")
    parser.add_argument(
        "--initial",
        action="store_true",
        help="Use the original and recovered recording windows before adding the extra bouts.",
    )
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    output = OUT / "recording_windows" if args.initial else OUT
    for d in ("clips", "work", "virtual_imu"):
        (output / d).mkdir(exist_ok=True, parents=True)
    if args.step == "calibrate":
        rows = (
            p.catalog()
            .query("cohort=='development' and task=='sway'")
            .to_dict("records")
        )
        with ProcessPoolExecutor(args.workers) as pool:
            df = pd.DataFrame(
                [r for batch in pool.map(calibration, rows) for r in batch]
            )
        assert df.subject.nunique() == 5
        df.to_csv(OUT / "calibration.csv", index=False)
        return
    if args.step == "paths" and args.available:
        cat = catalog()
        if not args.initial:
            batches = [
                json.loads(f.read_text())["clips"]
                for f in (REC / "bouts/receipts").glob("*.json")
            ]
            cat = pd.concat(
                [cat, pd.DataFrame([r for batch in batches for r in batch])],
                ignore_index=True,
            )
    else:
        cat = catalog(not args.initial)
    rows = cat.to_dict("records")
    if args.step == "paths":
        jobs = []
        for r in rows:
            if (OUT / "work" / (r["clip_id"] + ".pkl")).exists():
                continue
            if args.available:
                try:
                    cameras(r)
                except FileNotFoundError:
                    continue
            jobs.append(r)
        with ProcessPoolExecutor(args.workers) as pool:
            for i, _ in enumerate(pool.map(clip_paths, jobs), 1):
                if i % 10 == 0 or i == len(jobs):
                    print(i, len(jobs), "candidate clips", flush=True)
    if args.step == "route":
        route(rows, args.workers, output)
    if args.step == "extract":
        routes = pd.read_csv(output / "routes.csv.gz", dtype={"sensor": str})
        choice = {
            c: g.set_index(["sensor", "signal"]).pathway.to_dict()
            for c, g in routes.groupby("clip_id")
        }
        with ProcessPoolExecutor(args.workers) as pool:
            out = []
            for i, item in enumerate(
                pool.map(extract, [(r, choice[r["clip_id"]], output) for r in rows]), 1
            ):
                out.append(item)
                if i % 20 == 0:
                    print(i, len(rows), "verified HDF5 exports", flush=True)
        pd.DataFrame(out).to_csv(output / "virtual_imu_catalog.csv", index=False)


if __name__ == "__main__":
    main()
