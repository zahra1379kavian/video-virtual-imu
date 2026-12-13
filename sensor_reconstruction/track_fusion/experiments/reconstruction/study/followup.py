"""Run the final-router ablation, matched benchmarks and prior-year fall assessment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import reconstruct_virtual_imus as m
from motion import kinematics_values
from sensor_reconstruction.compare_pilot import crop_video
from summarize_feature_agreement import MEASURES, bootstrap
from fall_labels import prior_year_fall_counts
from study_paths import FIGURE_OUTPUT, STUDY_STORE, WORK as REPO_WORK

WORK = REPO_WORK / "paper_followup_20261211"
FIG = FIGURE_OUTPUT / "paper_followup"
OUTSIDE = {"vsmp": "A/eval/imu/clips", "pose2imu": "B-camera/eval/imu/clips"}
SIGNAL_ROOT = STUDY_STORE / "outputs/routes_20261110"
FALL = [
    "sway_acceleration_rms_AP",
    "sway_acceleration_rms_ML",
    "sway_acceleration_rms_horizontal",
    "sway_power_AP",
    "sway_power_ML",
]
CLIP = ["subject", "task", "condition", "clip_id"]
SEED = 20261211
DRAWS = 2000


def ranged(trial, sl):
    return crop_video(
        trial, trial["video_t"][sl.start] - 1e-7, trial["video_t"][sl.stop - 1] + 1e-7
    )


def features(trial, row):
    with TemporaryDirectory() as temp:
        values, _ = m.movement_features(trial, row.copy(), Path(temp))
    selected = []
    for value in values:
        for label, task, condition, feat, side in MEASURES:
            if (
                row["task"],
                row["condition"],
                value.get("feature"),
                value.get("side") or "",
            ) != (task, condition, feat, side):
                continue
            if (
                feat not in ("stride_time", "gait_speed")
                or value.get("measure") == "mean"
            ):
                selected.append((label, value.get("value")))
    table = pd.DataFrame(selected, columns=["measure", "value"])
    return pd.to_numeric(table.value, errors="coerce").groupby(table.measure).mean()


def unpack(row):
    real = m.p.original(row, "real")
    body = m.p.original(row)
    routed = m.p.load_paired_clip(row, row["virtual_imu"])
    np.testing.assert_array_equal(real["time_us"], body["time_us"])
    np.testing.assert_array_equal(real["time_us"], routed["time_us"])
    row["trial_id"] = real["alignment"].get("id", real["clean_path"].stem)
    return real, body, routed


def outside(row, real):
    clips = {}
    for method, folder in OUTSIDE.items():
        filename = SIGNAL_ROOT / folder / (row["clip_id"] + ".npz")
        if not filename.exists():
            continue
        with np.load(filename) as data:
            times = data["times"]
            first = int(np.searchsorted(real["video_t"], times[0] - 1e-6))
            last = first + len(times)
            if last <= len(real["video_t"]) and np.allclose(
                real["video_t"][first:last], times, atol=1e-5, rtol=0
            ):
                assert len(data["seeds"]) == 5 and set(data["sensors"]) == set(m.SITES)
                clips[method] = (
                    first,
                    last,
                    data["acc"],
                    data["gyro"],
                    data["orientation"],
                    data["sensors"],
                )
    return clips


def rmse(virtual, worn):
    middle = len(worn) // 2
    halves = [slice(0, middle), slice(middle, len(worn))]
    error = 0.0
    for train, test in (halves, halves[::-1]):
        left, _, right = np.linalg.svd(virtual[train].T @ worn[train])
        left[:, -1] *= np.sign(np.linalg.det(left @ right))
        error += np.square(virtual[test] @ (left @ right) - worn[test]).sum()
    return np.sqrt(error / worn.size)


def waveform(real, body, routed, samples, pose=None):
    fs = real["fs"]
    rows = []
    for signal_index, signal in enumerate(m.SIGNALS):
        for sensor in m.SITES:
            worn, base, route = [
                trial["sensors"][sensor] for trial in (real, body, routed)
            ]
            valid = np.logical_and.reduce(
                [trial["valid"][samples] for trial in (real, body, routed)]
            )
            for item in (worn, base, route):
                valid &= item["valid"][samples] & np.isfinite(
                    item["values"][signal][samples]
                ).all(axis=1)
            if pose:
                start, _, acceleration, gyro, _, sites = pose
                source = [acceleration, gyro][signal_index]
                seeds = source[
                    :,
                    list(sites).index(sensor),
                    samples.start - start : samples.stop - start,
                ]
                valid &= np.isfinite(seeds).all(axis=(0, 2))
            sl = m.p.longest(valid)
            if sl.stop - sl.start < fs * 2.5:
                continue
            aligned = [
                item["values"][signal][samples][sl] for item in (worn, base, route)
            ]
            data = m.p.band(np.stack(aligned, axis=1), fs, 0.1, 6)
            target, baseline, estimate = data.transpose(1, 0, 2)
            factor = 180 / np.pi if signal == "Gyroscope" else 1.0
            row = dict(signal=signal, sensor=sensor, seconds=(sl.stop - sl.start) / fs)
            row.update(
                flat=factor * np.sqrt(np.mean(target**2)),
                body=factor * rmse(baseline, target),
                routed=factor * rmse(estimate, target),
            )
            if pose:
                candidates = m.p.band(seeds[:, sl].transpose(1, 0, 2), fs, 0.1, 6)
                row["pose2imu"] = factor * np.mean(
                    [rmse(seed, target) for seed in candidates.transpose(1, 0, 2)]
                )
            rows.append(row)
    return rows


def external_features(base, row, sl, saved):
    first, _, acceleration, gyro, orientation, sites = saved
    segment = slice(sl.start - first, sl.stop - first)
    dt = np.diff(base["video_t"])
    tables = []
    for a, g, q in zip(
        acceleration[:, :, segment], gyro[:, :, segment], orientation[:, :, segment]
    ):
        changes = {}
        for sensor, acc, rate, quat in zip(sites, a, g, q):
            assert np.isfinite(quat).all() and (np.linalg.norm(quat, axis=1) > 0).all()
            rotation = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
            changes[sensor] = kinematics_values(rotation, acc, dt) | dict(
                Gyroscope=rate
            )
        trial = m.p.replace(base, changes)
        tables.append(features(trial, row))
    values = pd.concat(tables, axis=1)
    return values.mean(axis=1).where(values.count(axis=1) >= 3)


def benchmark_clip(row):
    real, body, routed = unpack(row)
    meta = {key: row[key] for key in CLIP}
    entire = slice(0, len(real["t"]))
    waves = [
        meta | dict(scope="expanded") | item
        for item in waveform(real, body, routed, entire)
    ]
    saved = outside(row, real)
    if set(saved) != set(OUTSIDE):
        return (
            waves,
            [],
            meta | dict(outside=",".join(sorted(saved)), matched_seconds=0.0),
        )
    sl = slice(
        max(item[0] for item in saved.values()), min(item[1] for item in saved.values())
    )
    if sl.stop - sl.start < real["fs"] * 2.5:
        return (
            waves,
            [],
            meta | dict(outside=",".join(sorted(saved)), matched_seconds=0.0),
        )
    waves.extend(
        meta | dict(scope="generators") | item
        for item in waveform(real, body, routed, sl, saved["pose2imu"])
    )
    trials = {
        name: ranged(trial, sl)
        for name, trial in zip(("worn", "body", "routed"), (real, body, routed))
    }
    values = {name: features(trial, row) for name, trial in trials.items()}
    values.update(
        {
            name: external_features(trials["body"], row, sl, item)
            for name, item in saved.items()
        }
    )
    table = (
        pd.DataFrame(values)
        .rename_axis("measure")
        .reindex(
            [
                spec[0]
                for spec in MEASURES
                if spec[1:3] == (row["task"], row["condition"])
            ]
        )
    )
    return (
        waves,
        [meta | item for item in table.reset_index().to_dict("records")],
        meta
        | dict(
            outside=",".join(sorted(saved)),
            matched_seconds=(sl.stop - sl.start) / real["fs"],
        ),
    )


def catalog():
    paired = m.catalog(True)
    verified = pd.read_csv(m.OUT / "virtual_imu_catalog.csv")
    assert set(paired.clip_id) == set(verified.clip_id)
    return paired.merge(
        verified[["clip_id", "virtual_imu"]], on="clip_id", validate="one_to_one"
    )


def interval(values):
    good = values[np.isfinite(values)]
    return np.quantile(good, [0.025, 0.975]) if len(good) else [np.nan, np.nan]


def named_metrics(clips, methods, scope, reference=None):
    rows = []
    for label, *_ in MEASURES:
        group = clips[clips.measure.eq(label)]
        available = group.groupby("subject")[["worn", *methods]].mean()
        for source in methods:
            ref_method = reference or ("body" if scope == "common" else "routed")
            required = (
                ["worn", *methods]
                if scope == "common"
                else ["worn", ref_method, source]
            )
            pairing = list(dict.fromkeys(required))
            common = group.dropna(subset=pairing).groupby("subject")[pairing].mean()
            n = len(common)
            row = dict(
                measure=label,
                method=source,
                scope=scope,
                eligible=len(available),
                available=available[source].count(),
                worn_available=available.worn.count(),
                people=n,
            )
            if n >= 3:
                y, x = [common[key].to_numpy(float) for key in ("worn", source)]
                ref = common[ref_method].to_numpy(float)
                draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
                bx, br = bootstrap(y, x, draws), bootstrap(y, ref, draws)
                mae, mr = np.abs(x - y), np.abs(ref - y)
                agreement = m.p.agreement(y, x)
                lo, hi = interval(bx)
                dl, dh = interval(bx - br)
                el, eh = interval(mae[draws].mean(1))
                de_l, de_h = interval((mae - mr)[draws].mean(1))
                row.update(
                    icc=agreement["icc"],
                    icc_lower=lo,
                    icc_upper=hi,
                    icc_difference=agreement["icc"] - m.p.agreement(y, ref)["icc"],
                    icc_diff_lower=dl,
                    icc_diff_upper=dh,
                    mae=mae.mean(),
                    mae_lower=el,
                    mae_upper=eh,
                    mae_difference=(mae - mr).mean(),
                    mae_diff_lower=de_l,
                    mae_diff_upper=de_h,
                    reference=ref_method,
                )
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_waves(waves):
    rows = []
    for key, g in waves.groupby(["scope", "task", "condition", "signal"]):
        methods = ["flat", "body", "routed"] + (
            ["pose2imu"] if key[0] == "generators" else []
        )
        people = g.groupby("subject")[methods].median()
        i = np.random.default_rng(SEED).integers(len(people), size=(DRAWS, len(people)))
        for method in methods:
            x = people[method].to_numpy()
            lo, hi = interval(np.median(x[i], axis=1))
            delta = x - people.routed.to_numpy()
            dl, dh = interval(np.median(delta[i], axis=1))
            rows.append(
                dict(zip(["scope", "task", "condition", "signal"], key))
                | dict(
                    method=method,
                    people=len(people),
                    clips=g.clip_id.nunique(),
                    units=len(g),
                    rmse=np.median(x),
                    lower=lo,
                    upper=hi,
                    minus_router=np.median(delta),
                    diff_lower=dl,
                    diff_upper=dh,
                )
            )
    return pd.DataFrame(rows)


def benchmark(work, workers):
    rows = catalog().query("cohort == 'evaluation'")
    waves, feat, coverage = [], [], []
    with ProcessPoolExecutor(workers) as pool:
        for i, (w, f, c) in enumerate(
            pool.map(benchmark_clip, rows.to_dict("records"), chunksize=2), 1
        ):
            waves.extend(w)
            feat.extend(f)
            coverage.append(c)
            if i % 100 == 0 or i == len(rows):
                print(f"Benchmarked {i}/{len(rows)} clips", flush=True)
    pd.DataFrame(coverage).to_csv(work / "benchmark_coverage.csv", index=False)
    waves = pd.DataFrame(waves)
    waves.to_csv(work / "waveform_units.csv.gz", index=False)
    summarize_waves(waves).to_csv(work / "waveform_benchmark.csv", index=False)
    clips = pd.DataFrame(feat)
    clips.to_csv(work / "generator_clip_features.csv", index=False)
    methods = ["body", "routed", "pose2imu", "vsmp"]
    pd.concat(
        [named_metrics(clips, methods, scope) for scope in ("common", "paired")]
    ).to_csv(work / "generator_features.csv", index=False)


def body_lean(row, base):
    _, kin = m.fusion.body(row)
    root, cameras = m.cameras(row)
    tracked = m.displacement(row, base, kin, root, cameras)
    left = np.median(kin["joints"][:, 1, :2] - kin["joints"][:, 2, :2], axis=0)
    left /= np.linalg.norm(left)
    axes = np.column_stack(([left[1], -left[0]], left))
    t = base["video_t"]
    parts = {}
    for sensor, (height, support, _) in tracked.items():
        xy = m.p.interp(t, kin["times"], kin[sensor + "_position"][:, :2]) @ axes
        parts[sensor] = (height, support, m.p.band(xy, base["fs"], 0.1, 2.0))
    return parts


def control_clip(job):
    row, gains = job
    base = m.p.original(row)
    real = m.p.original(row, "real")
    np.testing.assert_array_equal(base["time_us"], real["time_us"])
    row["trial_id"] = real["alignment"].get("id", real["clean_path"].stem)
    parts = body_lean(row, base)
    control = m.tilt_values(base, parts, gains)
    meta = {key: row[key] for key in CLIP}
    if gains is not None and row["cohort"] == "evaluation":
        return [
            meta | dict(measure=label, body_tilt=value)
            for label, value in features(control, row).items()
        ]
    rows = []
    for sensor, (_, support, _) in parts.items():
        worn = real["sensors"][sensor]
        valid = (
            support
            & real["valid"]
            & base["valid"]
            & worn["valid"]
            & base["sensors"][sensor]["valid"]
        )
        sl = m.p.longest(valid)
        if sl.stop - sl.start < 4 * base["fs"]:
            continue
        a = worn["values"]["Accelerometer"][sl]
        b = control["sensors"][sensor]["values"]["Accelerometer"][sl]
        size = m.p.rms(m.p.band(b, base["fs"], 0.1, 1.0))
        if size > 1.0e-7:
            rows.append(
                meta
                | dict(
                    sensor=sensor,
                    ratio=m.p.rms(m.p.band(a, base["fs"], 0.1, 1.0)) / size,
                )
            )
    return rows


@lru_cache(None)
def clip_features():
    return pd.read_csv(
        m.OUT / "clip_features.csv.gz",
        usecols=["method", "feature", "side", "measure", "value", "cohort", *CLIP],
        keep_default_na=False,
        low_memory=False,
    )


def named_clips():
    raw = clip_features().query("cohort == 'evaluation'")
    frames = []
    for label, task, condition, feat, side in MEASURES:
        table = raw[
            (raw.task == task)
            & (raw.condition == condition)
            & (raw.feature == feat)
            & (raw.side == side)
        ]
        if feat in ("stride_time", "gait_speed"):
            table = table[table.measure.eq("mean")]
        frames.append(table.assign(measure=label))
    raw = pd.concat(frames)
    raw["value"] = pd.to_numeric(raw.value, errors="coerce")
    return raw.pivot_table(
        index=[*CLIP, "measure"], columns="method", values="value"
    ).reset_index()


@lru_cache(None)
def routing_design(work):
    cache = work / "routing_design.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    video, scored = [], []
    rows = catalog().query("cohort == 'evaluation'")
    for i, row in enumerate(rows.to_dict("records"), 1):
        _, x, losses = m.p.read(m.OUT / "work" / (row["clip_id"] + ".pkl"))
        video.extend(x.assign(signal=signal) for signal in m.SIGNALS)
        merged = x.merge(losses, on="sensor", validate="one_to_many")
        if not merged.empty:
            scored.append(merged)
        if i % 200 == 0 or i == len(rows):
            print(f"Loaded router inputs from {i}/{len(rows)} cached clips", flush=True)
    result = pd.concat(scored, ignore_index=True), pd.concat(video, ignore_index=True)
    with TemporaryDirectory(dir=work) as temp:
        path = Path(temp) / cache.name
        pd.to_pickle(result, path)
        path.replace(cache)
    return result


def ablation(work, workers):
    rows = catalog().query("task == 'sway'")
    with ProcessPoolExecutor(workers) as pool:
        train = [
            (row, {})
            for row in rows.query("cohort == 'development'").to_dict("records")
        ]
        calibration = pd.DataFrame(
            [value for batch in pool.map(control_clip, train) for value in batch]
        )
        assert calibration.subject.nunique() == 5
        gains = (
            calibration.groupby(["subject", "sensor"])
            .ratio.median()
            .groupby("sensor")
            .median()
            .clip(lower=0.15)
        )
        evaluation = [
            (row, gains.to_dict())
            for row in rows.query("cohort == 'evaluation'").to_dict("records")
        ]
        control = pd.DataFrame(
            [value for batch in pool.map(control_clip, evaluation) for value in batch]
        )
    calibration.to_csv(work / "body_tilt_calibration.csv", index=False)
    print(
        f"Extracted body-derived tilt control for {control.subject.nunique()} participants",
        flush=True,
    )
    clips = named_clips().merge(
        control, on=[*CLIP, "measure"], how="left", validate="one_to_one"
    )
    clips["task_rule"] = clips.body.where(clips.task.ne("sway"), clips.tilt)
    clips.to_csv(work / "ablation_clip_features.csv", index=False)
    methods = ["body", "tracks", "frozen", "tilt", "task_rule", "routed", "body_tilt"]
    paired = named_metrics(clips, methods, "paired")
    common = []
    for task, group in clips.groupby("task"):
        active = methods if task == "sway" else methods[:-1]
        subset = named_metrics(group, active, "common")
        common.append(subset[subset.measure.isin(group.measure)])
    pd.concat([paired, *common], ignore_index=True).to_csv(
        work / "routing_ablation.csv", index=False
    )
    comparison = named_metrics(
        clips[clips.task.eq("sway")], ["body_tilt"], "paired", reference="tilt"
    )
    comparison[comparison.measure.str.startswith("Sway size")].to_csv(
        work / "tilt_control.csv", index=False
    )

    scored, _ = routing_design(work)
    routes = pd.read_csv(m.OUT / "routes.csv.gz", dtype={"sensor": str}).query(
        "cohort == 'evaluation'"
    )
    joints = [*CLIP, "sensor", "signal"]
    data = scored.merge(routes[joints + ["pathway"]], on=joints, validate="one_to_one")
    data["routed"] = m.router.routed_loss(
        data, data.pathway.map(m.PATHS.index), m.PATHS
    )
    data["task_rule"] = data.L_body.where(data.task.ne("sway"), data.L_tilt)
    data["oracle"] = data[["L_" + name for name in m.PATHS]].min(axis=1)
    methods = ["L_" + name for name in m.PATHS] + ["task_rule", "oracle", "routed"]
    output = []
    for key, values in data.groupby(["task", "condition", "signal"]):
        person = values.groupby("subject")[methods].mean()
        i = np.random.default_rng(SEED).integers(len(person), size=(DRAWS, len(person)))
        for method in methods:
            x = person[method].to_numpy()
            d = person.routed.to_numpy() - x
            lo, hi = interval(x[i].mean(1))
            dl, dh = interval(d[i].mean(1))
            output.append(
                dict(zip(["task", "condition", "signal"], key))
                | dict(
                    method=method.removeprefix("L_"),
                    people=len(person),
                    units=len(values),
                    loss=x.mean(),
                    lower=lo,
                    upper=hi,
                    route_minus_method=d.mean(),
                    diff_lower=dl,
                    diff_upper=dh,
                )
            )
    pd.DataFrame(output).to_csv(work / "routing_loss.csv", index=False)


def fall_panel():
    raw = clip_features()
    raw = raw[
        (raw.cohort == "evaluation") & (raw.task == "sway") & raw.feature.isin(FALL)
    ].copy()
    raw["value"] = pd.to_numeric(raw.value, errors="coerce")
    wide = raw.pivot(index=[*CLIP, "feature"], columns="method", values="value")
    return (
        wide.reindex(columns=["worn", *m.PATHS, "routed"])
        .dropna()
        .unstack("feature")
        .dropna()
        .swaplevel(axis=1)
        .sort_index(axis=1)
    )


def fall_route(train, video, held, training):
    m.set_data(train, video[video.task.eq("sway")])
    return m.route_fold((held, training))


@lru_cache(None)
def recording_rows():
    return catalog().set_index("clip_id").to_dict("index")


@lru_cache(maxsize=160)
def rerouted_sway(clip, choices):
    from reconstruct_sensors_by_camera import compare_pilot as ext

    row = recording_rows()[clip] | dict(clip_id=clip)
    base = m.p.original(row)
    signals, _, _ = m.p.read(m.OUT / "work" / (clip + ".pkl"))
    changes = {}
    for site, (acc, gyro) in zip(m.SITES, choices):
        values = signals[gyro][site] | dict(
            Accelerometer=signals[acc][site]["Accelerometer"]
        )
        changes[site] = values
    trial = m.p.replace(base, changes)
    sensors = {
        site: value | dict(attrs=value["attrs"] | m.virtual_mount(site))
        for site, value in trial["sensors"].items()
    }
    trial = trial | dict(sensors=sensors)
    result = ext.Features(trial, ext.extract(trial))
    ext.analyze_sway(result)
    values = (
        pd.DataFrame(result.rows)
        .query("feature in @FALL")
        .groupby("feature")
        .value.mean()
    )
    return values.reindex(FALL).to_numpy()


def fold_values(panel, routes, people, condition):
    rows = panel.reset_index().set_index("clip_id")
    rows = rows[
        rows[("subject", "")].isin(people) & rows[("condition", "")].eq(condition)
    ]
    mappings = {
        clip: part.set_index(["sensor", "signal"]).pathway.to_dict()
        for clip, part in routes.groupby("clip_id")
    }
    people_index = rows[("subject", "")].to_numpy()
    out = {}
    for source in ("worn", "body", "official"):
        column = "routed" if source == "official" else source
        values = rows.loc[:, [(feature, column) for feature in FALL]].to_numpy()
        out[source] = pd.DataFrame(values, index=people_index, columns=FALL)
    routed = []
    for clip in rows.index:
        mapping = mappings.get(clip, {})
        choices = tuple(
            tuple(mapping.get((site, signal), "body") for signal in m.SIGNALS)
            for site in m.SITES
        )
        routed.append(rerouted_sway(clip, choices))
    out["routed"] = pd.DataFrame(routed, index=people_index, columns=FALL)
    return {
        source: np.log1p(values.groupby(level=0).mean().reindex(people).clip(lower=0))
        for source, values in out.items()
    }


def fall_split(job):
    train, video, panel, labels, held, training, fold = job
    outer = fall_route(train, video, held, training)
    strata = labels.loc[training].clip(upper=2)
    inner = StratifiedKFold(2, shuffle=True, random_state=SEED + fold)
    inner_routes = []
    for fit, test in inner.split(training, strata):
        inner_routes.append(fall_route(train, video, training[test], training[fit]))
    inner_routes = pd.concat(inner_routes, ignore_index=True)
    rows = []
    for condition in ("eyes_open", "eyes_closed"):
        a, b = (
            fold_values(panel, inner_routes, training, condition),
            fold_values(panel, outer, held, condition),
        )
        assert all(np.isfinite(x.to_numpy()).all() for x in (*a.values(), *b.values()))
        for endpoint in (1, 2):
            y = labels.loc[training].ge(endpoint)
            fits = {}
            for source in ("worn", "body", "routed"):
                scale = StandardScaler().fit(a[source])
                estimator = LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=1000
                ).fit(scale.transform(a[source]), y)
                fits[source] = (scale, estimator)
            for source in fits:
                for direction, training_source in [
                    ("within_source", source),
                    ("worn_to_source", "worn"),
                ]:
                    if source == "worn" and direction == "worn_to_source":
                        continue
                    scale, estimator = fits[training_source]
                    scores = estimator.decision_function(scale.transform(b[source]))
                    rows.extend(
                        dict(
                            subject=subject,
                            positive=bool(labels[subject] >= endpoint),
                            endpoint=endpoint,
                            fold=fold,
                            condition=condition,
                            direction=direction,
                            source=source,
                            score=score,
                        )
                        for subject, score in zip(held, scores)
                    )
    paths = pd.concat(
        [outer.assign(role="test"), inner_routes.assign(role="train")],
        ignore_index=True,
    )
    return rows, paths.assign(fold=fold)


def fall_summary(predictions):
    rows = []
    for key, group in predictions.groupby(["endpoint", "condition"]):
        score = group.pivot(
            index=["subject", "fold", "positive"],
            columns=["direction", "source"],
            values="score",
        )
        pos = score[score.index.get_level_values("positive")]
        neg = score[~score.index.get_level_values("positive")]
        same = np.equal.outer(
            pos.index.get_level_values("fold").to_numpy(),
            neg.index.get_level_values("fold").to_numpy(),
        )
        rng = np.random.default_rng(SEED)
        p = rng.integers(len(pos), size=(DRAWS, len(pos)))
        n = rng.integers(len(neg), size=(DRAWS, len(neg)))
        denom = same[p[:, :, None], n[:, None, :]].sum(axis=(1, 2))
        methods = {}
        for name in score:
            diff = np.subtract.outer(pos[name].to_numpy(), neg[name].to_numpy())
            wins = ((diff > 0).astype(float) + 0.5 * (diff == 0)) * same
            counts = wins[p[:, :, None], n[:, None, :]].sum(axis=(1, 2))
            auc = wins.sum() / same.sum()
            boot = np.divide(counts, denom, out=np.full(DRAWS, np.nan), where=denom > 0)
            methods[name] = auc, boot
        for (direction, source), (auc, boot) in methods.items():
            body = methods.get((direction, "body"), (np.nan, np.full(DRAWS, np.nan)))
            worn = methods["within_source", "worn"]
            lo, hi = interval(boot)
            dl, dh = interval(boot - body[1])
            wl, wh = interval(boot - worn[1])
            rows.append(
                dict(
                    endpoint=key[0],
                    condition=key[1],
                    direction=direction,
                    source=source,
                    people=len(score),
                    positive=len(pos),
                    pairs=int(same.sum()),
                    auc=auc,
                    lower=lo,
                    upper=hi,
                    minus_body=auc - body[0],
                    body_lower=dl,
                    body_upper=dh,
                    minus_worn=auc - worn[0],
                    worn_lower=wl,
                    worn_upper=wh,
                )
            )
    return pd.DataFrame(rows)


def falls(work, workers):
    panel = fall_panel()
    cases = (
        panel.reset_index()[[("subject", ""), ("condition", "")]]
        .drop_duplicates()
        .groupby(("subject", ""))
        .size()
    )
    people = cases.index[cases.eq(2)].to_numpy()
    labels = prior_year_fall_counts()
    assert labels.reindex(people).notna().all() and labels.loc[people].ge(2).sum() == 3
    print(
        f"Complete fixed panel in both conditions for {len(people)} participants",
        flush=True,
    )
    assert set(people).isdisjoint(catalog().query("cohort == 'development'").subject)
    routes = pd.read_csv(m.OUT / "routes.csv.gz", dtype={"sensor": str})
    official = routes.query("cohort == 'evaluation' and task == 'sway'")
    for condition in ("eyes_open", "eyes_closed"):
        check = fold_values(panel, official, people, condition)
        np.testing.assert_allclose(
            check["routed"], check["official"], atol=1.0e-12, rtol=1.0e-12
        )
    scored, video = routing_design(work)
    strata = labels.loc[people].clip(upper=2)
    outer = StratifiedKFold(3, shuffle=True, random_state=SEED)
    jobs = [
        (scored, video, panel, labels, people[held], people[fit], fold)
        for fold, (fit, held) in enumerate(outer.split(people, strata), 1)
    ]
    predictions, routes = [], []
    with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
        for result, paths in pool.map(fall_split, jobs):
            predictions.extend(result)
            routes.append(paths)
            print(f"Finished held-out fall fold {len(routes)}/3", flush=True)
    preds = pd.DataFrame(predictions)
    assert not preds.duplicated(
        ["subject", "endpoint", "condition", "direction", "source"]
    ).any()
    fall_summary(preds).to_csv(work / "fall_history.csv", index=False)
    fitted = pd.concat(routes, ignore_index=True)
    for row in fitted.itertuples(index=False):
        trained = set(row.training_subjects.split(","))
        assert row.subject not in trained and trained.isdisjoint(jobs[row.fold - 1][4])
    fitted.to_csv(work / "fall_routes.csv", index=False)
    pd.DataFrame(
        [
            dict(fold=fold, subject=subject, role=role)
            for _, _, _, _, held, fit, fold in jobs
            for role, members in [("test", held), ("train", fit)]
            for subject in members
        ]
    ).to_csv(work / "fall_folds.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["benchmark", "ablation", "falls", "draw"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    args.work.mkdir(parents=True, exist_ok=True)
    if args.step == "draw":
        from followup_figures import draw

        draw(args.work, FIG)
    else:
        globals()[args.step](args.work, args.workers)


if __name__ == "__main__":
    main()
