"""Reproduce the appendix comparison on the expanded AllTracker evaluation set.

Use single-threaded BLAS and OpenMP when scoring clips on multiple workers.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import followup as f
import reconstruct_virtual_imus as m
from sensor_reconstruction.track_fusion.experiments.reconstruction.figures.feature_families import (
    icc_columns,
)
from shared.evaluation import feature_rows, held_half_share
from study_paths import REPORT_RESULTS, WORK
from summarize_feature_agreement import KEY, icc

OUT = WORK / "paper_selection_20261212"
UNIT = ["clip_id", "sensor", "signal"]
METHODS = [*m.PATHS, "fusion", "task_rule", "movement", "best_task", "routed", "oracle"]


def selectors(scored, video):
    """Apply the project's movement-only and task-specific rules to held-out people."""
    routes = pd.read_csv(m.OUT / "routes.csv.gz", dtype={"sensor": str})
    routes = routes[routes.cohort.eq("evaluation")].rename(
        columns={"pathway": "routed"}
    )
    routes = routes.merge(
        video[UNIT + ["mv", "tilt_supported"]],
        on=UNIT,
        how="left",
        validate="one_to_one",
    )
    routes["task_rule"] = np.where(routes.task.eq("sway"), "tilt", "body")
    routes["movement"] = "body"
    paths = np.array(m.PATHS)
    for (subject, signal), test in routes.groupby(["subject", "signal"]):
        train = scored[scored.subject.ne(subject) & scored.signal.eq(signal)]
        people = set(train.subject)
        assert len(people) == 34 and people == set(
            test.training_subjects.dropna().iloc[0].split(",")
        )
        routes.loc[test.index, "best_task"] = paths[
            m.router.task_choice(train, test, m.PATHS)
        ]
        supported = test.dropna(subset=["mv"])
        predict = m.router.fit("movement", train, m.INPUTS, m.PATHS)
        delta = predict(supported)
        delta[~supported.tilt_supported.to_numpy(bool), m.PATHS.index("tilt") - 1] = 0.0
        routes.loc[supported.index, "movement"] = paths[m.router.route(delta)]
    same = routes.router.eq("movement")
    assert routes.loc[same, "movement"].equals(routes.loc[same, "routed"])
    return routes


def fused_values(row, base):
    root, frames = m.cameras(row)
    raw, kin = m.fusion.body(row)
    times = base["video_t"]
    grid = np.arange(times[0], times[-1] + 1e-7, 1 / 30)
    views = m.fusion.observations(
        row, raw, kin, grid, frames, root, m.TRACKING, ("alltracker",)
    )
    corr, bones, _, _ = m.fusion.solve(
        views, kin, grid, "alltracker", row["clip_id"], "join", m.fusion.settings()
    )
    return m.fusion.reconstruct(base, kin, grid, corr, bones)


def fusion_scores(base, worn, signals, fusion, units):
    """Score fusion on exactly the windows used to train and test the router."""
    fs = base["fs"]
    losses = []
    for unit in units.itertuples():
        site, signal = unit.sensor, unit.signal
        sensor = worn["sensors"][site]
        arrays = [
            sensor["values"][signal],
            *[signals[k][site][signal] for k in m.PATHS],
            fusion[site][signal],
        ]
        valid = (
            base["valid"]
            & worn["valid"]
            & base["sensors"][site]["valid"]
            & sensor["valid"]
        )
        sl = m.p.longest(valid & np.isfinite(np.stack(arrays)).all((0, 2)))
        assert sl.stop - sl.start >= 2.5 * fs
        waves = m.p.band(np.stack([a[sl] for a in arrays], axis=1), fs, 0.1, 6.0)
        losses.append(m.router.losses(held_half_share(waves[:, -1], waves[:, 0])))
        body_loss = m.router.losses(held_half_share(waves[:, 1], waves[:, 0]))
        assert abs(body_loss - unit.L_body) < 1e-8
    return units[UNIT].assign(fusion=losses)


def sway_features(row, base, signals, fusion, routes):
    clip = row["clip_id"]
    saved, _ = m.p.read(m.OUT / "clips" / (clip + ".pkl"))
    trials = {"fusion": fusion}
    for method in ("movement", "best_task"):
        choice = routes.set_index(["sensor", "signal"])[method]
        values = {}
        for site in m.SITES:
            acc = signals[choice[site, "Accelerometer"]][site]
            gyro = signals[choice[site, "Gyroscope"]][site]
            values[site] = gyro | dict(Accelerometer=acc["Accelerometer"])
        trials[method] = values
    meta = {key: row[key] for key in m.p.CLIP_KEYS}
    frames = [saved]
    for name, changes in trials.items():
        with TemporaryDirectory() as tmp:
            features, _ = m.movement_features(
                m.p.replace(base, changes), row, Path(tmp)
            )
        frames.append(feature_rows(features, meta, name))
    table = pd.concat(frames, ignore_index=True)
    # Match results.load_clips when the extractor reports several windows for a measure.
    wide = table.pivot_table(
        index=["subject", "clip_id", *KEY],
        columns="method",
        values="value",
        aggfunc="mean",
    )
    wide["task_rule"] = wide.tilt
    return wide.reset_index()


def evaluate(job):
    row, units, routes, folder = job
    path = folder / (row["clip_id"] + ".pkl")
    if path.exists():
        return m.p.read(path)
    base = m.p.original(row)
    worn = m.p.original(row, "real")
    np.testing.assert_array_equal(base["time_us"], worn["time_us"])
    signals, _, _ = m.p.read(m.OUT / "work" / path.name)
    fusion = fused_values(row, base)
    losses = fusion_scores(base, worn, signals, fusion, units)
    features = (
        sway_features(row, base, signals, fusion, routes)
        if row["task"] == "sway"
        else None
    )
    m.p.dump(path, (losses, features))
    return losses, features


def signal_results(scored, routes, fusion):
    rules = ["task_rule", "movement", "best_task", "routed"]
    data = scored.merge(routes[UNIT + rules], on=UNIT, validate="one_to_one")
    data = data.merge(fusion, on=UNIT, validate="one_to_one")
    assert len(data) == len(scored)
    for rule in rules:
        data[rule] = m.router.routed_loss(data, data[rule].map(m.PATHS.index), m.PATHS)
    data = data.rename(columns={"L_" + name: name for name in m.PATHS})
    data["oracle"] = data[m.PATHS].min(axis=1)
    assert np.isfinite(data[METHODS]).all().all()
    data[[*f.CLIP, "sensor", "signal", *METHODS]].to_csv(
        OUT / "losses.csv.gz", index=False
    )
    person = data.groupby(["task", "condition", "signal", "subject"])[METHODS].mean()
    tasks = person.groupby(["task", "condition", "signal"]).mean()
    reference = pd.read_csv(f.WORK / "routing_loss.csv").pivot(
        index=tasks.index.names, columns="method", values="loss"
    )
    np.testing.assert_allclose(
        tasks[reference.columns], reference.loc[tasks.index], atol=1e-9
    )
    tasks.to_csv(OUT / "by_task.csv")
    moving = tasks.drop("sway").groupby("signal").mean().T
    standing = tasks.loc["sway"]
    return pd.concat(
        [
            moving.add_prefix("moving_"),
            standing.loc["eyes_open"].T.add_prefix("EO_"),
            standing.loc["eyes_closed"].T.add_prefix("EC_"),
        ],
        axis=1,
    )


def sway_results(features):
    atlas = m.p.csv(REPORT_RESULTS / "fig3_feature_coverage.csv")
    atlas = atlas[
        atlas.family.eq("Sway magnitude") & atlas.figure3_status.eq("included")
    ]
    common = features.merge(atlas[KEY], on=KEY, validate="many_to_one")
    common = common.dropna(subset=["worn", *METHODS[:-1]])
    people = (
        common.groupby([*KEY, "subject"])[["worn", *METHODS[:-1]]].mean().reset_index()
    )
    rows = []
    for key, group in people.groupby(KEY):
        estimates = {method: icc(group.worn, group[method]) for method in METHODS[:-1]}
        rows.append(dict(zip(KEY, key)) | dict(people=len(group)) | estimates)
    results = pd.DataFrame(rows).set_index(KEY).sort_index()
    reference = atlas.set_index(KEY).sort_index()
    assert results.index.equals(reference.index) and np.isfinite(results).all().all()
    for method in ["body", "routed"]:
        np.testing.assert_allclose(
            results[method], reference["icc_" + method].astype(float), atol=1e-8
        )
    results.to_csv(OUT / "sway_icc.csv")
    medians = results.groupby("condition")[METHODS[:-1]].median().T
    intervals = []
    for condition, group in people.groupby("condition"):
        # Keep each participant's measures and both reconstructions together in every draw.
        paired = group.set_index(["subject", *KEY])[
            ["worn", "routed", "task_rule"]
        ].unstack(KEY)
        y, routed, rule = [
            paired[name].to_numpy() for name in ("worn", "routed", "task_rule")
        ]
        draws = np.random.default_rng(f.SEED).integers(len(y), size=(f.DRAWS, len(y)))
        differences = []
        for i in draws:
            router_icc = np.nanmedian(icc_columns(y[i], routed[i]))
            rule_icc = np.nanmedian(icc_columns(y[i], rule[i]))
            differences.append(router_icc - rule_icc)
        lower, upper = f.interval(np.array(differences))
        delta = medians.at["routed", condition] - medians.at["task_rule", condition]
        intervals.append(
            dict(condition=condition, router_minus_rule=delta, lower=lower, upper=upper)
        )
    pd.DataFrame(intervals).to_csv(OUT / "sway_differences.csv", index=False)
    return medians[["eyes_open", "eyes_closed"]].rename(
        columns={"eyes_open": "EO_ICC", "eyes_closed": "EC_ICC"}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = f.catalog().query("cohort == 'evaluation'")
    scored, video = f.routing_design(f.WORK)
    assert catalog.subject.nunique() == 35 and len(catalog) == 1000
    assert (
        set(scored.subject) == set(catalog.subject) and scored.clip_id.nunique() == 999
    )
    routes = selectors(scored, video)
    routes.to_csv(OUT / "choices.csv.gz", index=False)
    sources = [
        Path(__file__),
        Path(m.__file__),
        Path(f.__file__),
        Path(m.router.__file__),
        Path(m.fusion.__file__),
        m.p.STAGES[7] / "noise_model.json",
    ]
    sources.extend(
        [
            m.OUT / "virtual_imu_catalog.csv",
            m.OUT / "routes.csv.gz",
            f.WORK / "routing_design.pkl",
        ]
    )
    hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in sources}
    folder = OUT / sha256(json.dumps(hashes).encode()).hexdigest()[:16]
    units = dict(list(scored.groupby("clip_id")))
    standing = dict(list(routes[routes.task.eq("sway")].groupby("clip_id")))
    jobs = [
        (row, units[row["clip_id"]], standing.get(row["clip_id"]), folder)
        for row in catalog.to_dict("records")
        if row["clip_id"] in units
    ]
    losses, features = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (errors, sway) in enumerate(pool.map(evaluate, jobs), 1):
            losses.append(errors)
            if sway is not None:
                features.append(sway)
            if i % 50 == 0 or i == len(jobs):
                print(i, "of", len(jobs), "clips scored", flush=True)
    signals = signal_results(scored, routes, pd.concat(losses))
    agreement = sway_results(pd.concat(features))
    table = signals.join(agreement).loc[METHODS]
    assert (
        table.isna().sum().sum() == 2
        and table.loc["oracle", agreement.columns].isna().all()
    )
    table.to_csv(OUT / "selection.csv", index_label="method", na_rep="N/A")
    receipt = dict(
        device="CPU",
        workers=args.workers,
        clips=len(jobs),
        standing_clips=len(features),
        signals=len(scored),
        hashes=hashes,
    )
    (OUT / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
