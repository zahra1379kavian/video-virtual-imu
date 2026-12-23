"""Verify the persisted signals, participant split, source coverage and Figure 2 values."""

from study_paths import REPORT_RESULTS, STUDY_STORE

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd
from PIL import Image
import summarize_feature_agreement as r
from reconstruct_virtual_imus import OUT, SITES, SIGNALS, PATHS, HERE, REC
from shared.inputs import ROOTS


def digest(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signal(job):
    row, routes = job
    with h5py.File(row.virtual_imu) as h:
        assert h.attrs["clip_id"] == row.clip_id and h.attrs["subject"] == row.subject
        g = h["Native"]
        assert set(g["Sensors"]) == set(SITES)
        ticks = g["Time"][:]
        index = g["source_sample_index"][:]
        assert (
            len(ticks) == row.samples
            and np.all(np.diff(ticks) > 0)
            and np.all(np.diff(index) == 1)
        )
        assert g["valid"][:].all()
        with h5py.File(row.real_aligned_imu) as worn:
            native = worn["Native"]
            source_ticks = native["Time"][:]
            paired = np.searchsorted(source_ticks, ticks)
            np.testing.assert_array_equal(source_ticks[paired], ticks)
            np.testing.assert_array_equal(
                native["source_sample_index"][:][paired], index
            )
            np.testing.assert_allclose(
                native["timestamps"][:][paired], g["timestamps"][:], atol=1.0e-7, rtol=0
            )
        for site in SITES:
            sensor = g["Sensors/" + site]
            assert sensor["valid"][:].all()
            for field, width in [
                ("Accelerometer", 3),
                ("Gyroscope", 3),
                ("Angles", 4),
                ("Orientation", 4),
            ]:
                data = sensor[field][:]
                assert data.shape == (len(ticks), width) and np.isfinite(data).all()
                if field == "Orientation":
                    np.testing.assert_allclose(
                        np.linalg.norm(data, axis=1), 1.0, atol=1.0e-5
                    )
            for field in SIGNALS:
                assert sensor.attrs[field.lower() + "_pathway"] == routes[site, field]
    return dict(
        clip_id=row.clip_id,
        subject=row.subject,
        cohort=row.cohort,
        task=row.task,
        condition=row.condition,
        start_us=int(ticks[0]),
        end_us=int(ticks[-1]),
        samples=len(ticks),
        sensors=len(SITES),
        sha256=digest(row.virtual_imu),
    )


def recorder_end_times(subject, catalog):
    trial = catalog[catalog.subject.eq(subject)].iloc[0]
    run = Path(trial.real_aligned_imu).parents[1]
    durations, ends = {}, {}
    for path in run.glob("*/alignment.json"):
        meta = json.loads(path.read_text())
        with h5py.File(meta["imu_source"]) as h:
            origin = h.attrs["recording_start_us"] / 1.0e6
        for x in meta.get("imu_camera_maps", {}).values():
            p = x.get("provenance", {})
            if (
                p.get("status") != "auto_verified_clip_source"
                or x.get("rate") != 1
                or x.get("offset_s") is None
            ):
                continue
            source = Path(p["source_file"])
            if source not in durations:
                output = subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "json",
                        str(source),
                    ]
                )
                durations[source] = float(json.loads(output)["format"]["duration"])
            end = origin + durations[source] - p["source_start_s"] - x["offset_s"]
            ends[source] = max(end, ends.get(source, 0))
    (folder,) = {p.parent for p in ends}
    recorded = {
        f for f in folder.iterdir() if f.suffix.lower() in (".avi", ".dav", ".mp4")
    }
    assert set(ends) == recorded and len(recorded) == 5, (subject, recorded, set(ends))
    return ends


def verify(initial=False):
    src = OUT / "recording_windows" if initial else OUT
    out = src / "figures" if initial else REPORT_RESULTS
    clips = pd.read_csv(src / "virtual_imu_catalog.csv")
    assert {Path(p) for p in clips.virtual_imu} == set(
        (src / "virtual_imu").rglob("*.h5")
    )
    inventories = {
        "evaluation": ROOTS["evaluation"] / "task_inventory.csv",
        "development": ROOTS["development"].parent
        / "pilot_20261027/task_inventory.csv",
    }
    folds = {k: set(pd.read_csv(path).subject) for k, path in inventories.items()}
    ev, dev = folds["evaluation"], folds["development"]
    assert len(ev) == 35 and len(dev) == 5 and ev.isdisjoint(dev)
    assert {k: set(g.subject) for k, g in clips.groupby("cohort")} == folds
    assert set(pd.read_csv(OUT / "calibration.csv").subject) == dev
    routes = pd.read_csv(
        src / "routes.csv.gz", dtype={"sensor": str}, keep_default_na=False
    )
    assert set(routes.clip_id) == set(clips.clip_id) and clips.clip_id.is_unique
    assert (
        not routes.duplicated(["clip_id", "sensor", "signal"]).any()
        and routes.groupby("clip_id").size().eq(30).all()
    )
    assert set(routes.pathway) <= set(PATHS)
    trained = routes[routes.router.ne("insufficient track support")]
    for p, training in (
        trained[["subject", "training_subjects"]]
        .drop_duplicates()
        .itertuples(index=False)
    ):
        assert set(training.split(",")) == ev - {p}
    assert (
        routes.loc[routes.router.eq("insufficient track support"), "pathway"]
        .eq("body")
        .all()
    )
    recorded_routes = routes[routes.subject.isin(ev)]
    site_counts = recorded_routes.groupby(["subject", "sensor"]).agg(
        clips=("clip_id", "nunique"),
        tasks=("task", "nunique"),
        conditions=("condition", "nunique"),
    )
    per_signal = (
        recorded_routes.groupby(["subject", "sensor", "signal", "pathway"])
        .size()
        .unstack(["signal", "pathway"], fill_value=0)
    )
    per_signal.columns = [s.lower() + "_" + p + "_clips" for s, p in per_signal.columns]
    assert len(site_counts) == 35 * 15 and site_counts.clips.gt(0).all()
    site_counts.join(per_signal).to_csv(out / "subject_sensor_coverage.csv")
    choices = {
        c: g.set_index(["sensor", "signal"]).pathway.to_dict()
        for c, g in routes.groupby("clip_id")
    }
    with ThreadPoolExecutor(5) as pool:
        audit = pd.DataFrame(
            pool.map(signal, [(v, choices[v.clip_id]) for v in clips.itertuples()])
        )
    for _, g in audit.groupby(["subject", "task", "condition"]):
        g = g.sort_values("start_us")
        assert np.all(g.start_us.to_numpy()[1:] > g.end_us.to_numpy()[:-1]), g
    audit.to_csv(src / "verified_signal_files.csv", index=False)
    evaluation_files = clips[clips.cohort.eq("evaluation")].merge(
        audit[["clip_id", "sha256"]], on="clip_id", validate="one_to_one"
    )
    evaluation_files.sort_values(
        ["subject", "task", "condition", "paired_start_s"]
    ).to_csv(out / "evaluation_virtual_imu_catalog.csv", index=False)
    coverage = pd.read_csv(out / "subject_task_coverage.csv")
    assert (
        not coverage.duplicated(["subject", "task", "condition"]).any()
        and len(coverage) == 35 * 6
    )
    source_dir = Path(r.m.p.MAN.source_video.iloc[0]).parents[2]
    sources = dict(
        turn_360="360_turn.mp4",
        sit_to_stand="Sit_to_Stand.mp4",
        walk="Walking.mp4",
        tug="TUG.mp4",
        eyes_open="Sway_open.mp4",
        eyes_closed="Sway_close.mp4",
    )
    missing = coverage[coverage.clips.eq(0)]
    recorder_ends = {
        subject: recorder_end_times(subject, clips)
        for subject in missing.subject.unique()
    }
    evidence = []
    for v in missing.itertuples():
        filename = sources.get(v.task, sources.get(v.condition))
        assert filename and not any((source_dir / v.subject).glob("ch*/" + filename)), (
            v.subject,
            filename,
        )
        with h5py.File(v.full_worn_recording) as h:
            start = h.attrs["recording_start_us"] / 1.0e6
        for camera, end in sorted(recorder_ends[v.subject].items()):
            assert start > end, (v.subject, v.task, camera, start, end)
            evidence.append(
                dict(
                    subject=v.subject,
                    task=v.task,
                    condition=v.condition,
                    original_recorder_file=str(camera),
                    latest_camera_end_epoch_s=end,
                    worn_trial_start_epoch_s=start,
                    seconds_after_camera_end=start - end,
                )
            )
    pd.DataFrame(evidence).to_csv(out / "missing_video_evidence.csv", index=False)
    assert (
        coverage.full_worn_features.gt(0).all()
        and coverage.loc[coverage.clips.gt(0), "virtual_features"].gt(0).all()
    )
    named = pd.read_csv(out / "fig2_participant_values.csv")
    table = pd.read_csv(out / "table1_named_measures.csv")
    assert len(named) == 35 * len(r.MEASURES) and len(table) == 3 * len(r.MEASURES)
    for label, g in named.groupby("label"):
        eligible = g.dropna(subset=r.PLOT)
        assert set(eligible.subject) <= ev
        for m in r.PLOT[1:]:
            x = table[(table.measure == label) & (table.method == r.LABEL[m])].iloc[0]
            assert x.people == len(eligible)
            np.testing.assert_allclose(
                r.icc(eligible.worn, eligible[m]), x.icc, rtol=0, atol=1e-10
            )
    with Image.open(out / "fig2_named_measures_agreement.png") as im:
        im.verify()
    files = [
        HERE / "reconstruct_virtual_imus.py",
        r.m.p.EXT / "motion.py",
        HERE / "summarize_feature_agreement.py",
        Path(r.m.extractor.__file__),
        ROOTS["evaluation"] / "task_inventory.csv",
        OUT / "calibration.csv",
        src / "routes.csv.gz",
        src / "virtual_imu_catalog.csv",
        src / "verified_signal_files.csv",
        out / "participant_features.csv.gz",
        out / "fig2_participant_values.csv",
        out / "table1_named_measures.csv",
        out / "fig2_named_measures_agreement.png",
    ]
    storage = STUDY_STORE
    files += [
        storage / "upstream/checkpoints/alltracker.pth",
        storage / "checkpoints/gvhmr/gvhmr_siga24_release.ckpt",
        out / "missing_video_evidence.csv",
        out / "evaluation_virtual_imu_catalog.csv",
    ]
    files += [
        r.m.p.STAGES[7] / "noise_model.json",
        r.m.p.STAGES[2] / "single_camera_noise_settings.csv",
        r.m.p.ROOT / "expected_loss/loss_regression.py",
        REC / "catalog.csv",
        REC / "long_chair/catalog.csv",
        OUT / "full_recording_worn_features.csv.gz",
    ]
    files += [path / "dataset_catalog.csv" for path in ROOTS.values()]
    if not initial:
        figure3 = out / "fig3_agreement_by_measure_family.png"
        with Image.open(figure3) as im:
            im.verify()
        files += [
            REC / "bouts/selection.csv",
            REC / "bouts/extended.csv",
            REC / "bouts/extension_decisions.csv",
            figure3,
            out / "fig3_feature_coverage.csv",
            out / "table_agreement_by_family.csv",
        ]
    report = dict(
        evaluation_subjects=sorted(ev),
        development_subjects=sorted(dev),
        evaluated_clips=int(clips.cohort.eq("evaluation").sum()),
        evaluated_native_frames=int(
            audit.loc[audit.cohort.eq("evaluation"), "samples"].sum()
        ),
        recorded_conditions=int(coverage.clips.gt(0).sum()),
        missing_conditions=coverage.loc[
            coverage.clips.eq(0), ["subject", "task", "condition"]
        ].to_dict("records"),
        sensors_per_clip=len(SITES),
        native_sample_clock_verified=True,
        hashes={str(f): digest(f) for f in files},
    )
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    if not initial:
        original_path = r.FIG / figure3.name
        with TemporaryDirectory(dir=r.FIG) as folder:
            replacement = Path(folder) / figure3.name
            copyfile(figure3, replacement)
            replacement.replace(original_path)
        print("Published", original_path, flush=True)
    print(
        "Verified",
        len(clips),
        "files and",
        len(named),
        "named participant rows",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", action="store_true")
    verify(parser.parse_args().initial)
