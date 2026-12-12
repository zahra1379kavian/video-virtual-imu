"""Full-recording worn features, including the visits whose camera was off."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import h5py
import numpy as np
import pandas as pd
import reconstruct_virtual_imus as m
from sensor_reconstruction.compare_pilot import load_trial


def inputs():
    inventory = pd.read_csv(m.p.RUN / "manifest.csv")
    subjects_root = Path(inventory.source_video.iloc[0]).parents[2]
    visits = m.catalog().query("cohort=='evaluation'")
    preferred = {}
    for corr in (
        visits[["subject", "task", "condition", "real_aligned_imu"]]
        .drop_duplicates()
        .itertuples()
    ):
        with h5py.File(corr.real_aligned_imu) as h:
            meta = json.loads(h.attrs["alignment_metadata"])
            assert (meta["subject"], meta["task"], meta["condition"]) == (
                corr.subject,
                corr.task,
                corr.condition,
            )
            preferred[corr.subject, corr.task, corr.condition] = Path(
                h.attrs["imu_source"]
            ).resolve()
    records = []
    for subject in sorted(visits.subject.unique()):
        lookup = {}
        for file in (subjects_root / subject / "imu/cleanData").glob("*.h5"):
            with h5py.File(file) as h:
                k = subject, h.attrs.get("task", ""), h.attrs.get("condition", "")
            lookup.setdefault(k, []).append(file)
        for task, cond in [
            ("walk", "6min"),
            ("turn_360", "1x"),
            ("sit_to_stand", "5x"),
            ("tug", "3m_walkway"),
            ("sway", "eyes_open"),
            ("sway", "eyes_closed"),
        ]:
            key = subject, task, cond
            candidates = lookup.get(key, [])
            path = preferred.get(key)
            if path is None:
                if len(candidates) != 1:
                    raise ValueError((key, candidates, path))
                path = candidates[0]
            records.append(
                dict(
                    subject=subject,
                    task=task,
                    condition=cond,
                    cohort="evaluation",
                    real_aligned_imu=str(path),
                )
            )
    assert len(records) == 210
    return records


def extract(row):
    trial = load_trial(row["real_aligned_imu"])
    assert trial["subject"] == row["subject"] and trial["task"] == row["task"]
    row["recorded_condition"] = trial["condition"]
    if trial["condition"] != row["condition"]:
        trial.update(condition=row["condition"], condition_status="corrected")
    row["trial_id"] = row["subject"] + "_" + trial["clean_path"].stem
    with TemporaryDirectory() as tmp:
        values, _ = m.movement_features(trial, row, Path(tmp))
    frame = pd.DataFrame(values).reindex(
        columns=[*m.p.FEATURE_KEYS, "value", "status", "notes"]
    )
    frame[m.p.FEATURE_KEYS] = frame[m.p.FEATURE_KEYS].fillna("").astype(str)
    frame = m.normalize_feature_ids(frame)
    frame["value"] = pd.to_numeric(frame.value, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    return (
        frame.groupby(m.p.FEATURE_KEYS, as_index=False)
        .agg(
            worn_full=("value", "mean"),
            finite_observations=("value", "count"),
            extractor_note=("notes", "first"),
        )
        .assign(**row)
    )


if __name__ == "__main__":
    records = inputs()
    with ProcessPoolExecutor(8) as pool:
        frames = list(pool.map(extract, records))
    table = pd.concat(frames, ignore_index=True)
    table.to_csv(m.OUT / "full_recording_worn_features.csv.gz", index=False)
    print(
        len(records),
        "visits;",
        len(table),
        "feature rows;",
        table.worn_full.notna().sum(),
        "finite",
        flush=True,
    )
