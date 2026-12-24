"""Clinical feature agreement with the study's own extractor and feature families.

extract <method>   runs the project's gait and balance extractor on a method's full signals for every clip
                   that has a prediction, and stores clip-level values in private/features/<method>.csv.gz
agree <m1,m2,...>  ICC(A,1) and Pearson r across people for the report's 1,164 features, using the study's
                   stored worn, body and routed clip values and the same pairing rule: a clip counts only if
                   every compared source has a value, clips are averaged within person, and a feature needs
                   at least ten people.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd

import splits
import vimu

warnings.filterwarnings("ignore")
FEATURES = vimu.PRIVATE / "features"
PRED = vimu.PRIVATE / "pred"
KEYS = ["task", "condition", "feature", "measure", "side", "axis", "unit", "sensors", "signal_source", "sway_feature_id"]
STORED_CLIPS = Path(os.environ["VIRTUAL_IMU_PAPER_OUTPUT"]) / "clip_features.csv.gz"
FAMILIES = Path(os.environ["CLAUDE_TRY"]).parent / "work/problem2/figures/paper_alltracker/fig3_feature_coverage.csv"
STORED = {"worn": "worn", "body": "body", "rout": "routed"}
MIN_PEOPLE = 10


def extract_clip(job):
    method, row = job
    method, _, orientation = method.partition("@")     # "<method>@nominal": keep the body model's own orientation
    import followup
    import reconstruct_virtual_imus as m
    from motion import kinematics_values
    from scipy.spatial.transform import Rotation

    path = PRED / method / f"{row['clip_id']}.npz"
    if not path.exists():
        return None
    with np.load(path) as f:
        if "acc" not in f.files:
            raise ValueError(f"{method} has no assembled signals; run stages.py assemble first")
        acc, gyr, quat = f["acc"].astype(float), f["gyr"].astype(float), f["quat"].astype(float)
    real, body, _ = followup.unpack(row)
    dt = np.diff(body["video_t"])
    changes = {}
    for i, sid in enumerate(vimu.SITES):
        if orientation == "nominal":
            # accelerometer and gyroscope in the mounted frame; orientation and angles exactly as the study exports them
            changes[sid] = dict(Accelerometer=acc[i], Gyroscope=gyr[i])
        else:
            rot = Rotation.from_quat(quat[i][:, [1, 2, 3, 0]])
            changes[sid] = kinematics_values(rot, acc[i], dt) | dict(Gyroscope=gyr[i])
    trial = m.p.replace(body, changes)
    method = method + ("@" + orientation if orientation else "")
    try:
        with TemporaryDirectory() as tmp:
            values, _ = m.movement_features(trial, dict(row), Path(tmp))
    except Exception as error:
        return pd.DataFrame([dict(clip_id=row["clip_id"], status=f"failed: {type(error).__name__}: {error}")])
    frame = pd.DataFrame(values).reindex(columns=[*m.p.FEATURE_KEYS, "value"])
    frame[m.p.FEATURE_KEYS] = frame[m.p.FEATURE_KEYS].fillna("").astype(str)
    frame = m.normalize_feature_ids(frame)
    frame["value"] = pd.to_numeric(frame.value, errors="coerce")
    frame = frame.dropna(subset=["value"]).groupby(m.p.FEATURE_KEYS, as_index=False).value.mean()
    return frame.assign(clip_id=row["clip_id"], subject=row["subject"], task=row["task"], condition=row["condition"], method=method)


def extract(method, workers=24, limit=None):
    import followup

    FEATURES.mkdir(exist_ok=True)
    rows = followup.catalog()
    have = {p.stem for p in (PRED / method.partition("@")[0]).glob("*.npz")}
    rows = rows[rows.clip_id.isin(have)]
    if limit:
        rows = rows.groupby("task", group_keys=False).head(limit)
    jobs = [(method, r) for r in rows.to_dict("records")]
    with ProcessPoolExecutor(workers) as pool:
        frames = [f for f in pool.map(extract_clip, jobs, chunksize=2) if f is not None]
    table = pd.concat(frames, ignore_index=True)
    failed = table[table.get("status", pd.Series(dtype=str)).notna()] if "status" in table else table.iloc[:0]
    if len(failed):
        print("failed clips:", len(failed), failed.status.value_counts().head(3).to_dict())
        table = table[table.status.isna()].drop(columns="status")
    table.to_csv(FEATURES / f"{method}.csv.gz", index=False)
    print(method, "clips", table.clip_id.nunique(), "rows", len(table))
    return table


def rank_r(a, b):
    """Spearman's rank correlation: what a model trained and tested on one kind of signal can use."""
    from scipy.stats import rankdata
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def icc(a, b):
    values = np.column_stack([a, b])
    n = len(values)
    if n < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    row, col, mean = values.mean(1), values.mean(0), values.mean()
    between = 2 * np.sum((row - mean) ** 2) / (n - 1)
    source = n * np.sum((col - mean) ** 2)
    resid = np.sum((values - row[:, None] - col + mean) ** 2) / (n - 1)
    denom = between + resid + (2 / n) * (source - resid)
    return (between - resid) / denom if denom > 1e-15 else np.nan


_STORED_CACHE = {}


def stored_clips():
    if "t" not in _STORED_CACHE:
        t = pd.read_csv(STORED_CLIPS, dtype={k: str for k in KEYS}, keep_default_na=False, low_memory=False)
        t = t[t.method.isin(STORED.values())]
        t["value"] = pd.to_numeric(t.value, errors="coerce")
        _STORED_CACHE["t"] = t[["method", "clip_id", "subject", *KEYS, "value"]]
    return _STORED_CACHE["t"]


def load_method(name):
    if name in STORED:
        t = stored_clips()
        return t[t.method.eq(STORED[name])].assign(method=name)
    t = pd.read_csv(FEATURES / f"{name}.csv.gz", dtype={k: str for k in KEYS}, keep_default_na=False, low_memory=False)
    t["value"] = pd.to_numeric(t.value, errors="coerce")
    return t[["method", "clip_id", "subject", *KEYS, "value"]]


def agreement(methods, roles=("explore",), return_people=False):
    """Per-feature ICC and Pearson r for each method against worn, on commonly available clips and people."""
    split = splits.people()
    people = [p for role in roles for p in split[role]]
    families = pd.read_csv(FAMILIES, dtype={k: str for k in KEYS}, keep_default_na=False)
    families = families[families.figure3_status.eq("included")][KEYS + ["family"]]
    families["family"] = families.family.replace({"Sensor coordination": "Limb & trunk coordination", "Count": "Counting"})
    tables = pd.concat([load_method(n) for n in ["worn", *methods]], ignore_index=True)
    tables = tables[tables.subject.isin(people)].merge(families, on=KEYS)
    wide = tables.pivot_table(index=["clip_id", "subject", "family", *KEYS], columns="method", values="value", aggfunc="mean")
    wide = wide.dropna(subset=["worn", *methods])                       # the same clips for every source
    person = wide.groupby(level=["subject", "family", *KEYS]).mean().reset_index()
    rows = []
    for key, g in person.groupby(["family", *KEYS], sort=False):
        if len(g) < MIN_PEOPLE:
            continue
        a = g.worn.to_numpy(float)
        for name in methods:
            b = g[name].to_numpy(float)
            rows.append(dict(zip(["family", *KEYS], key)) | dict(
                method=name, people=len(g), icc=icc(a, b),
                pearson=np.corrcoef(a, b)[0, 1] if np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan,
                spearman=rank_r(a, b),
                bias=float(np.mean(b - a)), worn_sd=float(np.std(a, ddof=1)),
                ratio=float(np.mean(np.abs(b)) / np.mean(np.abs(a))) if np.mean(np.abs(a)) > 0 else np.nan))
    table = pd.DataFrame(rows)
    if return_people:
        kept = table.drop_duplicates(["family", *KEYS])[["family", *KEYS]]
        return table, person.merge(kept, on=["family", *KEYS])
    return table


def by_family(table, value="icc"):
    task = table.task + np.where(table.task.eq("sway"), " " + table.condition.str.replace("eyes_", ""), "")
    t = table.assign(cell=task)
    out = t.groupby(["family", "cell", "method"])[value].median().unstack("method")
    out["features"] = t.groupby(["family", "cell"]).apply(lambda g: g.drop_duplicates(KEYS).shape[0])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["extract", "agree"])
    parser.add_argument("methods")
    parser.add_argument("--roles", default="explore")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.action == "extract":
        for name in args.methods.split(","):
            extract(name, args.workers, args.limit)
    else:
        pd.set_option("display.width", 250)
        table = agreement(args.methods.split(","), tuple(args.roles.split(",")))
        print("features with at least", MIN_PEOPLE, "people:", table.drop_duplicates(["family", *KEYS]).shape[0])
        print("\nmedian ICC by family and task\n", by_family(table).round(2).to_string())
        print("\nmedian Pearson r by family and task\n", by_family(table, "pearson").round(2).to_string())
        overall = table.groupby("method")[["icc", "pearson"]].median().round(3)
        print("\nmedian over all features\n", overall.to_string())
