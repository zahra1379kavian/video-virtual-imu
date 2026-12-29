"""Regenerate the two prior-year fall-history AUC plots on the lab server.

From this repository, run
    ~/fall_project/.venv/bin/python Claude_try/new_pipline/14_fall_history/htd_refine_auc.py

This reuses the original Frozen-Probe Fusion code, dataset, pretrained encoder
and video branch in ~/fall_project. HTD-Refine motion drives all 15 virtual
sensors. The second pass uses the revised paper's quiet-stance correction
where it was triggered. Both use the original fall-history population,
including development participants, restricted per test to available clips.

All subject-level intermediates go in a fresh private temporary directory.
Only aggregate PNGs are saved. The unadjusted 0.06 display threshold matches
the reference plot. The printed p36 values use one 36-model family per variant.
"""

import os
import sys
import json
import shutil
import tempfile
import multiprocessing as mp
from pathlib import Path
from time import monotonic
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["FPF_VIRTUAL_SOURCE"] = "gvhmr_wimusim"
os.environ["MPLBACKEND"] = "Agg"

PIPELINE = Path(__file__).resolve().parents[1]
OUTPUT = PIPELINE / "figures/revised/supplement/09_fall_history"
REFINED = PIPELINE / "01b_body/private/htdref"
CORRECTED = PIPELINE / "12_followup/private/sets/htd_quiet_dn"
sys.path[:0] = [str(Path.home() / "fall_project"), str(PIPELINE.parent / "lib")]

import h5py
import torch
import pandas as pd
import numpy as np
import vimu
from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev
from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU import (
    evaluate as ve,
    gvhmr_wimusim as gv,
    inputs,
    prepare as prep,
)
from classification_predictio_task.analysis.Claude_suggestion_FPF import plot_results as plot
from classification_predictio_task.analysis.Claude_suggestion_FPF.virtual_IMU import plot as vplot
from matplotlib import pyplot as plt, font_manager

LABEL = "prior2"


def clips():
    rows = prep.catalog(prep.ROOT.resolve())
    x = rows[rows.clip_id.isin({f.stem for f in REFINED.glob("*.npz")})].copy()
    longest = x.groupby(["subject", "task", "condition"]).samples.transform("max")
    x["fallback"] = (longest < 3 * prep.signals.NATIVE_HZ) & x.samples.eq(longest)
    # Snapshot used in the comparison. Do not fill gaps with unrefined GVHMR.
    assert len(x) == 1009
    return x


def extract_clip(row):
    """Use the verified file only for metadata and the clock. Replace every IMU channel."""

    use_correction = row.pop("complement")
    folder = CORRECTED if use_correction else REFINED
    method = "HTD-Refine + WIMUSim" + (" + sway correction" if use_correction else "")
    cid = row["clip_id"]
    src = folder / (cid + ".npz")
    assert prep.sha256(row["path"]) == row["sha256"]
    with tempfile.TemporaryDirectory() as w:
        f = Path(w) / "trial.h5"
        shutil.copyfile(row["path"], f)
        with np.load(src) as sig, h5py.File(f, "r+") as h:
            assert h.attrs["clip_id"] == cid
            h.attrs.update(imu_source=str(f), reconstruction=method)
            source = json.loads(h.attrs["simulation_provenance"])
            source.update(htd_source=str(src), htd_sha256=prep.sha256(src))
            h.attrs["simulation_provenance"] = json.dumps(source)
            assert set(h["Native/Sensors"]) == set(vimu.SITES)
            acc, gyr, quat = sig["acc"], sig["gyr"], sig["quat"]
            assert np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=2.0e-5)
            for i, sid in enumerate(vimu.SITES):
                g = h["Native/Sensors/" + sid]
                vals = gv.sensor_values(
                    dict(orientation=quat[i], acceleration=acc[i], gyroscope=gyr[i]), slice(None)
                )
                for key, val in vals.items():
                    assert val.shape == g[key].shape and np.isfinite(val).all(), (
                        key,
                        val.shape,
                        g[key].shape,
                    )
                    g[key][...] = val
        prep.METHOD = method
        info, frames, values = prep.extract(dict(row, path=f, sha256=prep.sha256(f)))
        info.update(path=src, sha256=source["htd_sha256"])
        return info, frames, values


def persist(rows, tables, batches, where):
    """Match the original all-site encoder pooling and participant-level feature medians."""
    where.mkdir(exist_ok=True)
    records = pd.DataFrame(rows)
    vectors = np.concatenate(batches)
    index = records.index.repeat(records.windows)
    assert len(index) == len(vectors)
    groups = records.loc[index].groupby(["subject", "task"]).indices
    array = vectors[:, :3].mean(1)
    out = []
    for (subject, task), take in groups.items():
        clips_used = records.loc[index[take].unique()]
        info = dict(
            subject=subject,
            task=task,
            source="virtual_imu",
            recordings=len(clips_used),
            windows=len(take),
            seconds=clips_used.seconds.sum(),
            fallback=clips_used.fallback.any(),
        )
        out.append(info | dict(zip(prep.COLUMNS, array[take].mean(0).astype(float))))
    result = pd.DataFrame(out)
    assert (
        len(result) == records.groupby(["subject", "task"]).ngroups
        and np.isfinite(result[prep.COLUMNS]).all().all()
    )
    result.to_csv(where / "embeddings_imu_all15.csv", index=False)
    prep.save_features(tables, where)
    print(
        where.name,
        result.groupby("task").subject.nunique().to_dict(),
        len(index),
        "windows",
        result.fallback.sum(),
        "rescues",
        flush=True,
    )


def prepare_inputs(work):
    t = monotonic()
    rec = clips()
    ext = rec[rec.clip_id.isin({f.stem for f in CORRECTED.glob("*.npz")})]
    print("Signal coverage", len(rec), len(ext), ext.groupby(["task", "condition"]).size(), flush=True)
    assert len(ext) == 75 and set(ext.task) == {"sway"}
    rows = pd.concat([rec.assign(complement=False), ext.assign(complement=True)], ignore_index=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    a, b, bat, pending = [], [], [], []
    with ProcessPoolExecutor(max_workers=14, mp_context=mp.get_context("fork")) as pool:
        jobs = pool.map(extract_clip, rows.to_dict("records"), chunksize=3)
        model = prep.load_encoder(device="cuda:0")
        for i, (inf, frames, vals) in enumerate(jobs, 1):
            a.append(inf)
            b.append(vals)
            pending.extend(frames)
            if len(pending) >= 32 or i in (len(rec), len(rows)):
                bat.append(prep.embed(model, np.concatenate(pending)).reshape(len(pending), 4, -1))
                pending.clear()
            if i % 100 == 0:
                print(i, len(rows), round(monotonic() - t, 1), "s", flush=True)
    vecs = np.concatenate(bat)
    parts = np.split(vecs, np.cumsum([x["windows"] for x in a])[:-1])
    persist(a[: len(rec)], b[: len(rec)], parts[: len(rec)], work / "plain")
    last = {v["clip_id"]: i for i, v in enumerate(a)}
    idx = [last[x["clip_id"]] for x in a[: len(rec)]]
    persist([a[j] for j in idx], [b[j] for j in idx], [parts[j] for j in idx], work / "corrected")
    print("Done", round(monotonic() - t, 1), "s")


def get_draws(state):
    truth = ev.legacy.make_label(state["labels"], LABEL).dropna().astype(int)
    values = np.stack(
        [truth.to_numpy()]
        + [
            np.random.default_rng([i, ev.LABELS.index(LABEL)]).permutation(truth.to_numpy())
            for i in range(ve.DRAWS)
        ]
    )
    return truth, values


def setup(work, variant):
    """Validate original inputs, replace the IMU branch, then pair with the fixed video cohort."""
    state = inputs.load()
    folder = work / variant
    table = pd.read_csv(folder / "embeddings_imu_all15.csv")
    assert table.source.eq("virtual_imu").all()
    assert (
        not table.duplicated(["subject", "task"]).any() and np.isfinite(table[inputs.COLUMNS]).all().all()
    )
    catalog = pd.read_csv(folder / "feature_catalog.csv").set_index("feature_id")
    assert catalog.modality.eq("virtual_imu").all()
    frame = pd.read_csv(folder / "subject_features.csv", usecols=["subject", *catalog.index]).set_index(
        "subject"
    )
    frame = frame.replace([np.inf, -np.inf], np.nan)
    paired = {}
    truth, values = get_draws(state)
    for task in ev.TASKS:
        candidates = catalog.loc[frame.columns].loc[lambda f: f.movement_group.eq(task)]
        vectors = table.loc[table.task.eq(task)].sort_values("subject")
        who = vectors.subject.tolist()
        assert set(who) <= set(state["embedding_subjects"]["video", task])
        assert len(candidates) > 0
        state["embedding_subjects"]["imu", task] = who
        state["embedding"]["imu", task] = vectors[inputs.COLUMNS].to_numpy()
        state["features"]["imu", task] = frame[candidates.index], candidates
        paired[task] = [s for s in state["paired"][task] if s in truth.index and s in who]
    state["paired"] = paired
    state["short"] = set(table.loc[table.fallback, ["task", "subject"]].itertuples(index=False, name=None))
    ev.STATE.clear()
    ev.STATE.update(state)
    assert ev.STRENGTH == 1 and ev.FEATURE_COUNT == 20
    # Keep the original draws paired across all six tasks. Replace any draw
    # with too few cases to hold out a case and still fit two classes.
    seed = ve.DRAWS
    block = [truth.index.get_indexer(c) for c in paired.values()]

    def ok(y):
        return all(2 <= y[ids].sum() <= len(ids) - 2 for ids in block)

    skip = []
    for i in range(1, len(values)):
        if ok(values[i]):
            continue
        skip.append(i - 1)
        while not ok(values[i]):
            values[i] = np.random.default_rng([seed, ev.LABELS.index(LABEL)]).permutation(truth.to_numpy())
            seed += 1
    print("Replaced", skip, "with seeds ending at", seed - 1, flush=True)
    assert skip == [449] and seed == 501
    draws = {task: values[:, truth.index.get_indexer(c)] for task, c in paired.items()}
    assert all(y[0].sum() == 6 and y.sum(1).min() >= 2 for y in draws.values())
    return paired, draws, skip


def group_path(work, variant, t):
    # Only stance recordings change, so both versions share the four moving-task fits.
    return work / ("plain" if variant == "corrected" and not t.startswith("sway") else variant) / "fits"


def fit(work):
    start = monotonic()
    workers = 20
    for variant in ["plain", "corrected"]:
        paired, draws, _ = setup(work, variant)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
            for t in ["sit_to_stand", "sway_eyes_closed", "sway_eyes_open", "turn_360", "walking", "tug"]:
                if variant == "corrected" and not t.startswith("sway"):
                    continue
                print("Start", variant, t, len(paired[t]), flush=True)
                path = ve.run_group(
                    pool, group_path(work, variant, t), LABEL, t, paired[t], draws[t], workers
                )
                a = ev.pair_auc(pd.read_csv(path / "pairs.csv", float_precision="round_trip")).reset_index(
                    name="auc"
                )
                print(
                    "Finished",
                    variant,
                    t,
                    a[a.arm.eq("embedding+features")].set_index("modality").auc.round(4).to_dict(),
                    round(monotonic() - start, 2),
                    "s",
                    flush=True,
                )


def reports(work, variant):
    cohort, _, skip = setup(work, variant)
    saved = {}
    for task, members in cohort.items():
        folder = group_path(work, variant, task) / f"{LABEL}_{task}_{len(members)}"
        checks = json.loads((folder / "complete.json").read_text())
        for key in ["pairs", "permutation"]:
            file = folder / (key + ".csv")
            assert ev.sha256(file) == checks[file.name]
            saved.setdefault(key, []).append(pd.read_csv(file, float_precision="round_trip"))
    pairs = pd.concat(saved["pairs"], ignore_index=True)
    null = pd.concat(saved["permutation"], ignore_index=True)
    _, _, summary = ev.summarise(pairs, [])
    assert not null.duplicated(ev.KEYS + ["permutation"]).any()
    assert len(summary) == 54 and null.groupby(ev.KEYS).size().eq(ve.DRAWS).all()
    values = (
        null.pivot(index=ev.KEYS, columns="permutation", values="auc")
        .loc[summary.set_index(ev.KEYS).index]
        .to_numpy()
    )
    summary["permutation_p"] = (1 + (values >= summary.auc.to_numpy()[:, None] - 1e-12).sum(1)) / (
        1 + values.shape[1]
    )
    family = null[null.arm.isin(ev.MAIN_ARMS)]
    assert family.groupby("permutation").size().eq(36).all()
    maxima = family.groupby("permutation").auc.max().to_numpy()
    summary["p36"] = (1 + (maxima[None, :] >= summary.auc.to_numpy()[:, None] - 1e-12).sum(1)) / (
        ve.DRAWS + 1
    )
    # Compare identical video-only cohorts to the saved original results, including the common shuffles.
    old = pd.read_csv(ve.MAIN / "summary.csv")
    old = old[(old.analysis == "paired") & (old.modality == "video") & (old.label == LABEL)]
    original = pd.read_csv(ve.MAIN / "permutation.csv")
    fields = ["auc", "auc_without_one_case_min", "auc_without_one_case_max"]
    shared = []
    for task, people in cohort.items():
        a = old[old.task == task].sort_values("arm")
        b = summary[(summary.task == task) & (summary.modality == "video")].sort_values("arm")
        if int(a.n.iloc[0]) == len(people):
            shared.append(task)
            np.testing.assert_allclose(a[fields], b[fields], rtol=0, atol=1.0e-12)

    def common(df):
        sub = df[
            (df.analysis == "paired")
            & (df.label == LABEL)
            & (df.modality == "video")
            & df.task.isin(shared)
            & ~df.permutation.isin(skip)
        ]
        return sub.sort_values(ev.KEYS + ["permutation"]).auc.to_numpy()

    assert len(common(null)) == 3 * len(shared) * (ve.DRAWS - len(skip))
    np.testing.assert_allclose(common(null), common(original), rtol=0, atol=1e-12)
    print(
        "Reproduced saved video results for", shared, "including", len(common(null)), "permutation results"
    )
    shown = summary[summary.arm.eq(plot.HEADLINE)]
    for row in shown.itertuples():
        low, high = plot.chance_range(null, LABEL, "paired", row.task, row.modality, plot.HEADLINE)
        assert (row.auc > high + 1e-12) == (row.permutation_p < 0.06)
        assert row.auc_without_one_case_min <= row.auc <= row.auc_without_one_case_max
    print(variant)
    print(
        shown[
            [
                "task",
                "n",
                "cases",
                "modality",
                "auc",
                "auc_without_one_case_min",
                "auc_without_one_case_max",
                "permutation_p",
                "p36",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    return summary, null


def draw(summary, null, variant, out):
    for weight in ("normal", "bold"):
        font = font_manager.findfont(
            font_manager.FontProperties(family="Times New Roman", weight=weight), fallback_to_default=False
        )
        assert font_manager.FontProperties(fname=font).get_name() == "Times New Roman"
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
    alpha = 0.06
    method = "GVHMR + HTD-Refine + WIMUSim"
    if variant == "corrected":
        method += " + sway correction"
    sizes = summary.groupby("task").n.first()
    names = {k: f"{v} (n = {int(sizes[k])})" for k, v in plot.TASK_NAMES.items()}
    title = {LABEL: f"{method}  ·  {plot.SHORT[LABEL]}"}
    save = vplot.result_writer(summary, alpha)
    with patch.multiple(plot, TASK_NAMES=names, SHORT=title, USES=vplot.USES, ALPHA=alpha, save=save):
        assert plot.auc_figure(summary, null, LABEL, out, None)
    return out / f"{LABEL}_auc_by_test.png"


def publish(work, output):
    output.mkdir(parents=True, exist_ok=True)
    for variant, name in [("plain", "htd_refine"), ("corrected", "htd_refine_sway_correction")]:
        summary, null = reports(work, variant)
        png = draw(summary, null, variant, work / variant)
        shutil.copyfile(png, output / f"{name}_{png.name}")


if __name__ == "__main__":
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="htd_fall_history_") as staging:
        workdir = Path(staging)
        prepare_inputs(workdir)
        fit(workdir)
        publish(workdir, OUTPUT)
