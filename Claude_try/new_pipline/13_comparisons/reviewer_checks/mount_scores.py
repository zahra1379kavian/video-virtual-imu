"""5b. Run the frozen quiet correction and extractor on both WIMUSim perturbations."""

import argparse
import os
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import agreement
import clinical
import measure
import numpy as np
import pandas as pd
import quiet
import score
import study
import vimu

from review_data import LOCAL, OUT, REF, K, definitions, save
from wavesensitivity import INDEX, METRICS, run_jobs, summarize

NAMES = {-3: "minus_3cm", 0: REF, 3: "plus_3cm"}
RESULTS = LOCAL / "mount_scores"


def one(row):
    cid = row["clip_id"]
    path = RESULTS / (cid + ".pkl")
    if os.environ.get("FRESH") != "1" and path.exists():
        return
    f = cid + ".npz"
    with np.load(vimu.CACHE / f) as cache:
        c = {k: cache[k] for k in ("fs", "t", "video_t", "real_acc", "real_gyr", "real_valid", "body_valid")}
    with np.load(study.folder(measure.config(REF, cid)) / f) as base:
        acc = {0: base["acc"].astype(float)}
        gyr = base["gyr"]
        quat = base["quat"]
    tables, active = {}, {}
    for cm in [-3, 3]:
        with np.load(LOCAL / "mounts" / str(cm) / f) as sim:
            np.testing.assert_array_equal(gyr, sim["gyr"])
            np.testing.assert_array_equal(quat, sim["quat"])
            clip = {k: c[k] for k in ("fs", "t", "video_t")}
            clip.update(body_pos=sim["pos"], body_quat=quat)
            raw = sim["acc"]
        corrected, gate, _ = quiet.apply(clip, cid, quiet.body_height(row), raw, denoise=True)
        active[cm] = bool(np.any(gate > 0))
        # Match the original sparse override's storage precision.
        x = corrected.astype("f") if active[cm] else raw
        assert np.isfinite(x).all()
        acc[cm] = x.astype(float)
        with TemporaryDirectory(dir=LOCAL) as root:
            np.savez(Path(root) / f, acc=x, gyr=gyr, quat=quat)
            result = measure.extract.one((row.copy(), NAMES[cm], root, "own"))
        if "status" in result:
            raise RuntimeError(result.status.iloc[0])
        tables[cm] = result
    waves = []
    for signal, methods in [("acc", acc), ("gyr", {0: gyr.astype(float)})]:
        data = measure.wave_score(c, cid, methods, signal)
        if data:
            waves.append(
                pd.DataFrame(data, columns=["site", "region", "band", "cm", *METRICS]).assign(
                    signal=signal, clip_id=cid, task=row["task"], subject=row["subject"]
                )
            )
    tmp = path.with_suffix(".tmp")
    pd.to_pickle((tables, pd.concat(waves) if waves else None, active), tmp)
    tmp.replace(path)


def features(results):
    # Follow the exact paper intersection, adding both displaced methods.
    orig = pd.concat({m: agreement.original(m) for m in ["worn", *study.PAPER]}, axis=1).dropna()
    mask = orig.reset_index().merge(definitions()[K], on=K, validate="many_to_one")
    data = mask.set_index(agreement.KEY)[["worn", REF]].sort_index()
    assert len(data) == 7955
    for cm in [-3, 3]:
        parts = [t[cm] for t, _, _ in results if len(t[cm])]
        # Same numeric CSV round trip as agreement.read_new for tied features.
        buf = StringIO(pd.concat(parts, ignore_index=True).to_csv(index=False))
        df = pd.read_csv(buf, keep_default_na=False, dtype={k: str for k in K})
        df["value"] = pd.to_numeric(df.value, errors="coerce").replace([np.inf, -np.inf], np.nan)
        data[NAMES[cm]] = df.set_index(agreement.KEY, verify_integrity=True).value
    support = []
    for task, raw in [("all", data), *data.groupby(level="task")]:
        support.append(
            {
                "task": task,
                "reference": len(raw),
                "minus_3cm": raw.minus_3cm.count(),
                "plus_3cm": raw.plus_3cm.count(),
                "retained": len(raw.dropna()),
                "clips": raw.dropna().index.get_level_values("clip_id").nunique(),
            }
        )
    save(pd.DataFrame(support), "05_mount_support")
    people = agreement.people(data.dropna())
    methods = list(NAMES.values())
    _, avg = clinical.run(people, "evaluation", methods, OUT / "05_mount_entries.csv")
    groups, contrasts = score.groups(avg, methods)
    save(groups, "05_mount_groups")
    save(contrasts[contrasts.comparator.eq(REF)], "05_mount_contrasts")
    print(groups[["group", "method", "entries", "rho", "icc"]].round(5).to_string(index=False))


def collect(cat):
    results = [pd.read_pickle(RESULTS / (cid + ".pkl")) for cid in cat.clip_id]
    active = pd.DataFrame([a for _, _, a in results])
    active[0] = [(study.folder(REF) / (cid + ".npz")).exists() for cid in cat.clip_id]
    active = active.assign(task=cat.task.to_numpy()).melt(id_vars="task", var_name="cm", value_name="opened")
    save(
        active.groupby(["cm", "task"]).opened.agg(clips="size", activated="sum").reset_index(),
        "05_mount_stance",
    )
    features(results)
    waves = pd.concat([w for _, w, _ in results if w is not None])
    frames = {
        cm: g.set_index(INDEX, verify_integrity=True)[METRICS].sort_index() for cm, g in waves.groupby("cm")
    }
    old = pd.read_pickle(study.PRIVATE / (REF + "_waves.pkl")).set_index(INDEX)[METRICS].sort_index()
    pd.testing.assert_frame_equal(frames[0], old, atol=1e-10, rtol=1e-10)
    # Position changes cannot alter angular velocity. Equality checked above, every sample.
    unchanged = frames[0].xs("gyr", level="signal", drop_level=False)
    for k in [-3, 3]:
        frames[k] = pd.concat([frames[k], unchanged]).sort_index()
        assert frames[k].index.equals(frames[0].index)
    summarize("mount", frames, "cm", "cm")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    cat = study.cohort()
    source = measure.extract.followup.catalog().set_index("clip_id", verify_integrity=True)
    cases = cat.groupby("task").head(1) if args.pilot else cat
    jobs = source.loc[cases.clip_id].reset_index().to_dict("records")
    run_jobs(one, jobs, args.workers)
    if not args.pilot:
        collect(cat)
