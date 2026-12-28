"""Extract features and waveform statistics directly from each arm's own sensors.

A sparse arm contributes a different clip only when the stance gate opened.
Unchanged clips inherit the exact base measurement. A missing feature on a
changed clip remains missing, even when the base extractor returned it.
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import extract
import numpy as np
import pandas as pd
import vimu

import stance

# Only the waveform module imports pybullet transitively. Keep the study's NumPy and SciPy first.
sys.path.append(os.environ["VIRTUAL_IMU_STUDY_STORE"] + "/envs/gvhmr/lib/python3.10/site-packages")
from test import score as wave_score

from study import OVERLAYS, PAPER, PRIVATE, REF, cohort, folder

# Reference and GVHMR are recomputed to check both extraction and waveform scoring.
ARMS = {
    "anchor": ["gv", REF, "htdref"],
    "ablation": [m for m in stance.ABLATE if m not in PAPER and m != "htd_quiet_cont"]
    + ["htd_uniform_quiet_dn", "htd_quiet_cont"],
    "external": stance.EXTERNAL,
}
MEASURE = PRIVATE / "measure"


def config(name, cid):
    base = OVERLAYS.get(name, name)
    if name in OVERLAYS and (folder(name) / (cid + ".npz")).exists():
        return name
    return base


def process(job):
    name, row = job
    cid = row["clip_id"]
    f = cid + ".npz"
    dest = MEASURE / name / (cid + ".pkl")
    if dest.is_file():
        return
    if name in stance.EXTERNAL:
        note = stance.run((row, OVERLAYS[name], [name]))[0]
    else:
        note = None
    method = config(name, cid)
    # Sparse internal arms need only the changed files. All others go through
    # the full extractor so that the paired support can be audited.
    should_run = name not in ARMS["ablation"] or name == method
    if should_run:
        root = folder(method)
        t = extract.one((row.copy(), name, str(root), "own"))
        if "status" in t:
            raise RuntimeError(f"{name} {cid} {t.status.iloc[0]}")
        c = vimu.load(cid)
        data = []
        with np.load(root / f) as d:
            for sig in ["acc", "gyr"]:
                x = d[sig].astype(float)
                assert np.isfinite(x).all()
                stats = wave_score(c, cid, {name: x}, sig)
                data.extend([s + [sig] for s in stats])
        wave = pd.DataFrame(
            data, columns=["site", "region", "band", "method", "r", "ratio", "rmse", "fixed", "signal"]
        )
        wave = wave.assign(clip_id=cid, subject=row["subject"], task=row["task"])
        obj = t, wave, note
    else:
        obj = None, None, note
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    pd.to_pickle(obj, tmp)
    tmp.replace(dest)


def collect(panel, rows):
    gates = []
    for name in ARMS[panel]:
        parts = []
        for r in rows:
            cid = r["clip_id"]
            t, w, note = pd.read_pickle(MEASURE / name / (cid + ".pkl"))
            if note is not None:
                gates.append(note)
                assert note["active"] == int(config(name, cid) == name)
            if t is not None:
                parts.append((t, w))
            else:
                assert name in OVERLAYS and config(name, cid) != name
        t, w = [pd.concat(x, ignore_index=True) for x in zip(*parts)]
        assert len(parts) == 969 or name in ARMS["ablation"]
        t.to_pickle(PRIVATE / (name + "_features.pkl"))
        w.to_pickle(PRIVATE / (name + "_waves.pkl"))
        print(
            name,
            len(parts),
            "extracted",
            t.clip_id.nunique(),
            "waveform clips",
            w.clip_id.nunique(),
            flush=True,
        )
    if gates:
        df = pd.DataFrame(gates)
        assert df.groupby("method").size().eq(969).all()
        df.to_pickle(PRIVATE / "external_gate.pkl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=ARMS)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    rows = extract.followup.catalog()
    rows = rows[rows.clip_id.isin(cohort().clip_id)].sort_values("clip_id").to_dict("records")
    assert len(rows) == 969
    if args.panel == "ablation":
        gates = pd.read_pickle(PRIVATE / "ablation_gate.pkl")
        assert len(gates) == 969 * len(stance.ABLATE)
    tasks = [
        (m, r)
        for r in rows
        for m in ARMS[args.panel]
        if not (MEASURE / m / (r["clip_id"] + ".pkl")).exists()
    ]
    start = last = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        while tasks:
            done = [
                (m, r) for m, r in tasks if (folder(OVERLAYS.get(m, m)) / (r["clip_id"] + ".npz")).is_file()
            ]
            if not done:
                if not args.wait or time.monotonic() - last > 1200:
                    raise RuntimeError("Missing input signals")
                time.sleep(6)
                continue
            for i, _ in enumerate(pool.map(process, done, chunksize=3), start=1):
                last = time.monotonic()
                if i % 250 == 0 or i == len(done):
                    print(
                        i,
                        len(done),
                        "remaining",
                        len(tasks) - i,
                        "elapsed",
                        round(last - start, 2),
                        flush=True,
                    )
            finished = {(m, r["clip_id"]) for m, r in done}
            tasks = [(m, r) for m, r in tasks if (m, r["clip_id"]) not in finished]
    collect(args.panel, rows)
