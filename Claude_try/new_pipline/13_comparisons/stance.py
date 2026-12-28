"""Sparse stance overrides. Reuse the paper functions, changing one argument or term per test."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from unittest.mock import patch

import numpy as np
import pandas as pd
import quiet
import sway
import tracks
import vimu
from scipy.spatial.transform import Rotation

from study import OVERLAYS, PRIVATE, REF, SETS, cohort, folder, write_npz

LIMITS = {
    "fast": {"SPEED": 0.06},
    "slow": {"SPEED": 0.04},
    "short": {"HOLD": 5.0},
    "long": {"HOLD": 15.0},
    "low": {"UPRIGHT": 0.40},
    "high": {"UPRIGHT": 0.50},
}
CACHED = {"htd_uniform_quiet_dn", "htd_quiet_cont"}
ABLATE = [k for k, b in OVERLAYS.items() if b in ("htdref", "gv", "matched", "htd_uniform")]
EXTERNAL = [k for k in OVERLAYS if k not in ABLATE]


def separate(clip, disp, sl, variant):
    part = {k: clip[k][:, sl] for k in ("body_quat", "body_pos")} | {"fs": clip["fs"], "t": clip["t"][sl]}
    lean = sway.pendulum(part, disp[sl], translation=False)[0]
    if variant == "gravity":
        return lean
    # Remove just the varying gravity vector. The unchanged static gravity
    # prevents a spurious 1 g discontinuity when the correction ramps in.
    q = part["body_quat"]
    up = np.stack([Rotation.from_quat(x[:, [1, 2, 3, 0]]).mean().inv().apply([0, 0, sway.G]) for x in q])
    return sway.pendulum(part, disp[sl], translation=True)[0] - lean + up[:, None, :]


def apply_arm(clip, cid, height, acc, name):
    if name in CACHED:
        path = SETS / name / (cid + ".npz")
        if path.is_file():
            with np.load(path) as d:
                return d["acc"], d["gate"], {"views": np.nan}
        return acc, np.zeros(len(clip["t"])), {"views": 0}
    options = {
        "denoise": name not in ("raw_views", "one_view"),
        "band": (0.1, 2.0) if name in ("lk2", "at2") else quiet.BAND,
    }
    with patch.multiple(quiet, **(LIMITS.get(name) or {"SPEED": quiet.SPEED})):
        q, stretches = quiet.gate(clip, height)
        if not stretches:
            return acc, q, {"views": 0}
        if name in ("gravity", "translation"):
            with patch.object(quiet, "pendulum", partial(separate, variant=name)):
                return quiet.apply(clip, cid, height, acc, **options)
        if name == "one_view":
            with patch.object(tracks, "views", partial(tracks.views, main_only=True)):
                return quiet.apply(clip, cid, height, acc, **options)
        if name == "at2":
            with patch.object(quiet, "displacement", partial(quiet.displacement, tracker="at10")):
                return quiet.apply(clip, cid, height, acc, **options)
        return quiet.apply(clip, cid, height, acc, **options)


def run(job):
    row, base, variants = job
    cid = row["clip_id"]
    file = cid + ".npz"
    with np.load(vimu.CACHE / file) as d:
        clip = {k: d[k] for k in ("fs", "video_t", "t")}
    with np.load(folder(base) / file) as d:
        acc, gyr, quat = d["acc"].astype(float), d["gyr"], d["quat"]
        clip.update(body_pos=d["pos"], body_quat=quat)
    notes = []
    for name in variants:
        out, q, extra = apply_arm(clip, cid, quiet.body_height(row), acc, name)
        active = bool(np.any(q > 0))
        path = folder(name) / file
        assert np.isfinite(out).all()
        if name == REF:
            # Guard against both code drift and using the wrong paper model.
            assert active == path.is_file()
            if active:
                with np.load(path) as ref:
                    np.testing.assert_array_equal(out.astype("f"), ref["acc"])
                    np.testing.assert_array_equal(gyr, ref["gyr"])
                    np.testing.assert_array_equal(quat, ref["quat"])
        if name not in CACHED:
            np.testing.assert_array_equal(out[3:], acc[3:])
            np.testing.assert_array_equal(out[:, q == 0], acc[:, q == 0])
            if name != REF and active:
                write_npz(path, acc=out.astype("f"), gyr=gyr, quat=quat, gate=q.astype("f"))
            if not active:
                assert not path.exists(), f"Stale override {path}"
        else:
            np.testing.assert_allclose(out[3:], acc[3:], atol=1e-6)
        changed = np.any(np.abs(out[0] - acc[0]) > 1e-5, axis=-1)
        notes.append(
            {
                "method": name,
                "task": row["task"],
                "clip_id": cid,
                "subject": row["subject"],
                "active": int(active),
                "samples": len(q),
                "weight": q.sum(),
                "changed": int(changed.sum()),
                "views": extra.get("views", 0),
            }
        )
    return notes


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=["ablation", "external"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    methods = ABLATE if args.panel == "ablation" else EXTERNAL
    variants = {
        b: [n for n in methods if OVERLAYS[n] == b] for b in dict.fromkeys(OVERLAYS[n] for n in methods)
    }
    tasks = [(row, b, arms) for row in cohort().to_dict("records") for b, arms in variants.items()]
    notes = []
    last = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        while tasks:
            done = [(r, b, a) for r, b, a in tasks if (folder(b) / (r["clip_id"] + ".npz")).is_file()]
            if not done:
                if not args.wait or time.monotonic() - last > 900:
                    raise RuntimeError("Missing simulated motion")
                time.sleep(5)
                continue
            for j, result in enumerate(pool.map(run, done), 1):
                last = time.monotonic()
                notes.extend(result)
                if j % 200 == 0 or j == len(done):
                    print(j, len(done), "remaining", len(tasks) - j, flush=True)
            finished = {(r["clip_id"], b) for r, b, _ in done}
            tasks = [(r, b, a) for r, b, a in tasks if (r["clip_id"], b) not in finished]
    df = pd.DataFrame(notes)
    assert df.groupby("method").size().eq(969).all()
    df.to_pickle(PRIVATE / f"{args.panel}_gate.pkl")
    print(df.groupby("method").active.sum())
