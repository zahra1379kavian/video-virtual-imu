"""5b. Simulate fixed placement perturbations from saved HTD motion. Run with the gvhmr interpreter."""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from unittest.mock import patch

import compare
import numpy as np
import study
import torch
import vimu

SIM = compare.sim
NOMINAL = SIM.placements
DEST = study.PRIVATE / "reviewer_checks" / "mounts"
DISTANCES = [-3, 3]  # cm
# Three mounts have coincident joint and endpoint indices. Hands extend beyond the wrist.
AXES = {"6360": (3, 6), "7490": (9, 12), "7507": (12, 15), "7449": (18, 20), "7445": (19, 21)}


def shifted(rest, cm):
    positions, orientations, rows = NOMINAL(rest)
    for row in rows:
        sid = row["sensor"]
        joint, endpoint = SIM.SENSORS[sid][1:3]
        start, end = AXES.get(sid, (joint, endpoint))
        direction = rest[end] - rest[start]
        key = (SIM.NAMES[joint], sid)
        positions[key] = positions[key] + (cm / 100.0) * direction / np.linalg.norm(direction)
        for axis, value in zip("xyz", positions[key]):
            row[f"offset_{axis}_m"] = value
    return positions, orientations, rows


def one(row):
    cid = row["clip_id"]
    file = cid + ".npz"
    paths = {cm: DEST / str(cm) / file for cm in DISTANCES}
    if os.environ.get("FRESH") != "1" and all(p.exists() for p in paths.values()):
        return
    with np.load(vimu.CACHE / file) as d:
        clip = {k: d[k] for k in d if k.startswith("mot_") or k in ["video_t", "t"]}
    pre = torch.load(study.BODY / "htd" / cid / "opt_results.pt", map_location="cpu", weights_only=False)
    n = len(clip["mot_times"])
    np.testing.assert_array_equal(pre["frame_indices"], np.arange(n))
    p = pre["smpl_params_global_optimized"]
    clip["mot_translation"] = p["transl"].numpy().reshape(n, 3).astype(float)
    rot = torch.cat([p["global_orient"].reshape(n, 3), p["body_pose"].reshape(n, 63)], 1)
    clip["mot_rotations"] = rot.numpy().reshape(n, 22, 3).astype(float)
    with np.load(Path(row["simulated_imu"]).parent / "kinematics.npz") as d:
        target = d["times"]
    # Share only the motion interpolation across the three runs.
    motion = {k[4:]: v for k, v in clip.items() if k.startswith("mot_")}
    sample = SIM.sample_motion(motion, 1 / np.median(np.diff(target)), 6.0, target)
    with patch.object(SIM, "sample_motion", return_value=sample):
        base = compare.readings(clip, 6.0, target)
        with np.load(study.folder("htdref") / file) as old:
            for k in base:
                np.testing.assert_allclose(base[k], old[k], rtol=0, atol=1e-9)
        for cm, path in paths.items():
            with patch.object(SIM, "placements", partial(shifted, cm=cm)):
                x = compare.readings(clip, 6.0, target)
            for k in ("gyr", "quat"):
                np.testing.assert_array_equal(x[k], base[k])
            assert np.isfinite(x["acc"]).all() and x["acc"].shape == base["acc"].shape
            disp = np.linalg.norm(x["pos"] - base["pos"], axis=-1)
            np.testing.assert_allclose(disp, abs(cm) / 100, rtol=0, atol=2e-6)
            study.write_npz(path, **x)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--workers", type=int, default=10)
    args.add_argument("--pilot", action="store_true")
    opts = args.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    cat = study.cohort()
    if opts.pilot:
        cat = cat.groupby("task").head(1)
    start = time.monotonic()
    with ProcessPoolExecutor(opts.workers) as pool:
        for i, _ in enumerate(pool.map(one, cat.to_dict("records")), 1):
            if i % 50 == 0 or i == len(cat):
                print(
                    f"{i}/{len(cat)} nominal and both shifts verified in {time.monotonic() - start:.1f} s",
                    flush=True,
                )
    assert all((DEST / str(cm) / (cid + ".npz")).is_file() for cid in cat.clip_id for cm in DISTANCES)
