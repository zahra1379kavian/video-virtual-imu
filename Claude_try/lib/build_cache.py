"""Export every paired clip to one compact local file, so experiments do not re-read the study store.

For each clip in the study catalogue (development and evaluation people) this writes
private/cache/<clip_id>.npz with, on the worn sensor's own 128 Hz samples:

  real_*   worn accelerometer, gyroscope and vendor orientation (15 sites)
  body_*   GVHMR + WIMUSim (method 1 of the report), plus sensor positions and the 22 joints
  rout_*   the study's routed export (the report's final signal)
  mot_*    the raw 30 frame/s GVHMR motion (translation, 22 local rotations, rest skeleton)

Nothing here is fitted. The original pipeline's files are only read.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

SITES = ["6360", "7490", "7507", "6306", "6307", "7450", "7464", "7469", "7452",
         "7457", "7461", "7468", "7467", "7449", "7445"]
NAMES = ["lumbar", "sternum", "forehead", "thigh_L", "thigh_R", "shank_L", "shank_R",
         "foot_L", "foot_R", "upperarm_L", "upperarm_R", "wrist_L", "wrist_R",
         "hand_L", "hand_R"]
PRIVATE = Path(os.environ["CLAUDE_TRY_PRIVATE"])
CACHE = PRIVATE / "cache"


def stack(trial, key, width):
    out = np.full((len(SITES), len(trial["t"]), width), np.nan, np.float32)
    for i, sid in enumerate(SITES):
        if sid in trial["sensors"] and key in trial["sensors"][sid]["values"]:
            out[i] = trial["sensors"][sid]["values"][key]
    return out


def valid(trial):
    out = np.zeros((len(SITES), len(trial["t"])), bool)
    for i, sid in enumerate(SITES):
        if sid in trial["sensors"]:
            out[i] = trial["sensors"][sid]["valid"] & trial["valid"]
    return out


def export(row):
    import followup

    target = CACHE / (row["clip_id"] + ".npz")
    if target.exists():
        return row["clip_id"], "cached"
    try:
        real, body, routed = followup.unpack(row)
    except Exception as error:  # a missing recording is reported, never replaced
        return row["clip_id"], f"failed: {type(error).__name__}: {error}"
    data = dict(t=real["t"], video_t=real["video_t"], fs=float(real["fs"]))
    for name, trial in (("real", real), ("body", body), ("rout", routed)):
        data[name + "_acc"] = stack(trial, "Accelerometer", 3)
        data[name + "_gyr"] = stack(trial, "Gyroscope", 3)
        data[name + "_quat"] = stack(trial, "Orientation", 4)
        data[name + "_valid"] = valid(trial)
    # Sensor positions and joints of the body simulation, cut to the paired samples.
    with np.load(Path(row["simulated_imu"]).parent / "kinematics.npz") as kin:
        first = int(np.searchsorted(kin["times"], real["video_t"][0] - 1e-6))
        sl = slice(first, first + len(real["t"]))
        if sl.stop <= len(kin["times"]) and np.allclose(kin["times"][sl], real["video_t"], atol=2e-4):
            data["body_pos"] = np.stack([kin[s + "_position"][sl] for s in SITES]).astype(np.float32)
            data["body_joints"] = kin["joints"][sl].astype(np.float32)
    source = row.get("motion_source")
    motion = Path(source) if isinstance(source, str) else Path(row["simulated_imu"]).parent / "motion.npz"
    if motion.is_dir():  # recovered clips point at the folder of the earlier run
        motion = motion / "simulation/motion.npz"
    if motion.is_file():
        with np.load(motion, allow_pickle=True) as m:
            for key in ("times", "translation", "rotations", "rest", "parents", "betas"):
                data["mot_" + key] = m[key]
    np.savez_compressed(target.with_suffix(".tmp.npz"), **data)
    target.with_suffix(".tmp.npz").replace(target)
    return row["clip_id"], "written"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    import followup

    CACHE.mkdir(parents=True, exist_ok=True)
    rows = followup.catalog()
    rows["kind"] = rows.clip_id.str.extract(r"^(bout_extended|bout|long_chair|recover)")[0].fillna("orig")
    keep = ["clip_id", "subject", "task", "condition", "cohort", "kind", "camera", "reference_camera",
            "paired_start_s", "paired_end_s", "height_m", "mesh_height_m", "camera_clock_uncertainty_s",
            "clip", "simulated_imu", "real_aligned_imu", "virtual_imu", "motion_source"]
    rows[keep].to_csv(PRIVATE / "catalog.csv", index=False)
    jobs = rows.head(args.limit).to_dict("records") if args.limit else rows.to_dict("records")
    with ProcessPoolExecutor(args.workers) as pool:
        status = list(pool.map(export, jobs, chunksize=4))
    table = pd.DataFrame(status, columns=["clip_id", "status"])
    table.to_csv(PRIVATE / "cache_status.csv", index=False)
    print(table.status.str.split(":").str[0].value_counts().to_string())
    print(table[table.status.str.startswith("failed")].to_string())


if __name__ == "__main__":
    main()
