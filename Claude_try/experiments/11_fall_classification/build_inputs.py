"""Experiment 11, step 2. Put a method's signals into copies of the study's exported virtual-IMU files.

Every one of the 1,040 files of the routed export is copied and its Accelerometer and Gyroscope are replaced by the
method's signals (same samples, same sites). Orientation, Angles, time stamps and all metadata stay as exported, as in
step 5 of the frozen recipe. The two inventory tables the fall-classification code checks are rewritten with the new
checksums.

  --set a40_hyb5                 all 40 people from private/pred/a40_hyb5
  --set delivered_hyb5           evaluation people from private/pred/hyb5 (as exported), development people from
                                 private/pred/dev_hyb5

Output: private/fall/<set>/virtual_imu/<subject>/<task>/<condition>/<clip>.h5 and the two tables beside that folder.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import shutil

import h5py
import numpy as np
import pandas as pd

import vimu

SOURCE = Path("/Data/zkavian/reconstruct_sensors_by_camera/outputs/paper_alltracker")
PRED = vimu.PRIVATE / "pred"
OUT = vimu.PRIVATE / "fall"


def folders(name):
    if name.startswith("delivered_"):
        method = name[len("delivered_"):]
        return dict(evaluation=method, development="dev_" + method)
    return dict(evaluation=name, development=name)


def write(job):
    name, row = job
    source = SOURCE / "virtual_imu" / row["subject"] / row["task"] / row["condition"] / (row["clip_id"] + ".h5")
    path = OUT / name / "virtual_imu" / row["subject"] / row["task"] / row["condition"] / source.name
    method = folders(name)[row["cohort"]]
    with np.load(PRED / method / f"{row['clip_id']}.npz") as f:
        acc, gyr = f["acc"].astype(float), f["gyr"].astype(float)
    assert np.isfinite(acc).all() and np.isfinite(gyr).all()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    shutil.copyfile(source, temp)
    with h5py.File(temp, "r+") as h:
        assert h.attrs["clip_id"] == row["clip_id"]
        h.attrs["imu_source"] = str(path)
        h.attrs["reconstruction"] = f"Claude_try {name}"
        for i, site in enumerate(vimu.SITES):
            group = h["Native/Sensors/" + site]
            assert group["Accelerometer"].shape == acc[i].shape, (row["clip_id"], group["Accelerometer"].shape, acc[i].shape)
            group["Accelerometer"][...] = acc[i]
            group["Gyroscope"][...] = gyr[i]
            group.attrs["accelerometer_pathway"] = method
            group.attrs["gyroscope_pathway"] = method
            group.attrs["frame_source"] = "Claude_try: one rotation per site and task into the worn sensors' axes"
    temp.replace(path)
    return row["clip_id"], hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    catalog = pd.read_csv(SOURCE / "virtual_imu_catalog.csv")
    verified = pd.read_csv(SOURCE / "verified_signal_files.csv")
    assert len(catalog) == 1040 and set(catalog.clip_id) == set(verified.clip_id)
    root = OUT / args.set
    if (root / "virtual_imu").exists():
        shutil.rmtree(root / "virtual_imu")
    with ProcessPoolExecutor(args.workers) as pool:
        digests = dict(pool.map(write, [(args.set, r) for r in catalog.to_dict("records")], chunksize=8))
    catalog["virtual_imu"] = [str(root / "virtual_imu" / r.subject / r.task / r.condition / (r.clip_id + ".h5")) for r in catalog.itertuples()]
    verified["sha256"] = verified.clip_id.map(digests)
    catalog.to_csv(root / "virtual_imu_catalog.csv", index=False)
    verified.to_csv(root / "verified_signal_files.csv", index=False)
    print(args.set, "files", len(digests), "people", catalog.subject.nunique(), "from", folders(args.set))


if __name__ == "__main__":
    main()
