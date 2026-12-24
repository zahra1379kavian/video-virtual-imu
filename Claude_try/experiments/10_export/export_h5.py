"""Experiment 10. Write a method's virtual IMUs as HDF5 files in the study's own layout.

Output: private/export/<method>/<subject>/<task>/<condition>/<clip_id>.h5, readable by the project's
`load_trial` / `load_paired_clip` exactly like the study's routed export.

  Accelerometer, Gyroscope   in the worn sensors' frame convention (mount rotation applied), m/s^2 and rad/s
  Orientation, Angles        as in the study's export (the body model's nominal frame), so existing feature code
                             keeps its angle conventions
  attrs R_worn_from_nominal  the mount rotation of that site and task (row vectors: worn = nominal @ R), which turns
                             the orientation into the mounted frame if a consistent set is wanted

Every explore person's file comes from a model that never saw that person (participant-held-out folds); every
confirmation person's file comes from the model trained on the explore and development people. Development people
have no file: they were in every training set.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import vimu

warnings.filterwarnings("ignore")
PRED = vimu.PRIVATE / "pred"
OUT = vimu.PRIVATE / "export"


def write(job):
    method, row = job
    import followup
    import reconstruct_virtual_imus as m

    source = PRED / method / f"{row['clip_id']}.npz"
    if not source.exists():
        return None
    with np.load(source) as f:
        acc, gyr, quat = f["acc"].astype(float), f["gyr"].astype(float), f["quat"].astype(float)
    real, body, _ = followup.unpack(row)
    path = OUT / method / row["subject"] / row["task"] / row["condition"] / f"{row['clip_id']}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.h5")
    with h5py.File(row["simulated_imu"]) as src, h5py.File(temp, "w") as h:
        h.attrs.update(dict(src.attrs))
        h.attrs.update(imu_source=str(path), reconstruction=f"Claude_try {method}: mounted, translated, equalised (see Claude_try/README.md)",
                       source_body=str(row["simulated_imu"]), status="virtual_imu", clip_id=row["clip_id"])
        g = h.create_group("Native")
        ids = np.searchsorted(src["Native/Time"][:], body["time_us"])
        np.testing.assert_array_equal(src["Native/Time"][:][ids], body["time_us"])
        for k in ("Time", "timestamps", "u", "valid"):
            g[k] = src["Native/" + k][:][ids]
        with h5py.File(row["real_aligned_imu"]) as ref:
            samples = np.searchsorted(ref["Native/Time"][:], body["time_us"])
            g["source_sample_index"] = ref["Native/source_sample_index"][:][samples]
        for i, sid in enumerate(vimu.SITES):
            values = body["sensors"][sid]["values"]
            group = g.create_group("Sensors/" + sid)
            group.attrs.update(dict(src["Native/Sensors/" + sid].attrs))
            group.attrs.update(m.virtual_mount(sid))
            nominal = Rotation.from_quat(values["Orientation"][:1, [1, 2, 3, 0]])
            mounted = Rotation.from_quat(quat[i][:1, [1, 2, 3, 0]])
            group.attrs.update(R_worn_from_nominal=(nominal.inv() * mounted).as_matrix()[0], accelerometer_pathway=method, gyroscope_pathway=method)
            group["valid"] = body["sensors"][sid]["valid"]
            for name, data in (("Accelerometer", acc[i]), ("Gyroscope", gyr[i]), ("Orientation", values["Orientation"]), ("Angles", values["Angles"])):
                assert np.isfinite(data).all() and len(data) == len(ids)
                group.create_dataset(name, data=data, compression="lzf")
    temp.replace(path)
    return dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"], condition=row["condition"], samples=len(ids), virtual_imu=str(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="hyb5")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    import followup

    rows = followup.catalog()
    with ProcessPoolExecutor(args.workers) as pool:
        done = [r for r in pool.map(write, [(args.method, r) for r in rows.to_dict("records")], chunksize=4) if r]
    table = pd.DataFrame(done)
    table.to_csv(OUT / args.method / "virtual_imu_catalog.csv", index=False)
    print(args.method, "files", len(table), "people", table.subject.nunique())
    print(table.groupby("task").size().to_string())
