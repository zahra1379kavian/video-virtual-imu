"""Extract matched walking intervals once. Only anonymized aggregates leave the private run directory."""

import argparse
import pickle
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from walking import compare_pilot, imu, saved_strides, study

SIDES = ("left", "right")
GRID = list(product((20, 30, 40, 60, 80, 100), (1.5, 2.5, 4.0, 6.0)))
CURRENT = (20, 1.5)
ADJUSTED = (60, 2.5)
DECIMATE = 2


def pairs(phase, side):
    items = [
        (e["event"], e["index"])
        for e in phase["events"]
        if e["side"] == side and e["event"] in ("TC", "IC")
    ]
    if [name for name, _ in items] != ["TC", "IC"] * (len(items) // 2):
        raise ValueError("Expected alternating terminal and initial contacts")
    intervals = np.array([i for _, i in items], dtype=int).reshape(-1, 2)
    if np.any(np.diff(intervals.ravel()) <= 0):
        raise ValueError("Overlapping swings")
    return intervals


def straight(trial, phase, setting):
    gyro, acc = setting
    settings = {"stationary_gyro_deg_s": gyro, "stationary_acc_tolerance": acc}
    strides, _ = imu.foot_strides(trial, phase, settings)
    return {
        side: np.array(
            [
                [s["start_s"], s["end_s"], s["length_m"], s["speed_m_s"]]
                for s in strides
                if s["straight"] and s["side"] == side
            ],
            float,
        ).reshape(-1, 4)
        for side in SIDES
    }


def inputs(trial, side):
    """Same-leg virtual foot and shank pitch rates, norms and accelerations."""
    fs = trial["fs"]
    columns = []
    for sid in (imu.FOOT_SENSORS[side], "7450" if side == "left" else "7464"):
        values = trial["sensors"][sid]["values"]
        g = imu.lowpass(values["Gyroscope"], fs, 10)
        a = imu.lowpass(values["Accelerometer"], fs, 10)
        columns.extend(
            [
                g[:, 1],
                np.linalg.norm(g, axis=1),
                a[:, 0],
                a[:, 2],
                np.linalg.norm(a, axis=1),
            ]
        )
    x = np.column_stack(columns)[::DECIMATE]
    if not np.isfinite(x).all():
        raise ValueError("Missing virtual motion")
    return x.astype(np.float32)


def extract(row):
    worn, _, video = study.unpack(row)
    for key in ("video_t", "t"):
        np.testing.assert_allclose(worn[key], video[key], rtol=0, atol=1e-7)
    time = video["t"]
    if abs(video["fs"] - 128) > 1 or np.max(np.diff(time)) > 1.5 / video["fs"]:
        raise ValueError("Expected continuous 128 Hz signals")
    video["sensors"] = {
        s: v | {"attrs": v["attrs"] | study.m.virtual_mount(s)}
        for s, v in video["sensors"].items()
    }
    actual, base = (compare_pilot.extract(trial) for trial in (worn, video))
    for p in (actual, base):
        if not p["processed"]["task"].all():
            raise ValueError("Unprocessed samples in paired walk")
    true_strides = straight(worn, actual, CURRENT)
    variants = {key: straight(video, base, key) for key in GRID}
    table, _ = study.m.p.read(study.m.OUT / "clips" / (row["clip_id"] + ".pkl"))
    for side in SIDES:
        for method, array in [
            ("worn", true_strides[side]),
            ("routed", variants[CURRENT][side]),
        ]:
            expected = saved_strides(table, method, side)
            got = array[:, 2:].mean(0) if len(array) else np.full(2, np.nan)
            np.testing.assert_allclose(got, expected, rtol=0, atol=1e-8)
    stationary = {}
    for side, sid in imu.FOOT_SENSORS.items():
        target = imu.foot_stationary_mask(worn, sid, imu.SPATIAL_PARAMETERS)
        v = video["sensors"][sid]["values"]
        speed = np.degrees(
            np.linalg.norm(imu.lowpass(v["Gyroscope"], video["fs"], 10), axis=1)
        )
        accel = imu.lowpass(v["Accelerometer"], video["fs"], 20)
        for key in GRID:
            config = imu.SPATIAL_PARAMETERS | {
                "stationary_gyro_deg_s": key[0],
                "stationary_acc_tolerance": key[1],
            }
            mask = np.zeros_like(target)
            for a, b in imu.stationary_runs(speed, accel, time, video["fs"], config):
                mask[a:b] = True
            if key == CURRENT:
                np.testing.assert_array_equal(
                    mask, imu.foot_stationary_mask(video, sid, config)
                )
            stationary[side, key] = (target.sum(), mask.sum(), (mask & target).sum())
    return {
        "person": row["person"],
        "cohort": row["cohort"],
        "clock": row["camera_clock_uncertainty_s"],
        "t": time - time[0],
        "fs": video["fs"],
        "true_strides": true_strides,
        "variants": variants,
        "stationary": stationary,
        "x": {s: inputs(video, s) for s in SIDES},
        "ref": {s: pairs(actual, s) for s in SIDES},
        "current": {s: pairs(base, s) for s in SIDES},
        "ref_lane": actual["lanes"]["task"] == "straight_walking",
        "lane": base["lanes"]["task"] == "straight_walking",
    }


def read(directory):
    return [pickle.loads(p.read_bytes()) for p in sorted(directory.glob("walk*.pkl"))]


def save(job):
    row, path = job
    if not path.is_file():
        clip = extract(row)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(pickle.dumps(clip, protocol=5))
        tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    df = study.catalog().query("task=='walk'").copy()
    df["person"] = df.subject.rank(method="dense").astype(int)
    assert df.groupby("person").cohort.nunique().max() == 1
    jobs = [
        (row, args.directory / f"walk{i:04}.pkl")
        for i, row in enumerate(df.to_dict("records"))
    ]
    print("Walking clips", len(jobs))
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(save, jobs), 1):
            if i % 100 == 0 or i == len(jobs):
                print(f"Verified {i}/{len(jobs)} paired walks", flush=True)


if __name__ == "__main__":
    main()
