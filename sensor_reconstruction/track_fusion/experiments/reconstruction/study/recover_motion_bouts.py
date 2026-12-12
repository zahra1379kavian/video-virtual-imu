"""Reconstruct the additional visible walking and TUG bouts on the recorded time base."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import recover_recordings as r

ROOT = r.OUT / "bouts"
sys.path.insert(
    0, str(r.EXT.parent / "validation/landmark_tracking/coverage_checks/clip_recovery")
)
from inputs import tracks, ranges
from shared.tracking import track as background_track


def scan(row):
    spans = []
    for cam in ("ch1", "ch2", "ch3", "ch4", "ch5"):
        if (
            row.subject == "Sub006"
            and row.task in ("sit_to_stand", "tug")
            and cam == "ch2"
        ):
            continue
        off, bound = r.mapping(row, cam)
        p = (
            Path(row.pose).parents[2]
            / cam
            / Path(row.pose).parent.name
            / "pose_clean.h5"
        )
        if not p.exists() or not np.isfinite(off):
            continue
        t, xy, ids, good = tracks(p)
        fin = np.isfinite(xy).all(2)
        good &= (
            (fin[:, [5, 6, 11, 12]].sum(1) >= 3)
            & (fin[:, 13:17].sum(1) >= 2)
            & (fin[:, :17].sum(1) >= 9)
        )
        good &= (t + off >= row.video_start_s) & (t + off <= row.video_end_s)
        if row.task == "walk":
            good &= fin[:, 17:20].any(1) & fin[:, 20:23].any(1)
        for group in ranges(t, good, ids):
            a, b = t[group[[0, -1]]]
            if b - a < 3.1:
                continue
            if row.task == "walk":
                hip = np.nanmean(xy[group, 11:13], axis=1)
                extent = np.linalg.norm(
                    np.nanpercentile(hip, 90, axis=0)
                    - np.nanpercentile(hip, 10, axis=0)
                )
                if extent < 1.3 * np.nanmedian(r.torso_size(xy[group])):
                    continue
            spans.append(
                dict(
                    subject=row.subject,
                    task=row.task,
                    condition=row.condition,
                    camera=cam,
                    offset=off,
                    start_ref=a + off,
                    end_ref=b + off,
                    track=int(ids[group[0]]),
                    pose=str(p),
                    video=str(Path(row.video).parents[1] / cam / Path(row.video).name),
                    uncertainty=bound,
                    aligned=row.aligned,
                    reference_camera=row.camera,
                )
            )
    return spans


def choose():
    ROOT.mkdir(parents=True, exist_ok=True)
    inv = pd.read_csv(r.ROOTS["evaluation"] / "task_inventory.csv")
    extra = r.extra_walk(inv)
    t = r.load_trial(extra["aligned"])["video_t"]
    inv = pd.concat(
        [inv, pd.DataFrame([extra | dict(video_start_s=t[0], video_end_s=t[-1])])],
        ignore_index=True,
    )
    base = pd.concat(
        [r.catalog(), pd.read_csv(r.OUT / "catalog.csv")], ignore_index=True
    )
    with ThreadPoolExecutor(8) as pool:
        vv = pd.DataFrame(
            [
                v
                for batch in pool.map(
                    scan, inv[inv.task.isin(["walk", "tug"])].itertuples()
                )
                for v in batch
            ]
        )
    vv.to_csv(ROOT / "visible.csv", index=False)
    selected = []
    for (subject, task), g in vv.groupby(["subject", "task"]):
        old = base[(base.subject == subject) & (base.task == task)]
        occupied = list(zip(old.paired_start_s, old.paired_end_s))
        minimum = 4.0 if task == "walk" else 3.1
        spans = g.to_dict("records")
        while spans:
            options = []
            for v in spans:
                pieces = [(v["start_ref"], v["end_ref"])]
                for a, b in occupied:
                    pieces = [
                        (lo, hi)
                        for x, y in pieces
                        for lo, hi in ((x, min(y, a)), (max(x, b), y))
                        if hi - lo >= minimum
                    ]
                for a, b in pieces:
                    if b - a >= minimum:
                        options.append((b - a, -v["uncertainty"], v["camera"], a, b, v))
            if not options:
                break
            _, _, _, a, b, v = max(options, key=lambda k: k[:5])
            name = f"{subject}_{task}_{v['camera']}_{a:.3f}_{b:.3f}"
            selected.append(
                v
                | dict(
                    clip_id="bout_" + name,
                    start=a - v["offset"],
                    end=b - v["offset"],
                    start_ref=a,
                    end_ref=b,
                    cohort="evaluation",
                )
            )
            occupied.append((a, b))
    df = pd.DataFrame(selected).sort_values(["subject", "task", "start_ref"])
    assert df.clip_id.is_unique
    df.to_csv(ROOT / "selection.csv", index=False)
    print(
        df.groupby("task").agg(
            clips=("clip_id", "size"), people=("subject", "nunique")
        ),
        flush=True,
    )


def simulate(row, motion, real):
    idx = np.flatnonzero(
        real["valid"]
        & (real["video_t"] >= motion["times"][0])
        & (real["video_t"] <= motion["times"][-1])
    )
    dt = np.median(np.diff(real["video_t"]))
    gap = (
        (np.diff(idx) != 1)
        | (np.abs(np.diff(real["video_t"][idx]) - dt) > 1.0e-7)
        | (np.abs(np.diff(real["time_us"][idx]) * 1.0e-6 - dt) > 0.5 * dt)
    )
    segments = [v for v in np.split(idx, np.flatnonzero(gap) + 1) if len(v) * dt >= 3.0]
    rows, views = [], []
    template = SimpleNamespace(**(row | dict(camera=row["reference_camera"])))
    for k, ii in enumerate(segments):
        site = ROOT / "clips" / (row["clip_id"] + f"_{k}")
        sim = site / "simulation"
        sim.mkdir(parents=True, exist_ok=True)
        dest = sim / "simulated_imu.h5"
        times, sensors, _, joints = r.virtual_imu.simulate(
            motion, 1 / dt, 6, real["video_t"][ii]
        )
        np.savez_compressed(
            sim / "kinematics.npz",
            times=times,
            joints=joints,
            **{s + "_position": v["position"] for s, v in sensors.items()},
        )
        temp = dest.with_suffix(".tmp.h5")
        temp.unlink(missing_ok=True)
        r.virtual_imu.export_hdf5(
            temp,
            times,
            sensors,
            row["aligned"],
            dict(
                motion=str(ROOT / "motions" / (row["clip_id"] + ".npz")),
                offset_s=row["offset"],
                clock_uncertainty_s=row["uncertainty"],
            ),
        )
        with h5py.File(temp, "r+") as h:
            np.testing.assert_array_equal(h["Native/Time"][:], real["time_us"][ii])
            h.attrs["imu_source"] = str(dest)
            h["Native/source_sample_index"][:] = real["source_index"][ii]
            a, b = times[h["Native/valid"][:]][[0, -1]]
        temp.replace(dest)
        rec = {
            k: row[k]
            for k in (
                "subject",
                "cohort",
                "task",
                "condition",
                "camera",
                "reference_camera",
                "height_m",
                "mesh_height_m",
            )
        }
        rec.update(
            clip_id=site.name,
            clip=str(site),
            simulated_imu=str(dest),
            real_aligned_imu=row["aligned"],
            camera_clock_uncertainty_s=row["uncertainty"],
            paired_start_s=a,
            paired_end_s=b,
            motion_source=str(ROOT / "motions" / (row["clip_id"] + ".npz")),
        )
        rows.append(rec)
        views.extend(r.views(template, rec))
    return rows, views


def build(worker, workers, selection="selection.csv", reverse=False):
    import torch
    import recover_motion as motion_model
    from fcntl import flock, LOCK_EX, LOCK_NB

    torch.set_num_threads(1)
    motion_model.cv2.setNumThreads(1)
    motion_model.tracks = lru_cache(3)(tracks)
    os.chdir(r.FROZEN / "reconstruct_sensors_by_camera/vendor/GVHMR")
    motion_model.register_store_gvhmr()
    with motion_model.hydra.initialize_config_module(
        version_base="1.3", config_module="hmr4d.configs"
    ):
        cfg = motion_model.hydra.compose(
            config_name="demo", overrides=["static_cam=True", "video_name=paper_bouts"]
        )
    model = motion_model.hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    model.eval().cuda()
    appearance = motion_model.Extractor(tqdm_leave=False)
    body = motion_model.SmplxLite(model_path=r.MODEL)
    for d in ("motions", "receipts", "tracks"):
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(ROOT / selection)
    heights = (
        pd.concat([r.catalog(), pd.read_csv(r.OUT / "catalog.csv")])
        .groupby("subject")[["height_m", "mesh_height_m"]]
        .first()
    )
    table = table.join(heights, on="subject")
    with torch.inference_mode():
        assigned = table.iloc[worker::workers]
        for row in (assigned.iloc[::-1] if reverse else assigned).to_dict("records"):
            target = ROOT / "motions" / (row["clip_id"] + ".npz")
            if target.exists():
                continue
            with target.with_suffix(".lock").open("a") as lock:
                try:
                    flock(lock, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    continue
                if target.exists():
                    continue
                values = motion_model.predict(row, appearance, model, body)
                temp = target.with_suffix(".tmp.npz")
                np.savez_compressed(temp, **values)
                temp.replace(target)
                print(row["clip_id"], flush=True)


real_trial = lru_cache(2)(r.load_trial)


def prepare_one(row):
    from shared import tracking

    if not hasattr(r.pose, "cache_info"):
        r.pose = lru_cache(6)(r.pose)
        tracking.pose = r.pose
    dest = ROOT / "receipts" / (row["clip_id"] + ".json")
    if dest.exists():
        return
    with np.load(ROOT / "motions" / (row["clip_id"] + ".npz")) as f:
        values = dict(f)
    rr, vv = simulate(row, values, real_trial(row["aligned"]))
    for v in vv:
        _, state = background_track((SimpleNamespace(**v), ROOT))
        v["background_status"] = state
        if state not in ("cached", "tracked"):
            v["status"] = state
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(clips=rr, views=vv)) + "\n")
    temp.replace(dest)


def prepare(workers, selection="selection.csv"):
    table = pd.read_csv(ROOT / selection)
    heights = (
        pd.concat([r.catalog(), pd.read_csv(r.OUT / "catalog.csv")])
        .groupby("subject")[["height_m", "mesh_height_m"]]
        .first()
    )
    rows = table.join(heights, on="subject").set_index("clip_id", drop=False)
    with ProcessPoolExecutor(workers) as pool:
        while True:
            complete = {p.stem for p in (ROOT / "receipts").glob("*.json")}
            remaining = set(rows.index) - complete
            if not remaining:
                return
            ready = sorted(
                remaining.intersection(p.stem for p in (ROOT / "motions").glob("*.npz"))
            )
            if ready:
                list(pool.map(prepare_one, rows.loc[ready].to_dict("records")))
                print(len(rows) - len(remaining) + len(ready), len(rows), flush=True)
            else:
                time.sleep(5)


def manifest():
    from run_study_pipeline import save_manifest

    selection = pd.read_csv(ROOT / "selection.csv").clip_id.tolist()
    extended = pd.read_csv(ROOT / "extended.csv")
    names = selection + extended.clip_id.tolist()
    receipts = {
        name: json.loads((ROOT / "receipts" / (name + ".json")).read_text())
        for name in names
    }
    save_manifest(receipts, selection, extended, ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["choose", "build", "prepare", "manifest"])
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--selection", default="selection.csv")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.step == "choose":
        choose()
    elif args.step == "build":
        build(args.worker, args.workers, args.selection, args.reverse)
    elif args.step == "prepare":
        prepare(args.workers, args.selection)
    else:
        manifest()
