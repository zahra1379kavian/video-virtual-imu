"""Recover additional clocked visits from the recorded camera clips and existing GVHMR motion."""

from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.virtual_imu import VENDOR

from study_paths import PAPER_OUTPUT

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
EXT = HERE.parents[2] / "tracking"
sys.path.insert(0, str(EXT))
from shared.inputs import (
    RUN,
    ROOTS,
    STORAGE,
    FROZEN,
    catalog,
    read_clock,
    pose,
    torso_size,
)
from shared.evaluation import load_paired_clip
from sensor_reconstruction.compare_pilot import load_trial
from sensor_reconstruction import virtual_imu

ARCH = STORAGE / "outputs/main_20261027"
COVER = STORAGE / "outputs/step3_coverage_20261124"
OUT = PAPER_OUTPUT / "recovery"
MODEL = STORAGE / "checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz"
sys.path[:0] = [str(VENDOR / name) for name in ("WIMUSim", "GVHMR")]


def mapping(row, camera):
    if row.camera == camera:
        return 0.0, 0.0
    prefix = f"{row.subject}_{row.task}_{row.condition}_"
    source, a, _ = read_clock(prefix + camera)
    reference, b, _ = read_clock(prefix + row.camera)
    return source - reference, a + b


def extra_walk(inv):
    anchor = inv.query("subject == 'Sub021' and task == 'tug'").iloc[0]
    logs = [
        json.loads(p.read_text())
        for p in Path(anchor.aligned).parents[1].glob("*_MLK_Walk/alignment.json")
    ]
    (trial,) = [r for r in logs if r["imu_end_s"] - r["imu_start_s"] >= 350]
    camera = trial["reference_camera"]
    timing = trial["imu_camera_maps"][camera]
    assert (
        timing["method"] == "shared_source_clock_transfer"
        and timing["coverage"] > 0.99
        and timing["rate"] == 1
    )
    assert all(
        r["imu_camera_maps"][camera]["offset_s"] + r["imu_end_s"]
        < timing["offset_s"] + trial["imu_start_s"]
        for r in logs
        if r["id"] != trial["id"]
    )
    source = Path(trial["imu_source"])
    dest = OUT / "Sub021_walk_reference.h5"
    with h5py.File(source) as h, h5py.File(dest.with_suffix(".tmp"), "w") as w:
        w.attrs.update(dict(h.attrs))
        w.attrs.update(
            subject="Sub021",
            task="walk",
            condition="6min",
            imu_source=str(source),
            alignment_metadata=json.dumps(trial),
        )
        group = w.create_group("Native")
        group["Sensors"] = h5py.ExternalLink(str(source), "/Sensors")
        group["Time"] = h["Time"][:]
        group["u"] = h["t"][:] + trial["cut_elapsed_s"]
        group["timestamps"] = group["u"][:] + timing["offset_s"]
        group["source_sample_index"] = np.arange(len(group["Time"]))
        group["valid"] = (
            h["valid"][:] if "valid" in h else np.ones(len(group["Time"]), bool)
        )
        w.attrs["cut_elapsed_s"] = trial["cut_elapsed_s"]
    dest.with_suffix(".tmp").replace(dest)
    return dict(
        subject="Sub021",
        task="walk",
        condition="6min",
        camera=camera,
        trial=trial["id"],
        aligned=str(dest),
        pose=timing["pose_source"],
        video=timing["provenance"]["video_file"],
        cohort="evaluation",
    )


def candidates(row, existing):
    options = []
    for folder in sorted(ARCH.glob(f"{row.subject}_ch*_{row.task}_*")):
        if (
            not (folder / "clip.json").exists()
            or not (folder / "simulation/motion.npz").is_file()
            and not (folder / "gvhmr/hmr4d_results.pt").is_file()
        ):
            continue
        clip = json.loads((folder / "clip.json").read_text())
        if clip["condition"] != row.condition or folder.name in existing:
            continue
        off, bound = mapping(row, clip["camera"])
        if np.isfinite(off):
            options.append((folder, clip["camera"], off, bound, False))
    selection = COVER / f"{row.subject}_{row.task}_selection.json"
    if row.task in ("walk", "tug", "sit_to_stand") and selection.exists():
        for c in json.loads(selection.read_text()):
            file = (
                COVER
                / "motions"
                / f"{row.subject}_{row.task}_{c['camera']}_{c['start']:.3f}.npz"
            )
            if file.is_file() and (row.subject, row.task, c["camera"]) not in {
                ("Sub006", "sit_to_stand", "ch2"),
                ("Sub006", "tug", "ch2"),
            }:
                options.append((file, c["camera"], 0.0, c["uncertainty"], True))
    return options


def views(row, rec):
    result = []
    for cam in ("ch1", "ch2", "ch3", "ch4", "ch5"):
        off, bound = mapping(row, cam)
        source = Path(row.video).parents[1] / cam / Path(row.video).name
        p = (
            Path(row.pose).parents[2]
            / cam
            / Path(row.pose).parent.name
            / "pose_clean.h5"
        )
        if not np.isfinite(off) or not p.is_file() or not source.is_file():
            continue
        t, xy = pose(p)
        a, b = rec["paired_start_s"] - off, rec["paired_end_s"] - off
        xy = xy[(t >= a) & (t <= b)]
        spans = torso_size(xy)
        if not len(spans) or np.isfinite(spans).mean() < 0.12:
            continue
        result.append(
            rec
            | dict(
                scope=row.cohort,
                view_id=rec["clip_id"] + "__" + cam,
                camera=cam,
                frozen_clip=rec["clip"],
                pose=str(p),
                source_video=str(source),
                camera_start_s=a,
                camera_end_s=b,
                camera_offset_s=off,
                clock_uncertainty_s=bound,
                height_px=np.nanmedian(spans) / 0.30,
                status="ready",
            )
        )
    return result


def recover(long_chair=False):
    folder_out = OUT / "long_chair" if long_chair else OUT
    folder_out.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    cats = catalog()
    original = set(cats.clip_id)
    inv = pd.read_csv(ROOTS["evaluation"] / "task_inventory.csv").assign(
        cohort="evaluation"
    )
    if long_chair:
        cats = pd.concat([cats, pd.read_csv(OUT / "catalog.csv")], ignore_index=True)
        inv = inv[inv.task == "sit_to_stand"]
    else:
        inv = pd.concat([inv, pd.DataFrame([extra_walk(inv)])], ignore_index=True)
    scales = pd.read_csv(
        ROOTS["evaluation"] / "body_scale_by_participant.csv"
    ).set_index("subject")
    clips, cameras = [], []
    for row in inv.itertuples():
        selected = cats[
            (cats.subject == row.subject)
            & (cats.task == row.task)
            & (cats.condition == row.condition)
        ]
        options = candidates(row, original)
        if long_chair:
            options = []
            for path in sorted(
                (COVER / "motions").glob(row.subject + "_sit_to_stand_*.npz")
            ):
                cam = path.stem.split("_")[4]
                if row.subject == "Sub006" and cam == "ch2":
                    continue
                off, bound = mapping(row, cam)
                if np.isfinite(off):
                    with np.load(path) as f:
                        seen = (
                            f["observed"]
                            if "observed" in f
                            else np.ones(len(f["times"]), bool)
                        )
                        if (
                            np.convolve(~seen, np.ones(11), mode="valid").max(initial=0)
                            >= 11
                        ):
                            continue
                        options.append(
                            (float(np.ptp(f["times"])), path, cam, 0.0, bound, True)
                        )
            options = [v[1:] for v in sorted(options, reverse=True)]
        if not options:
            continue
        real = load_trial(row.aligned)
        occupied = (
            []
            if long_chair
            else list(zip(selected.paired_start_s, selected.paired_end_s))
        )
        mesh = scales.canonical_mesh_height_median_m.get(row.subject, np.nan)
        height = scales.recorded_height_m.get(row.subject, np.nan)
        if not np.isfinite(height):
            info = json.loads(
                (Path(row.video).parents[1] / "subject_info.json").read_text()
            )
            height = float(info["height_cm"]) / 100
        for source, cam, off, bound, extra in options:
            p = source if extra else source / "simulation/motion.npz"
            if p.exists():
                with np.load(p) as f:
                    motion = dict(f)
            else:
                motion = virtual_imu.load_gvhmr(
                    source / "gvhmr/hmr4d_results.pt", source / "timing.npz", MODEL
                )
            motion["times"] = motion["times"] + off
            if not np.isfinite(mesh):
                with np.load(MODEL) as m:
                    mesh = np.ptp(
                        m["v_template"][:, 1]
                        + m["shapedirs"][:, 1, :10] @ motion["betas"]
                    )
            t = real["video_t"]
            keep = (
                real["valid"] & (t >= motion["times"][0]) & (t <= motion["times"][-1])
            )
            for a, b in occupied:
                keep &= (t < a - 0.25) | (t > b + 0.25)
            indices = np.flatnonzero(keep)
            dt = np.median(np.diff(t))
            gap = (
                (np.diff(indices) != 1)
                | (np.abs(np.diff(t[indices]) - dt) > 1e-7)
                | (np.abs(np.diff(real["time_us"][indices]) * 1e-6 - dt) > 0.5 * dt)
            )
            if long_chair and occupied:
                break
            for k, idx in enumerate(np.split(indices, np.flatnonzero(gap) + 1)):
                if len(idx) * dt < 3.1:
                    continue
                if long_chair:
                    a, b = t[idx[0]] + 0.25, t[idx[-1]] - 0.25
                    if (
                        selected.empty
                        or a > selected.paired_start_s.min() + 0.15
                        or b < selected.paired_end_s.max() - 0.15
                    ):
                        continue
                    if (
                        b - a
                        < (selected.paired_end_s.max() - selected.paired_start_s.min())
                        + 0.5
                    ):
                        continue
                prefix = "long_chair_" if long_chair else "recover_"
                name = prefix + source.stem + f"_{k}"
                folder = folder_out / "clips" / name
                sim = folder / "simulation"
                sim.mkdir(parents=True, exist_ok=True)
                path = sim / "simulated_imu.h5"
                if not path.exists():
                    times, sensors, _, joints = virtual_imu.simulate(
                        motion, 1 / dt, 6, t[idx]
                    )
                    np.savez_compressed(
                        sim / "kinematics.npz",
                        times=times,
                        joints=joints,
                        **{s + "_position": v["position"] for s, v in sensors.items()},
                    )
                    temp = path.with_suffix(".tmp.h5")
                    temp.unlink(missing_ok=True)
                    virtual_imu.export_hdf5(
                        temp,
                        times,
                        sensors,
                        row.aligned,
                        dict(
                            motion=str(source), offset_s=off, clock_uncertainty_s=bound
                        ),
                    )
                    with h5py.File(temp, "r+") as h:
                        np.testing.assert_array_equal(
                            h["Native/Time"][:], real["time_us"][idx]
                        )
                        h.attrs["imu_source"] = str(path)
                        h["Native/source_sample_index"][:] = real["source_index"][idx]
                    temp.replace(path)
                with h5py.File(path) as h:
                    np.testing.assert_array_equal(
                        h["Native/Time"][:], real["time_us"][idx]
                    )
                    valid = h["Native/valid"][:]
                    assert set(h["Native/Sensors"]) == set(virtual_imu.SENSORS)
                    a, b = h["Native/timestamps"][:][valid][[0, -1]]
                occupied.append((a, b))
                rec = dict(
                    subject=row.subject,
                    task=row.task,
                    condition=row.condition,
                    cohort=row.cohort,
                    clip_id=name,
                    clip=str(folder),
                    simulated_imu=str(path),
                    real_aligned_imu=row.aligned,
                    camera=cam,
                    reference_camera=row.camera,
                    paired_start_s=a,
                    paired_end_s=b,
                    height_m=height,
                    mesh_height_m=mesh,
                    motion_source=str(source),
                    camera_clock_uncertainty_s=bound,
                )
                if long_chair:
                    rec["supersedes"] = "|".join(selected.clip_id)
                clips.append(rec)
                cameras.extend(views(row, rec))
                print(name, flush=True)
    assert len({r["clip_id"] for r in clips}) == len(clips)
    pd.DataFrame(clips).to_csv(folder_out / "catalog.csv", index=False)
    pd.DataFrame(cameras).to_csv(folder_out / "manifest.csv", index=False)


def background(folder_out):
    from shared.tracking import track

    (folder_out / "tracks").mkdir(exist_ok=True)
    rows = pd.read_csv(folder_out / "manifest.csv").to_dict("records")
    with ThreadPoolExecutor(6) as pool:
        result = list(
            pool.map(track, [(SimpleNamespace(**r), folder_out) for r in rows])
        )
    statuses = dict(result)
    frame = pd.DataFrame(rows)
    frame["background_status"] = frame.view_id.map(statuses)
    frame.loc[~frame.background_status.isin(["cached", "tracked"]), "status"] = (
        "unusable_background"
    )
    frame.to_csv(folder_out / "manifest.csv", index=False)
    print(frame.background_status.value_counts(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", nargs="?", choices=("all", "long_chair", "background"), default="all"
    )
    parser.add_argument(
        "--long-chair",
        action="store_true",
        help="Apply the command to the longer chair-rise windows.",
    )
    args = parser.parse_args()
    long_chair = args.mode == "long_chair" or args.long_chair
    if args.mode != "background":
        recover(long_chair)
    background(OUT / "long_chair" if long_chair else OUT)
