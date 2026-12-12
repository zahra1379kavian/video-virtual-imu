#!/usr/bin/env python3
"""Validate available RTMW-133 clips and save subject coverage/review reports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import matplotlib
import numpy as np
from PIL import Image, ImageDraw
from pose_outputs import OUTPUT_FILES

matplotlib.use("Agg")
import matplotlib.pyplot as plt


TASKS = ["360_turn", "sit_to_stand", "sway_close", "sway_open", "tug", "walking"]
GROUPS = ["body", "feet", "face", "left_hand", "right_hand", "hips_knees_ankles"]


def completed_clips(root):
    clips = []
    for folder in sorted(root.glob("ch*/*")):
        if folder.name not in TASKS or (folder / ".pose_publish.json").exists():
            continue
        if not all((folder / name).is_file() for name in OUTPUT_FILES):
            continue
        metadata = json.loads((folder / "metadata.json").read_text())
        if metadata["models"]["pose"].get("landmarks") == 133:
            clips.append(folder)
    return sorted(clips, key=lambda folder: (int(folder.parent.name[2:]), TASKS.index(folder.name)))


def validate_clip(folder, source=None):
    qc = json.loads((folder / "qc.json").read_text())
    with h5py.File(folder / "pose_raw.h5") as raw, h5py.File(folder / "pose_clean.h5") as clean:
        timestamps = raw["timestamps"][:]
        ids = raw["track_id"][:]
        xy = raw["keypoints/raw_xy"][:]
        usable = raw["flags/usable"][:]
        censored = raw["flags/edge_censored"][:]
        interpolated = clean["flags/interpolated"][:]
        present = np.isfinite(raw["bbox"][:]).all(axis=1)
        assert xy.shape == (len(timestamps), 133, 2), folder
        digest = hashlib.sha256(timestamps.tobytes()).hexdigest()
        if source is not None and source.resolve() != folder.resolve():
            with h5py.File(source / "pose_raw.h5") as old:
                assert np.array_equal(timestamps, old["timestamps"][:]), folder
            reference = "original pose timestamps"
        elif qc.get("source_timestamps_sha256"):
            assert digest == qc["source_timestamps_sha256"], folder
            reference = "source decode timestamps SHA-256"
        else:
            from run_pose_pipeline import decoded_frames
            metadata = json.loads((folder / "metadata.json").read_text())
            original = np.asarray([timestamp for _, timestamp, _ in decoded_frames(Path(metadata["source_video"]))])
            assert np.array_equal(timestamps, original), folder
            reference = "source video presentation timestamps"
        assert np.isfinite(timestamps).all() and np.all(np.diff(timestamps) > 0), folder
        assert np.array_equal(timestamps, clean["timestamps"][:]), folder
        assert np.array_equal(ids, clean["track_id"][:]), folder
        assert np.array_equal(np.isfinite(xy).all(axis=2), np.repeat(present[:, None], 133, axis=1)), folder
        assert not np.any(usable & censored), folder
        assert not np.any(interpolated & censored), folder
        assert np.array_equal(np.isfinite(clean["keypoints/clean_xy"][:]).all(axis=2), usable | interpolated), folder
        dt = np.mean(np.diff(timestamps))
        for joint in range(133):
            edges = np.diff(np.r_[False, interpolated[:, joint], False].astype(int))
            for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                assert start > 0 and end < len(timestamps), folder
                assert timestamps[end] - timestamps[start - 1] - dt <= .12 + 1e-6, folder
                assert ids[start - 1] >= 0 and ids[start - 1] == ids[end], folder
                assert np.all((ids[start:end] < 0) | (ids[start:end] == ids[end])), folder
        cap = cv2.VideoCapture(str(folder / "overlay.mp4"))
        overlay_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert overlay_frames == len(timestamps), folder
        return dict(frames=len(timestamps), raw_pose_frames=int(present.sum()), interpolated_points=int(interpolated.sum()), timestamps_match_source=True,
                    timestamp_reference=reference, source_timestamps_sha256=digest, overlay_frames=overlay_frames)


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coverage_plot(rows, output):
    tasks = [task for task in TASKS if any(row["task"] == task for row in rows)]
    fig, axes = plt.subplots(len(tasks), 3, figsize=(13, 3.2 * len(tasks)), constrained_layout=True, squeeze=False)
    for row_index, task in enumerate(tasks):
        subset = [row for row in rows if row["task"] == task]
        channels = [row["channel"] for row in subset]
        x = np.arange(len(channels))
        axes[row_index, 0].bar(x - .18, [100 * row["old_missing_fraction"] if row["old_missing_fraction"] is not None and row["old_selection_identity_valid"] is not False else np.nan for row in subset], .36, label="Previous (invalid identities excluded)")
        axes[row_index, 0].bar(x + .18, [100 * row["missing_fraction"] for row in subset], .36, label="Revised")
        axes[row_index, 0].set_title(f"{task}: missing participant box")
        axes[row_index, 0].legend()
        for column, group, title in [(1, "hips_knees_ankles", "all 6 hip/knee/ankle points"), (2, "feet", "all 6 foot points")]:
            axes[row_index, column].bar(x, [100 * row[f"{group}_all_usable_frame_fraction"] for row in subset], color="#1e8d79")
            axes[row_index, column].set_title(f"{task}: {title}")
        for axis in axes[row_index]:
            axis.set_xticks(x, channels)
            axis.set_ylim(0, 105)
            axis.set_ylabel("% of all decoded frames")
            axis.grid(axis="y", alpha=.2)
    fig.suptitle(f"{output.parent.parent.name}: reviewed participant tracks and RTMW-133\nJoint usability is a heuristic; coverage does not establish accuracy.")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def review_sheets(root, tasks=TASKS):
    clips = completed_clips(root)
    for task in tasks:
        folders = [folder for folder in clips if folder.name == task]
        if not folders:
            continue
        canvas = Image.new("RGB", (3 * 640, len(folders) * 395), "white")
        draw = ImageDraw.Draw(canvas)
        for channel_index, folder in enumerate(folders):
            with h5py.File(folder / "pose_raw.h5") as handle:
                ids = handle["track_id"][:]
                timestamps = handle["timestamps"][:]
            candidates = np.flatnonzero(ids >= 0)
            if not len(candidates):
                draw.text((10, channel_index * 395 + 10), f"{folder.parent.name} {task}: no participant pose", fill="black")
                continue
            frames = [int(candidates[round(fraction * (len(candidates) - 1))]) for fraction in [.15, .5, .85]]
            cap = cv2.VideoCapture(str(folder / "overlay.mp4"))
            for column, frame in enumerate(frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = cap.read()
                if not ok:
                    raise RuntimeError(f"Could not read {folder}, overlay frame {frame}")
                thumbnail = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).resize((640, 362))
                x, y = column * 640, channel_index * 395
                canvas.paste(thumbnail, (x, y + 30))
                draw.text((x + 8, y + 8), f"{folder.parent.name} {task}, frame {frame}, {timestamps[frame]:.2f}s, ID {ids[frame]}", fill="black")
            cap.release()
        canvas.save(root / f"review_{task}.jpg", quality=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Subject's video_pose directory")
    args = parser.parse_args()
    rows, camera_rows, validation = [], [], {}
    clips = completed_clips(args.root)
    if not clips:
        raise SystemExit(f"No completed RTMW-133 clips in {args.root}")
    for folder in clips:
        channel, task = folder.parent.name, folder.name
        qc = json.loads((folder / "qc.json").read_text())
        metadata = json.loads((folder / "metadata.json").read_text())
        source = Path(qc["source_pose_directory"]) if qc.get("source_pose_directory") else None
        validation[f"{channel}/{task}"] = validate_clip(folder, source)
        row = dict(channel=channel, task=task, frames=qc["frames"], old_missing_fraction=qc.get("previous_participant_track_missing_fraction"),
                   old_selection_identity_valid=qc.get("previous_selection_identity_valid"), old_selection_description=qc.get("previous_selection_description", "unknown"),
                   missing_fraction=qc["participant_track_missing_fraction"], pose_missing_despite_box_frames=qc["pose_missing_despite_box_frames"],
                   interpolated_joint_fraction=qc["interpolated_joint_fraction"], review_status=qc["review_status"], model=metadata["models"]["pose"]["name"])
        for group in GROUPS:
            values = qc["joint_groups"][group]
            row[f"{group}_usable_joint_fraction"] = values["usable_joint_fraction"]
            row[f"{group}_all_usable_frame_fraction"] = values["all_joints_usable_frame_fraction"]
            row[f"{group}_usable_joint_fraction_given_box"] = values["usable_joint_fraction_given_box"]
            row[f"{group}_edge_censored_joint_fraction"] = values["edge_censored_joint_fraction"]
            camera_rows.append(dict(task=task, group=group, channel=channel, candidate_rank=0, **values,
                                    meaning="coverage ranking only; identity, occlusion, geometry and accuracy require review"))
        rows.append(row)
    for task in TASKS:
        for group in GROUPS:
            candidates = [row for row in camera_rows if row["task"] == task and row["group"] == group]
            candidates.sort(key=lambda row: (row["all_joints_usable_frame_fraction"], row["usable_joint_fraction"]), reverse=True)
            for rank, row in enumerate(candidates, 1):
                row["candidate_rank"] = rank
    camera_rows.sort(key=lambda row: (TASKS.index(row["task"]), GROUPS.index(row["group"]), row["candidate_rank"]))
    write_csv(args.root / "summary.csv", rows)
    write_csv(args.root / "camera_quality.csv", camera_rows)
    with h5py.File(clips[0] / "pose_raw.h5") as handle:
        names = json.loads(handle["keypoints/raw_confidence"].attrs["keypoint_names"])
    groups = json.loads((clips[0] / "metadata.json").read_text())["quality"]["joint_groups"]
    landmarks = [dict(index=index, name=name, group=next(group for group in GROUPS[:-1] if index in groups[group]),
                      hips_knees_ankles=index in groups["hips_knees_ankles"]) for index, name in enumerate(names)]
    write_csv(args.root / "landmarks.csv", landmarks)
    total = dict(clips=len(rows), frames=sum(row["frames"] for row in rows), validation_passed=True, clips_checked=validation,
                 limits="Structural checks and representative images do not establish anatomical accuracy or clinical validity.")
    (args.root / "validation.json").write_text(json.dumps(total, indent=2) + "\n")
    coverage_plot(rows, args.root / "coverage_comparison.png")
    review_sheets(args.root)
    print(json.dumps({key: value for key, value in total.items() if key != "clips_checked"}, indent=2))
    for row in rows:
        previous = f"{row['old_missing_fraction']:.1%}" if row['old_missing_fraction'] is not None else "unknown"
        if row["old_selection_identity_valid"] is False:
            previous = "invalid identity"
        print(f"{row['channel']} {row['task']}: missing {previous} -> {row['missing_fraction']:.1%}; all hip/knee/ankle usable {row['hips_knees_ankles_all_usable_frame_fraction']:.1%}; all feet usable {row['feet_all_usable_frame_fraction']:.1%}")


if __name__ == "__main__":
    main()
