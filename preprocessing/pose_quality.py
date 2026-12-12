"""Participant assignments and conservative per-joint pose quality checks."""

import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, sosfiltfilt


def read_cached_tracks(folder):
    if (folder / ".tracking_publish.json").exists():
        raise RuntimeError(f"Tracking publication was interrupted in {folder}; rerun preparation with --track")
    prepared = (folder / "tracking_cache.h5").is_file()
    with h5py.File(folder / ("tracking_cache.h5" if prepared else "pose_raw.h5")) as handle:
        timestamps = handle["timestamps"][:]
    rows = np.genfromtxt(folder / ("tracking_cache.csv" if prepared else "tracks.csv"), delimiter=",", skip_header=1)
    tracks = [[] for _ in timestamps]
    for row in np.atleast_2d(rows):
        if len(row) == 8 and np.all(np.isfinite(row)):
            tracks[int(row[0])].append([*row[3:7], row[2], row[7], 0, -1])
    return timestamps, [np.asarray(items, dtype=np.float32).reshape(-1, 8) for items in tracks]


def read_tracklet_rows(path, subject, channel, task):
    if path is None:
        return []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return [row for row in rows if (row["subject_id"], row["channel_id"], row["task_name"]) == (subject, channel, task)]


def assign_tracklets(tracks, timestamps, rows, select_track):
    boxes = np.full((len(tracks), 4), np.nan, dtype=np.float32)
    ids = np.full(len(tracks), -1, dtype=np.int32)
    edits = []
    for row in rows:
        start, end, track_id = (int(row[name]) for name in ("start_frame", "end_frame", "track_id"))
        if not 0 <= start <= end < len(tracks):
            raise ValueError(f"Invalid tracklet interval: {start}:{end}")
        seed_time, seed_x, seed_y = (float(row[name]) for name in ("seed_time", "seed_x", "seed_y"))
        local_tracks = [frame if start <= i <= end else np.empty((0, 8)) for i, frame in enumerate(tracks)]
        if row.get("review_status") == "automatically_selected":
            chosen, seed_frame, method, actual_time = select_track(timestamps, local_tracks, seed_time, seed_x, seed_y, expected_track_id=track_id)
        else:
            chosen, seed_frame, method, actual_time = select_track(timestamps, local_tracks, seed_time, seed_x, seed_y)
        if chosen != track_id:
            raise ValueError(f"Tracklet seed selects {chosen}, but its assignment specifies {track_id}")
        for frame_index in range(start, end + 1):
            matches = tracks[frame_index][tracks[frame_index][:, 4] == track_id]
            if not len(matches):
                continue
            if ids[frame_index] >= 0 and ids[frame_index] != track_id:
                raise ValueError(f"Overlapping participant assignments at frame {frame_index}")
            boxes[frame_index] = matches[0, :4]
            ids[frame_index] = track_id
        edits.append({**row, "seed_frame": seed_frame, "seed_actual_time": actual_time, "selection_method": method})
    return boxes, ids, edits


def joint_groups(names):
    if len(names) == 133:
        groups = {"body": list(range(17)), "feet": list(range(17, 23)), "face": list(range(23, 91)),
                  "left_hand": list(range(91, 112)), "right_hand": list(range(112, 133))}
    else:
        feet = [i for i, name in enumerate(names) if "toe" in name or "heel" in name]
        groups = {"body": [i for i in range(len(names)) if i not in feet], "feet": feet}
    core = {"left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"}
    groups["hips_knees_ankles"] = [i for i, name in enumerate(names) if name in core]
    return groups


def quality_flags(xy, confidence, boxes, width, height, names, threshold):
    finite = np.isfinite(xy).all(axis=2) & np.isfinite(confidence)
    inside_image = finite & (xy[..., 0] >= 0) & (xy[..., 0] < width) & (xy[..., 1] >= 0) & (xy[..., 1] < height)
    padding = (boxes[:, 2:] - boxes[:, :2]) * [0.15, 0.10]
    inside_bbox = finite & (xy >= (boxes[:, :2] - padding)[:, None]).all(axis=2)
    inside_bbox &= (xy <= (boxes[:, 2:] + padding)[:, None]).all(axis=2)
    edge_censored = np.zeros_like(finite)
    # Detectors can regress a truncated box slightly inside the image edge.
    margin_x, margin_y = max(4, .01 * width), max(4, .02 * height)
    bottom = np.isfinite(boxes[:, 3]) & (boxes[:, 3] >= height - margin_y)
    top = np.isfinite(boxes[:, 1]) & (boxes[:, 1] <= max(4, .005 * height))
    face = set(joint_groups(names).get("face", []))
    for i, name in enumerate(names):
        if "ankle" in name or "toe" in name or "heel" in name:
            edge_censored[:, i] |= bottom
        elif "knee" in name:
            edge_censored[:, i] |= bottom & (xy[:, i, 1] > height - 0.15 * (boxes[:, 3] - boxes[:, 1]))
        if i in face or name in {"nose", "left_eye", "right_eye", "left_ear", "right_ear", "head"}:
            edge_censored[:, i] |= top
    near_edge = (xy[..., 0] < margin_x) | (xy[..., 0] >= width - margin_x) | (xy[..., 1] < margin_y) | (xy[..., 1] >= height - margin_y)
    edge_censored |= finite & near_edge
    usable = inside_image & inside_bbox & (confidence >= threshold) & ~edge_censored
    return {"inside_image": inside_image, "inside_bbox": inside_bbox, "edge_censored": edge_censored,
            "low_confidence": ~np.isfinite(confidence) | (confidence < threshold), "usable": usable}


def clean_keypoints(xy, timestamps, track_ids, flags, max_gap_seconds=0.12, cutoff_hz=5.0):
    cleaned = np.where(flags["usable"][..., None], xy, np.nan).astype(np.float32)
    interpolated = np.zeros(cleaned.shape[:2], dtype=bool)
    dt = float(np.mean(np.diff(timestamps))) if len(timestamps) > 1 else 1 / 30
    for joint in range(cleaned.shape[1]):
        valid = np.flatnonzero(np.isfinite(cleaned[:, joint]).all(axis=1))
        for left, right in zip(valid[:-1], valid[1:]):
            if right == left + 1 or timestamps[right] - timestamps[left] - dt > max_gap_seconds + 1e-6:
                continue
            ids = track_ids[left:right + 1]
            if ids[0] < 0 or ids[-1] != ids[0] or np.any((ids >= 0) & (ids != ids[0])):
                continue
            if np.any(flags["edge_censored"][left + 1:right, joint]):
                continue
            fraction = (timestamps[left + 1:right] - timestamps[left]) / (timestamps[right] - timestamps[left])
            cleaned[left + 1:right, joint] = cleaned[left, joint] + fraction[:, None] * (cleaned[right, joint] - cleaned[left, joint])
            interpolated[left + 1:right, joint] = True
        valid = np.isfinite(cleaned[:, joint]).all(axis=1)
        breaks = np.zeros(len(timestamps), dtype=bool)
        breaks[1:] = (np.diff(timestamps) > 1.5 * dt) | ((track_ids[1:] >= 0) & (track_ids[:-1] >= 0) & (track_ids[1:] != track_ids[:-1]))
        starts = np.flatnonzero(valid & (~np.r_[False, valid[:-1]] | breaks))
        ends = np.flatnonzero(valid & (~np.r_[valid[1:], False] | np.r_[breaks[1:], False])) + 1
        for start, end in zip(starts, ends):
            if end - start <= 15:
                continue
            times = timestamps[start:end]
            uniform = np.linspace(times[0], times[-1], end - start)
            rate = (end - start - 1) / (times[-1] - times[0])
            if cutoff_hz >= rate / 2:
                continue
            resampled = np.column_stack([np.interp(uniform, times, cleaned[start:end, joint, axis]) for axis in range(2)])
            filtered = sosfiltfilt(butter(4, cutoff_hz, fs=rate, output="sos"), resampled, axis=0)
            cleaned[start:end, joint] = np.column_stack([np.interp(times, uniform, filtered[:, axis]) for axis in range(2)])
    return cleaned, interpolated


def write_clean_pose(path, xy, timestamps, track_ids, flags, names, max_gap_seconds=0.12, cutoff_hz=5.0):
    cleaned, interpolated = clean_keypoints(xy, timestamps, track_ids, flags, max_gap_seconds, cutoff_hz)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("timestamps", data=timestamps)
        handle.create_dataset("track_id", data=track_ids)
        handle.create_dataset("keypoints/clean_xy", data=cleaned, compression="gzip")
        handle.create_dataset("flags/usable_raw", data=flags["usable"], compression="gzip")
        handle.create_dataset("flags/interpolated", data=interpolated, compression="gzip")
        for label, pair in [("pelvis", ["left_hip", "right_hip"]), ("shoulder_center", ["left_shoulder", "right_shoulder"])]:
            if all(name in names for name in pair):
                points = cleaned[:, [names.index(name) for name in pair]]
                handle.create_dataset(f"derived/{label}_xy", data=points.mean(axis=1), compression="gzip")
        handle.attrs["keypoint_names"] = json.dumps(names)
        handle.attrs["max_interpolation_gap_seconds"] = max_gap_seconds
        handle.attrs["smoothing"] = f"4th-order zero-phase Butterworth {cutoff_hz} Hz; uniform time resampling within continuous identity segments, then back to original timestamps"
        handle.attrs["visibility"] = "usability is a confidence/image heuristic, not an observed occlusion label"
    return interpolated
