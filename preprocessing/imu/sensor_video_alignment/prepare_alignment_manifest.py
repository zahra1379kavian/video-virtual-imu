#!/usr/bin/env python3
"""Refresh all-subject IMU/video candidates without inventing verification or events."""

import argparse
import copy
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import av
import h5py
import numpy as np

if __package__:
    from .align_imu_video import check_settings, check_times, segments
    from .alignment_conditions import reviewed_condition
else:
    from align_imu_video import check_settings, check_times, segments
    from alignment_conditions import reviewed_condition

HERE = Path(__file__).resolve().parent
VIDEO_TASKS = {"walking": "walking", "walk": "walking", "360_turn": "360_turn", "360_degree_turn": "360_turn", "turn_360": "360_turn", "sit_to_stand": "sit_to_stand", "tug": "tug", "sway_open": "sway_open", "sway_close": "sway_close"}
IMU_TASKS = {"walk": "walking", "turn_360": "360_turn", "sit_to_stand": "sit_to_stand", "tug": "tug"}
SWAY_TASKS = {"eyes_open": "sway_open", "eyes_closed": "sway_close"}


def inspect_imu(path):
    with h5py.File(path, "r") as handle:
        attrs = handle.attrs
        row = {key: str(attrs[key]) for key in ["subject", "session", "task", "condition", "status"]}
        origin = int(attrs["recording_start_us"])
        absolute = handle["Time"][:]
        times = (absolute.astype(np.int64) - origin) / 1e6
        check_times(times)
        sensors = handle["Sensors"]
        consistent = np.allclose(handle["t"][:], times - times[0], rtol=0, atol=1e-9)
        shared = bool(attrs.get("time_identical_all_sensors", False))
        shapes = all(sensor[name].shape == (len(times), 3) for sensor in sensors.values() for name in ["Accelerometer", "Gyroscope"])
        sensor_times = all("Time" not in sensor or np.array_equal(sensor["Time"][:], absolute) for sensor in sensors.values())
        if attrs.get("stage") != "clean" or absolute.dtype.kind not in "iu" or times[0] < 0 or len(sensors) != 15 or not (consistent and shared and shapes and sensor_times):
            raise ValueError("clean IMU must have 15 sensors, integer microseconds and one consistent Time/t axis")
        row.update(recording_start_us=origin, clean_start_s=float(times[0]), clean_end_s=float(times[-1]), samples=len(times), sensor_count=len(sensors), time_identical_all_sensors=shared)
        row["thigh_frames"] = {sid: {key: bool(sensors[sid].attrs[key]) for key in ["frame_ok", "quiet_ok"] if key in sensors[sid].attrs} for sid in ["6306", "6307"]}
    return row


def subject_videos(subject):
    videos = {}
    for channel in sorted(subject.glob("ch*")):
        if not channel.is_dir() or not re.fullmatch(r"ch\d+", channel.name):
            continue
        for path in sorted(channel.glob("*.mp4")):
            task = VIDEO_TASKS.get(path.stem.lower())
            if task is None:
                continue
            key = (channel.name, task)
            if key in videos:
                raise ValueError(f"multiple task videos for {subject.name}/{channel.name}/{task}")
            videos[key] = path
    return videos


def inspect_camera(video, pose_file, settings):
    result = dict(source_video=str(video), pose_available=pose_file.is_file(), pose_review_status="pose_not_generated", issues=[])
    with av.open(str(video), options={"probesize": "32768", "analyzeduration": "1"}) as container:
        stream = container.streams.video[0]
        result["video"] = dict(header_frames=int(stream.frames), average_fps=float(stream.average_rate) if stream.average_rate else None, header_duration_s=float(stream.duration * stream.time_base) if stream.duration else None)
    if not result["pose_available"]:
        return result
    if (pose_file.parent / ".pose_publish.json").exists():
        result.update(pose_available=False, pose_review_status="pose_being_published")
        return result
    metadata_file = pose_file.parent / "metadata.json"
    metadata = json.loads(metadata_file.read_text()) if metadata_file.is_file() else {}
    qc_file = pose_file.parent / "qc.json"
    qc = json.loads(qc_file.read_text()) if qc_file.is_file() else {}
    recorded_review = metadata.get("participant_selection", {}).get("review_status", "review_status_missing")
    result["pose_review_status"] = "reviewed" if qc.get("review_status") == "reviewed" else recorded_review
    for key, expected in [("subject", video.parent.parent.name), ("channel", video.parent.name), ("task", pose_file.parent.name)]:
        if metadata.get(key) != expected:
            result["issues"].append(f"pose metadata {key} differs from the task video")
    if metadata.get("source_video") and Path(metadata["source_video"]).resolve() != video.resolve():
        result["issues"].append("pose source video differs from the task video")
    expected_stat = metadata.get("source_video_stat")
    actual_stat = video.stat()
    if expected_stat and expected_stat != dict(size=actual_stat.st_size, mtime_ns=actual_stat.st_mtime_ns):
        result["issues"].append("task video changed since pose extraction")
    with h5py.File(pose_file, "r") as handle:
        times = handle["timestamps"][:].astype(float)
        check_times(times)
        tracks = handle["track_id"][:]
        names = json.loads(handle.attrs["keypoint_names"])
        if tracks.shape != times.shape:
            raise ValueError("pose track IDs must share the timestamp axis")
        pose = dict(frames=len(times), start_s=float(times[0]), end_s=float(times[-1]), median_frame_interval_s=float(np.median(np.diff(times))), smoothing=str(handle.attrs.get("smoothing", "unspecified")), thighs={})
        for side in ["left", "right"]:
            joints = [names.index(f"{side}_hip"), names.index(f"{side}_knee")]
            points = handle["keypoints/clean_xy"][:, joints]
            valid = (tracks >= 0) & handle["flags/usable_raw"][:, joints].all(axis=1)
            valid &= ~handle["flags/interpolated"][:, joints].any(axis=1)
            valid &= np.isfinite(points).all(axis=(1, 2)) & (np.linalg.norm(points[:, 1] - points[:, 0], axis=1) > 0)
            intervals = segments(times, valid, settings["max_gap_s"], tracks)
            longest = max(intervals, key=lambda pair: times[pair[1] - 1] - times[pair[0]], default=None)
            bounds = [float(times[longest[0]]), float(times[longest[1] - 1])] if longest else None
            pose["thighs"][side] = dict(usable_fraction=float(valid.mean()), longest_valid_interval_s=bounds)
        result["pose"] = pose
        if result["video"]["header_frames"] and len(times) != result["video"]["header_frames"]:
            result["issues"].append("pose row count differs from the task video header")
    return result


def fit_window(camera, settings, side="left"):
    pose = camera.get("pose", {})
    bounds = pose.get("thighs", {}).get(side, {}).get("longest_valid_interval_s")
    end = pose.get("end_s", camera.get("video", {}).get("header_duration_s"))
    start = pose.get("start_s", 0.0)
    guard = max(0.5, settings["boundary_s"])
    if bounds and bounds[1] - bounds[0] >= settings["min_overlap_s"] + 2 * guard:
        start, end = bounds
    start += guard
    end = min(start + 10, end - guard) if end is not None else start + 10
    if end <= start:
        return None
    return [round(start, 6), round(end, 6)]


def order_pairs(pairs, previous):
    priority = {pair["id"]: index for index, pair in enumerate(previous)}
    remaining = sorted(pairs, key=lambda pair: priority.get(pair["id"], len(priority)))
    identifiers = {pair["id"] for pair in pairs}
    ordered, seen = [], set()
    while remaining:
        for index, pair in enumerate(remaining):
            transfers = [pair.get("transfer", {})] + [camera.get("transfer", {}) for camera in pair["cameras"].values()]
            dependencies = {transfer["pair_id"] for transfer in transfers if "pair_id" in transfer} & identifiers
            if dependencies <= seen:
                ordered.append(remaining.pop(index))
                seen.add(pair["id"])
                break
        else:
            raise ValueError("timing transfers contain a cycle; manifest was not overwritten")
    return ordered


def build_manifest(config, data_root, pose_root, camera_cache=None, imu_cache=None, progress=False):
    settings = config["settings"]
    check_settings(settings)
    old_pairs = defaultdict(list)
    for pair in config["pairs"]:
        old_pairs[(data_root / pair["imu_file"]).resolve()].append(pair)
    camera_cache = {} if camera_cache is None else camera_cache
    imu_cache = {} if imu_cache is None else imu_cache
    pairs, skipped, unmatched, subject_rows, repetitions = [], [], [], [], []
    subjects = sorted(path for path in data_root.glob("Sub[0-9][0-9][0-9]") if path.is_dir())
    if config.get("subjects"):
        subjects = [subject for subject in subjects if subject.name in config["subjects"]]
    used_ids = set()
    observed_imu = set()
    for subject in subjects:
        videos = subject_videos(subject)
        trials, grouped = [], defaultdict(list)
        clean_files = sorted((subject / "imu/cleanData").glob("*.h5"))
        for path in clean_files:
            stat = path.stat()
            key = (str(path), stat.st_size, stat.st_mtime_ns)
            try:
                if key not in imu_cache:
                    imu_cache[key] = inspect_imu(path)
                row = copy.deepcopy(imu_cache[key])
                if row["subject"] != subject.name:
                    raise ValueError("clean IMU subject differs from its subject folder")
                review = config.get("condition_reviews", {}).get(subject.name, {}).get(path.stem)
                if review:
                    row["condition"] = reviewed_condition(path, row, review)
                    row["condition_review"] = copy.deepcopy(review)
                row["imu_file"] = str(path.relative_to(data_root))
                trials.append(row)
                grouped[(row["session"], row["task"], row["condition"])].append(row)
                observed_imu.add(path.resolve())
            except (OSError, KeyError, ValueError) as error:
                skipped.append(dict(subject=subject.name, imu_file=str(path.relative_to(data_root)), reason=str(error)))
        for group in grouped.values():
            if len(group) > 1:
                first = group[0]
                repetitions.append(dict(subject=subject.name, session=first["session"], task=first["task"], condition=first["condition"], imu_files=[row["imu_file"] for row in group]))
            for attempt, row in enumerate(group, 1):
                row["attempt"] = str(attempt)
        subject_pairs = []
        used_videos = set()
        for row in trials:
            task = SWAY_TASKS.get(row["condition"]) if row["task"] == "sway" else IMU_TASKS.get(row["task"])
            matches = {channel: video for (channel, video_task), video in videos.items() if video_task == task}
            if not matches:
                entry = dict(subject=subject.name, session=row["session"], task=row["task"], condition=row["condition"], imu_file=row["imu_file"], reason="no task video matching the IMU task and condition")
                if (data_root / row["imu_file"]).resolve() in old_pairs:
                    entry["previous_pairs"] = old_pairs[(data_root / row["imu_file"]).resolve()]
                skipped.append(entry)
                continue
            used_videos.update(matches.values())
            cameras = {}
            for channel, video in matches.items():
                pose_file = pose_root / subject.name / "video_pose" / channel / task / "pose_clean.h5"
                signature = [(str(path), path.stat().st_size, path.stat().st_mtime_ns) if path.is_file() else (str(path), None, None) for path in [video, pose_file, pose_file.parent / "metadata.json", pose_file.parent / ".pose_publish.json"]]
                key = (tuple(signature), settings["max_gap_s"])
                try:
                    if key not in camera_cache:
                        camera_cache[key] = inspect_camera(video, pose_file, settings)
                    evidence = copy.deepcopy(camera_cache[key])
                except (OSError, KeyError, ValueError, av.error.FFmpegError) as error:
                    evidence = dict(source_video=str(video), pose_available=False, pose_review_status="input_error", issues=[str(error)])
                cameras[channel] = dict(pose_file=str(pose_file.relative_to(pose_root)), verified=False, signal=dict(kind="thigh_velocity", side="left", sign=1, plane_verified=False), events=[], exclusions_s=[], source_video=str(video), pose_review_status=evidence["pose_review_status"], input_evidence=evidence)
            reference = max(cameras, key=lambda channel: cameras[channel]["input_evidence"].get("pose", {}).get("thighs", {}).get("left", {}).get("usable_fraction", -1))
            identifier = f"{subject.name}_{Path(row['imu_file']).stem}"
            group = grouped[(row["session"], row["task"], row["condition"])]
            existing = old_pairs.get((data_root / row["imu_file"]).resolve(), [{}])
            for original in existing:
                if original and original["condition"] != row["condition"]:
                    original = {"id": original["id"]}
                pair = dict(id=identifier, subject=subject.name, session=row["session"], task=row["task"], condition=row["condition"], attempt=row["attempt"], verified=False, match_notes="", imu_file=row["imu_file"], imu_signal=dict(kind="gyro", sensor="6306", axis="y", sign=1), imu_exclusions_s=[], reference_camera=reference, events=[], cameras={})
                pair.update(copy.deepcopy(original))
                if row.get("condition_review"):
                    pair["condition_review"] = row["condition_review"]
                if pair["id"] in used_ids:
                    raise ValueError(f"duplicate pair ID: {pair['id']}")
                used_ids.add(pair["id"])
                prior_cameras = pair["cameras"]
                for channel, camera in cameras.items():
                    evidence = camera["input_evidence"]
                    camera.update(copy.deepcopy(prior_cameras.get(channel, {})))
                    configured_pose = (pose_root / camera["pose_file"]).resolve()
                    expected_pose = pose_root / subject.name / "video_pose" / channel / task / "pose_clean.h5"
                    if configured_pose != expected_pose.resolve():
                        try:
                            evidence = inspect_camera(matches[channel], configured_pose, settings)
                        except (OSError, KeyError, ValueError, av.error.FFmpegError) as error:
                            evidence = dict(pose_available=False, pose_review_status="input_error", issues=[str(error)])
                    camera.update(input_evidence=evidence, pose_review_status=evidence["pose_review_status"])
                pair["cameras"] = cameras
                for channel, camera in prior_cameras.items():
                    if channel not in cameras:
                        camera["input_evidence"] = dict(pose_available=False, issues=["configured camera no longer has a matching task video"])
                        cameras[channel] = camera
                reference = pair["reference_camera"]
                if reference not in cameras:
                    raise ValueError(f"configured reference camera is absent for {pair['id']}")
                side = cameras[reference]["signal"].get("side", "left")
                window = fit_window(cameras[reference]["input_evidence"], settings, side)
                pair.setdefault("fit_window_s", window or [0.5, 10.5])
                start, end = pair["fit_window_s"]
                pair.setdefault("offset_range_s", [round(start - row["clean_end_s"], 6), round(end - row["clean_start_s"], 6)])
                for channel, camera in cameras.items():
                    if channel != reference:
                        camera.setdefault("fit_window_s", pair["fit_window_s"])
                        camera.setdefault("offset_range_s", [-2, 2])
                missing = [channel for channel, camera in cameras.items() if not camera["input_evidence"].get("pose_available")]
                requirements = []
                if not pair["verified"] or not pair["match_notes"]:
                    requirements.append("confirm subject/session/task/condition/video attempt and fill match_notes")
                if len(group) > 1:
                    requirements.append("resolve which repeated IMU attempt corresponds to the task video")
                if any(not camera["verified"] or not camera["signal"].get("plane_verified", camera["signal"].get("calibration_verified", False)) for camera in cameras.values()):
                    requirements.append("verify participant pose, comparable movement plane, thigh axis and signal signs")
                if row["task"] == "sway" and "transfer" not in pair:
                    requirements.append("provide a validated uninterrupted-session transfer and verified clip-boundary deltas")
                elif "transfer" not in pair and sum(event.get("role") == "validate" for event in pair["events"]) < settings["min_validation_events"]:
                    requirements.append("annotate distinct IMU/reference-camera validation events across common coverage")
                if any(channel != reference and "transfer" not in camera and sum(event.get("role") == "validate" for event in camera["events"]) < settings["min_validation_events"] for channel, camera in cameras.items()):
                    requirements.append("annotate separate validation events or validated transfers for other cameras")
                if not settings["pilot_reviewed"]:
                    requirements.append("review pilot fitting and acceptance thresholds")
                if window is None or window[1] - window[0] < settings["min_overlap_s"]:
                    requirements.append("select a fitting interval with sufficient valid motion and overlap")
                if row["status"] == "invalid":
                    requirements.append("review vendor-invalid IMU trial before inclusion")
                input_issues = [f"{channel}: {issue}" for channel, camera in cameras.items() for issue in camera["input_evidence"]["issues"]]
                pair.update(imu_status=row["status"], imu_timing={key: value for key, value in row.items() if key not in ["subject", "session", "task", "condition", "status", "attempt", "imu_file"]})
                pair["preparation"] = dict(status="pending_pose" if missing else "inputs_present_requires_validation", missing_pose_cameras=missing, input_issues=input_issues, candidate_imu_files=[candidate["imu_file"] for candidate in group], suggested_fit_window_s=window, review_required=requirements)
                pair["candidate_notes"] = "Task/condition candidates only. Attempt is chronological IMU recording order; confirm video session and repetition. Default thigh axis/sign and camera offset range are proposals, not measured calibration."
                pairs.append(pair)
                subject_pairs.append(pair)
        for (channel, task), video in videos.items():
            if video not in used_videos:
                unmatched.append(dict(subject=subject.name, camera=channel, task=task, source_video=str(video), reason="no clean IMU trial with the matching task and condition"))
        if not clean_files:
            skipped.append(dict(subject=subject.name, reason="no clean IMU HDF5"))
        available = {camera["pose_file"] for pair in subject_pairs for camera in pair["cameras"].values() if camera["input_evidence"].get("pose_available")}
        missing = {camera["pose_file"] for pair in subject_pairs for camera in pair["cameras"].values() if not camera["input_evidence"].get("pose_available")}
        subject_rows.append(dict(subject=subject.name, clean_imu_trials=len(clean_files), recognized_task_videos=len(videos), candidate_trials=len(subject_pairs), available_candidate_pose_files=len(available), pending_candidate_pose_files=len(missing)))
        if progress:
            print(f"{subject.name}: {len(clean_files)} IMU trials, {len(subject_pairs)} candidates, {len(available)} available poses, {len(missing)} pending poses", flush=True)
    for path, originals in old_pairs.items():
        if path not in observed_imu:
            for original in originals:
                skipped.append(dict(subject=original["subject"], imu_file=original["imu_file"], reason="previously configured IMU file is absent or invalid; prior configuration retained below", previous_pair=original))
    pairs = order_pairs(pairs, config["pairs"])
    output = copy.deepcopy(config)
    output.update(data_root=str(data_root), pairs=pairs)
    if pose_root != data_root or "pose_root" in config:
        output["pose_root"] = str(pose_root)
    statuses = Counter(pair["preparation"]["status"] for pair in pairs)
    output["preparation"] = dict(status="all_subjects_indexed_requires_validation", refreshed_at_utc=datetime.now(timezone.utc).isoformat(), subjects_scanned=len(subjects), clean_imu_trials=sum(row["clean_imu_trials"] for row in subject_rows), subjects_with_candidates=sorted({pair["subject"] for pair in pairs}), candidate_trials=len(pairs), camera_entries=sum(len(pair["cameras"]) for pair in pairs), pair_input_statuses=dict(statuses), subjects=subject_rows, repeated_trial_groups=repetitions, skipped=skipped, unmatched_videos=unmatched, notes="All observed subject folders are accounted for. Missing poses retain expected paths so extraction can finish independently. Verification, events, exclusions and reviewed settings are preserved; file existence and task labels never establish synchronization.")
    return output


def refresh_manifest(path, data_root=None, pose_root=None, camera_cache=None, imu_cache=None):
    before = path.read_text()
    config = json.loads(before)
    data_root = (data_root or path.parent / config["data_root"]).resolve(strict=True)
    pose_root = (pose_root or path.parent / config.get("pose_root", str(data_root))).resolve(strict=True)
    output = build_manifest(config, data_root, pose_root, camera_cache, imu_cache, progress=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    if path.read_text() != before:
        pending.unlink()
        raise ValueError("manifest changed during the scan; rerun to preserve the new edits")
    pending.replace(path)
    prep = output["preparation"]
    print(f"{prep['refreshed_at_utc']}: {prep['subjects_scanned']} subjects, {prep['candidate_trials']} candidate trials, {prep['camera_entries']} camera entries | {prep['pair_input_statuses']}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, default=HERE / "my_alignment.json")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--pose-root", type=Path)
    args = parser.parse_args()
    refresh_manifest(args.manifest.resolve(), args.data_root, args.pose_root)


if __name__ == "__main__":
    main()
