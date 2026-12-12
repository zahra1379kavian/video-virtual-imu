#!/usr/bin/env python3
"""Track participants and extract RTMW-L WholeBody poses; --auto handles selection and export."""

from study_paths import DATA_ROOT

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import re
import sys
import time
import traceback
from contextlib import redirect_stdout
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import av
import cv2
import h5py
import numpy as np
import torch
from boxmot import BoTSORT
from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmdet.apis import inference_detector, init_detector
from mmpose.apis import init_model as init_pose_model
from mmpose.utils import register_all_modules as register_mmpose_modules

from pose_quality import assign_tracklets, joint_groups, quality_flags, read_cached_tracks, read_tracklet_rows, write_clean_pose
from pose_runtime import cpu_detector_postprocess, enable_onnx, infer_pose
from pose_outputs import OUTPUT_FILES, PIPELINE_VERSION, pending_path, publish_outputs, same_source_video
from pose_selection import REFERENCE_TASKS, SELECTION_VERSION


MODEL_DIR = Path.home() / ".cache" / "fall_pose_models"
DETECTOR_CHECKPOINT = MODEL_DIR / "rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth"
POSE_CHECKPOINT = MODEL_DIR / "rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth"
REID_CHECKPOINT = MODEL_DIR / "osnet_x0_25_msmt17.pt"

DETECTOR_NAME = "RTMDet-m COCO"
POSE_NAME = "RTMW-L Cocktail14 WholeBody 133 384x288"
POSE_CONFIG = "configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py"
REID_NAME = "OSNet x0.25 MSMT17"
DEFAULT_PREPROCESSED = (DATA_ROOT / 'preprocessed')
TASK_ORDER = ["360_turn", "sit_to_stand", "sway_close", "sway_open", "tug", "walking"]
TASK_ALIASES = {"360": "360_turn", "360_degree_turn": "360_turn", "turn_360": "360_turn", "sitstand": "sit_to_stand", "walk": "walking"}


def package_config(package, relative):
    root = Path(__import__(package).__file__).resolve().parent
    return root / ".mim" / relative


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect_video(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate) if stream.average_rate else 30.0
        return argparse.Namespace(width=stream.codec_context.width, height=stream.codec_context.height, average_rate=rate, time_base=str(stream.time_base), nominal_frames=int(stream.frames) if stream.frames else None)


def decoded_frames(path):
    """Yield decoded index, presentation timestamp, and BGR frame."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for index, frame in enumerate(container.decode(stream)):
            if frame.pts is not None:
                timestamp = float(frame.pts * frame.time_base)
            elif frame.time is not None:
                timestamp = float(frame.time)
            else:
                raise RuntimeError(f"Frame {index} has no presentation timestamp")
            yield index, timestamp, frame.to_ndarray(format="bgr24")


def init_detector_model(config_path, device, input_size):
    cfg = Config.fromfile(str(config_path))
    for pipeline in (cfg.test_pipeline, cfg.test_dataloader.dataset.pipeline):
        for transform in pipeline:
            if transform.get("type") == "Resize":
                transform["scale"] = (input_size, input_size)
            elif transform.get("type") == "Pad" and "size" in transform:
                transform["size"] = (input_size, input_size)
    cfg.model.test_cfg.score_thr = 0.001
    model = init_detector(cfg, str(DETECTOR_CHECKPOINT), device=device)
    if device == "mps":
        cpu_detector_postprocess(model)
    return model


class IdentityCameraMotion:
    """No camera-motion compensation: all study cameras are fixed."""

    @staticmethod
    def apply(_image, _detections):
        return np.eye(2, 3, dtype=np.float32)


def init_tracker(device, frame_rate, track_buffer=180, proximity_thresh=1.0):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    settings = dict(track_high_thresh=0.30, track_low_thresh=0.10, new_track_thresh=0.30, track_buffer=track_buffer, match_thresh=0.80)
    settings.update(proximity_thresh=proximity_thresh, appearance_thresh=0.25, cmc_method="none", frame_rate=frame_rate)
    tracker = BoTSORT(model_weights=REID_CHECKPOINT, device=torch.device(device), fp16=device.startswith("cuda"), **settings)
    tracker.cmc = IdentityCameraMotion()
    return tracker


def person_detections(result, low_threshold=0.10):
    instances = result.pred_instances
    boxes = instances.bboxes.detach().cpu().numpy()
    scores = instances.scores.detach().cpu().numpy()
    labels = instances.labels.detach().cpu().numpy()
    keep = (labels == 0) & (scores >= low_threshold)
    return np.column_stack([boxes[keep], scores[keep], np.zeros(keep.sum(), dtype=np.float32)]).astype(np.float32)


def track_people(video, detector, tracker, detector_batch, detection_path=None):
    timestamps = []
    tracks = []
    batch = []
    detection_rows = []
    offsets = [0]
    started = time.perf_counter()

    def consume(items):
        images = [item[2] for item in items]
        results = inference_detector(detector, images if len(images) > 1 else images[0])
        if len(images) == 1:
            results = [results]
        for (_, timestamp, image), result in zip(items, results):
            detections = person_detections(result)
            detection_rows.extend(detections)
            offsets.append(len(detection_rows))
            # Suppress BoxMOT's IoU debug prints.
            with redirect_stdout(io.StringIO()):
                output = tracker.update(detections, image)
            timestamps.append(timestamp)
            tracks.append(np.asarray(output, dtype=np.float32).reshape(-1, 8))
            if len(timestamps) == 1 or len(timestamps) % 300 == 0:
                elapsed = time.perf_counter() - started
                print(f"  track {len(timestamps)} frames | {len(timestamps) / max(elapsed, 1e-9):.1f} fps", flush=True)

    with DefaultScope.overwrite_default_scope("mmdet"):
        for item in decoded_frames(video):
            batch.append(item)
            if len(batch) == detector_batch:
                consume(batch)
                batch = []
        if batch:
            consume(batch)
    if detection_path is not None:
        with h5py.File(detection_path, "w") as handle:
            handle.create_dataset("timestamps", data=timestamps)
            handle.create_dataset("offsets", data=offsets)
            handle.create_dataset("detections_xyxy_score_class", data=np.asarray(detection_rows, dtype=np.float32).reshape(-1, 6), compression="gzip")
            handle.attrs["meaning"] = "person detections >=0.10 before tracking; offsets delimit each decoded frame"
    return np.asarray(timestamps, dtype=np.float64), tracks, time.perf_counter() - started


def select_track(timestamps, tracks, seed_time, seed_x, seed_y, search_seconds=0.75, expected_track_id=None):
    candidates = []
    for frame_index in np.argsort(np.abs(timestamps - seed_time)):
        delta = abs(float(timestamps[frame_index]) - seed_time)
        if delta > search_seconds:
            break
        for track in tracks[int(frame_index)]:
            if expected_track_id is not None and int(track[4]) != expected_track_id:
                continue
            x1, y1, x2, y2 = map(float, track[:4])
            if not (x1 <= seed_x <= x2 and y1 <= seed_y <= y2):
                continue
            centre_distance = math.hypot(seed_x - (x1 + x2) / 2, seed_y - (y1 + y2) / 2)
            candidates.append(((delta, centre_distance), int(frame_index), track))
    if not candidates:
        raise RuntimeError(f"Seed ({seed_x:.1f}, {seed_y:.1f}) is outside every tracked box within {search_seconds:.2f}s of {seed_time:.3f}s; select the participant in a visible frame")
    _, frame_index, chosen = min(candidates, key=lambda item: item[0])
    return int(round(float(chosen[4]))), frame_index, "point_inside_box", float(timestamps[frame_index])


def selected_boxes(tracks, track_priority):
    boxes = np.full((len(tracks), 4), np.nan, dtype=np.float32)
    source_track_ids = np.full(len(tracks), -1, dtype=np.int32)
    for frame_index, frame_tracks in enumerate(tracks):
        by_id = {int(round(float(track[4]))): track for track in frame_tracks}
        for track_id in track_priority:
            if track_id in by_id:
                boxes[frame_index] = by_id[track_id][:4]
                source_track_ids[frame_index] = track_id
                break
    return boxes, source_track_ids


def pose_arrays(video, boxes, pose_model, width, height, fps, overlay_path, source_track_ids, confidence_threshold, overlay_width=1344, timestamps=None, detector=None, detection_audit_path=None, audit_stride=0):
    frame_count = len(boxes)
    names = [pose_model.dataset_meta["keypoint_id2name"][i] for i in range(pose_model.dataset_meta["num_keypoints"])]
    keypoints = np.full((frame_count, len(names), 2), np.nan, dtype=np.float32)
    scores = np.full((frame_count, len(names)), np.nan, dtype=np.float32)
    quality_scores = np.full_like(scores, np.nan)
    overlay_width = min(overlay_width, width)
    overlay_height = int(round(height * overlay_width / width)) // 2 * 2
    writer = cv2.VideoWriter(str(overlay_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (overlay_width, overlay_height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open overlay writer: {overlay_path}")
    skeleton = pose_model.dataset_meta.get("skeleton_links", [])
    started = time.perf_counter()
    decoded_count = 0
    audit_frames, audit_rows, audit_offsets = [], [], [0]
    missing = ~np.isfinite(boxes).all(axis=1)
    audit_indices = set()
    if detector is not None and audit_stride:
        for interval in missing_intervals(missing, timestamps):
            audit_indices.update(range(interval["start_frame"], interval["end_frame"] + 1, audit_stride))
            audit_indices.add(interval["end_frame"])
    try:
        for frame_index, _timestamp, image in decoded_frames(video):
            if frame_index >= frame_count:
                raise RuntimeError("Second decode produced more frames than tracking pass")
            decoded_count += 1
            if timestamps is not None and abs(_timestamp - timestamps[frame_index]) > 1e-5:
                raise RuntimeError(f"Timestamp mismatch at frame {frame_index}: {_timestamp} versus {timestamps[frame_index]}")
            if frame_index in audit_indices:
                with DefaultScope.overwrite_default_scope("mmdet"):
                    detected = person_detections(inference_detector(detector, image))
                audit_frames.append(frame_index)
                audit_rows.extend(detected)
                audit_offsets.append(len(audit_rows))
            box = boxes[frame_index]
            if np.all(np.isfinite(box)):
                clipped_box = box.copy()
                clipped_box[[0, 2]] = np.clip(clipped_box[[0, 2]], 0, width - 1)
                clipped_box[[1, 3]] = np.clip(clipped_box[[1, 3]], 0, height - 1)
                results = infer_pose(pose_model, image, clipped_box[None, :])
                if results:
                    pred = results[0].pred_instances
                    keypoints[frame_index] = np.asarray(pred.keypoints[0], dtype=np.float32)
                    scores[frame_index] = np.asarray(pred.keypoint_scores[0], dtype=np.float32)
                    quality_scores[frame_index] = np.asarray(pred.keypoints_visible[0], dtype=np.float32)
                flags = quality_flags(keypoints[frame_index:frame_index + 1], quality_scores[frame_index:frame_index + 1], boxes[frame_index:frame_index + 1], width, height, names, confidence_threshold)
                draw_overlay(image, box, int(source_track_ids[frame_index]), keypoints[frame_index], np.where(flags["usable"][0], quality_scores[frame_index], np.nan), skeleton, confidence_threshold)
            else:
                cv2.putText(image, "participant box unavailable; pose left missing", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 255), 3, cv2.LINE_AA)
            writer.write(cv2.resize(image, (overlay_width, overlay_height)))
            if frame_index % 300 == 0:
                elapsed = time.perf_counter() - started
                print(f"  pose {frame_index + 1}/{frame_count} frames | {decoded_count / max(elapsed, 1e-9):.1f} fps", flush=True)
    finally:
        writer.release()
    if decoded_count != frame_count:
        raise RuntimeError(f"Decode mismatch: tracking pass={frame_count}, pose pass={decoded_count}")
    if detection_audit_path is not None:
        with h5py.File(detection_audit_path, "w") as handle:
            handle.create_dataset("frame_index", data=np.asarray(audit_frames, dtype=np.int32))
            handle.create_dataset("timestamps", data=timestamps[audit_frames])
            handle.create_dataset("offsets", data=audit_offsets)
            handle.create_dataset("detections_xyxy_score_class", data=np.asarray(audit_rows, dtype=np.float32).reshape(-1, 6), compression="gzip")
            handle.attrs["meaning"] = "sampled missing-box frames only; detections before tracking, no participant identity inferred"
            handle.attrs["stride_frames"] = audit_stride
    return keypoints, scores, quality_scores, time.perf_counter() - started


def draw_overlay(image, box, track_id, xy, confidence, skeleton, threshold):
    x1, y1, x2, y2 = np.rint(box).astype(int)
    cv2.rectangle(image, (x1, y1), (x2, y2), (30, 230, 30), 4)
    valid_scores = confidence[np.isfinite(confidence)]
    mean_conf = float(np.mean(valid_scores)) if len(valid_scores) else float("nan")
    cv2.putText(image, f"participant ID {track_id} | pose mean {mean_conf:.2f}", (max(0, x1), max(40, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 230, 30), 3, cv2.LINE_AA)
    for a, b in skeleton:
        if confidence[a] >= threshold and confidence[b] >= threshold and np.all(np.isfinite(xy[[a, b]])):
            thickness = 1 if max(a, b) >= 23 else 3
            cv2.line(image, tuple(np.rint(xy[a]).astype(int)), tuple(np.rint(xy[b]).astype(int)), (255, 170, 0), thickness, cv2.LINE_AA)
    for index, (point, score) in enumerate(zip(xy, confidence)):
        if not np.all(np.isfinite(point)) or not np.isfinite(score):
            continue
        color = (20, 220, 20) if score >= 0.5 else ((0, 220, 255) if score >= threshold else (0, 0, 255))
        radius = 6 if index < 23 else (2 if index < 91 else 3)
        cv2.circle(image, tuple(np.rint(point).astype(int)), radius, color, -1, cv2.LINE_AA)


def missing_intervals(mask, timestamps):
    intervals = []
    start = None
    for index, missing in enumerate(np.append(mask, False)):
        if missing and start is None:
            start = index
        elif not missing and start is not None:
            end = index - 1
            intervals.append({"start_frame": start, "end_frame": end, "start_time": float(timestamps[start]), "end_time": float(timestamps[end]), "frames": end - start + 1})
            start = None
    return intervals


def create_qc(timestamps, boxes, scores, names, threshold, track_seconds, pose_seconds, flags=None, tracks=None):
    missing = ~np.all(np.isfinite(boxes), axis=1)
    joint_summary = {}
    for index, name in enumerate(names):
        values = scores[:, index]
        finite = np.isfinite(values)
        joint_summary[name] = {"mean_confidence": float(np.nanmean(values)) if np.any(finite) else None, "low_or_missing_fraction": float(np.mean(~finite | (values < threshold)))}
    jumps = []
    valid_indices = np.flatnonzero(~missing)
    for previous, current in zip(valid_indices[:-1], valid_indices[1:]):
        if current != previous + 1:
            continue
        prev_center = (boxes[previous, :2] + boxes[previous, 2:]) / 2
        curr_center = (boxes[current, :2] + boxes[current, 2:]) / 2
        prev_height = max(float(boxes[previous, 3] - boxes[previous, 1]), 1.0)
        if np.linalg.norm(curr_center - prev_center) > 0.5 * prev_height:
            jumps.append(int(current))
    duration = max(track_seconds + pose_seconds, 1e-9)
    qc = {"review_status": "requires_manual_overlay_review", "confidence_threshold": threshold, "frames": int(len(timestamps)), "bbox_jump_flag_frames": jumps, "joint_summary": joint_summary}
    qc["participant_track_missing_frames"] = int(np.sum(missing))
    qc["participant_track_missing_fraction"] = float(np.mean(missing))
    qc["participant_track_missing_intervals"] = missing_intervals(missing, timestamps)
    qc["processing_seconds"] = {"detect_and_track": track_seconds, "pose_and_overlay": pose_seconds, "total": track_seconds + pose_seconds}
    qc["processing_frames_per_second"] = float(len(timestamps) / duration)
    qc["manual_review_required"] = ["identity switches or wrong participant", "left/right swaps", "anatomically implausible landmarks", "quiet-standing jitter", "clinician overlap"]
    if flags is not None:
        present = ~missing
        qc["joint_groups"] = {}
        for group, indices in joint_groups(names).items():
            valid = flags["usable"][:, indices]
            summary = {"landmarks": len(indices), "usable_joint_fraction": float(valid.mean()), "all_joints_usable_frame_fraction": float(valid.all(axis=1).mean())}
            summary["usable_joint_fraction_given_box"] = float(valid[present].mean()) if present.any() else None
            summary["edge_censored_joint_fraction"] = float(flags["edge_censored"][:, indices].mean())
            qc["joint_groups"][group] = summary
        qc["usability_definition"] = "confidence, image/bounding-box bounds and conservative image-edge censorship; actual occlusion remains unknown"
        qc["pose_missing_despite_box_frames"] = int(np.sum(present & ~np.isfinite(scores).any(axis=1)))
    if tracks is not None:
        any_track = np.asarray([bool(len(frame)) for frame in tracks])
        qc["missing_box_diagnosis"] = {"missing_with_other_tracks": int(np.sum(missing & any_track)), "missing_without_any_track": int(np.sum(missing & ~any_track)), "meaning": "other tracks may be clinician/objects; no-track frames are not proof of detector failure or being out of view"}
    return qc


def write_tracks_csv(path, timestamps, tracks):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "timestamp", "track_id", "x1", "y1", "x2", "y2", "confidence"])
        for frame_index, frame_tracks in enumerate(tracks):
            for track in frame_tracks:
                writer.writerow([frame_index, f"{timestamps[frame_index]:.9f}", int(round(float(track[4]))), *[f"{v:.4f}" for v in track[:4]], f"{track[5]:.6f}"])


def write_h5(path, timestamps, boxes, source_track_ids, keypoints, scores, width, height, names, quality=None, quality_scores=None):
    present = np.all(np.isfinite(boxes), axis=1)
    track_ids = np.where(present, source_track_ids, -1).astype(np.int32)
    available = np.isfinite(keypoints).all(axis=2)
    inside_image = available & (keypoints >= [0, 0]).all(axis=2) & (keypoints < [width, height]).all(axis=2)
    inside_bbox = present[:, None] & (keypoints >= boxes[:, None, :2]).all(axis=2) & (keypoints <= boxes[:, None, 2:]).all(axis=2)
    with h5py.File(path, "w") as handle:
        handle.create_dataset("frame_index", data=np.arange(len(timestamps), dtype=np.int32))
        handle.create_dataset("timestamps", data=timestamps)
        handle.create_dataset("bbox", data=boxes, compression="gzip")
        handle.create_dataset("track_id", data=track_ids, compression="gzip")
        handle.create_dataset("keypoints/raw_xy", data=keypoints, compression="gzip")
        confidence_ds = handle.create_dataset("keypoints/raw_confidence", data=scores, compression="gzip")
        confidence_ds.attrs["meaning"] = "untouched model keypoint_scores; model-specific, not a probability; RTMW values can exceed one"
        if quality_scores is not None:
            dataset = handle.create_dataset("keypoints/quality_confidence", data=quality_scores, compression="gzip")
            dataset.attrs["meaning"] = "model keypoints_visible (RTMW decoder softmax sharpness); heuristic confidence, not physical visibility"
        handle.create_dataset("flags/clipped", data=available & ~inside_image, compression="gzip")
        handle.create_dataset("flags/prediction_missing", data=~available, compression="gzip")
        handle.create_dataset("flags/inside_image", data=inside_image, compression="gzip")
        handle.create_dataset("flags/inside_bbox", data=inside_bbox, compression="gzip")
        occluded = handle.create_dataset("flags/occluded", data=np.zeros_like(inside_image), compression="gzip")
        occluded.attrs["meaning"] = "unknown; RTMW does not emit an occlusion label"
        if quality is not None:
            for name in ("usable", "edge_censored", "low_confidence"):
                handle.create_dataset(f"flags/{name}", data=quality[name], compression="gzip")
            handle.create_dataset("flags/inside_quality_bbox", data=quality["inside_bbox"], compression="gzip")
            handle.create_dataset("flags/occlusion_known", data=np.zeros_like(inside_image), compression="gzip")
            handle.attrs["usable_definition"] = "confidence/image/bbox heuristic; does not confirm physical visibility"
        confidence_ds.attrs["keypoint_names"] = json.dumps(names)
        handle.attrs["coordinate_system"] = "original-video pixels"
        handle.attrs["raw_predictions_untouched"] = True


def normalize_subject_id(value):
    number = re.sub(r"^sub", "", value.strip(), flags=re.IGNORECASE)
    return f"Sub{int(number):03d}"


def normalize_channel_id(value):
    number = re.sub(r"^ch(?:annel)?[\s_-]*", "", value.strip(), flags=re.IGNORECASE)
    return f"ch{int(number)}"


def normalize_task_name(value):
    name = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return TASK_ALIASES.get(name, name)


def expand_values(values):
    return [part.strip() for value in values for part in value.split(",") if part.strip()]


def selected_channels(subject_dir, values):
    values = expand_values(values)
    if any(value.lower() == "all" for value in values):
        if len(values) != 1:
            raise SystemExit("channel ID 'all' cannot be combined with other channels")
        channels = [path.name for path in subject_dir.iterdir() if path.is_dir() and re.fullmatch(r"ch\d+", path.name)]
        return sorted(channels, key=lambda value: int(value[2:]))
    return list(dict.fromkeys(normalize_channel_id(value) for value in values))


def selected_tasks(values):
    values = expand_values(values)
    if any(value.lower() == "all" for value in values):
        if len(values) != 1:
            raise SystemExit("task name 'all' cannot be combined with other tasks")
        return None
    return list(dict.fromkeys(normalize_task_name(value) for value in values))


def channel_videos(channel_dir):
    videos = {}
    for path in channel_dir.iterdir():
        if path.suffix != ".mp4":
            continue
        task = normalize_task_name(path.stem)
        if task not in TASK_ORDER:
            continue
        if task in videos:
            raise SystemExit(f"multiple videos resolve to {channel_dir.name}/{task}")
        videos[task] = path
    return videos


def has_recognized_videos(subject_dir):
    channels = [path for path in subject_dir.iterdir() if path.is_dir() and re.fullmatch(r"ch\d+", path.name)]
    return any(channel_videos(channel) for channel in channels)


def selected_subjects(args):
    skipped = {normalize_subject_id(value) for value in args.skip_subjects}
    values = expand_values(args.subject_id if isinstance(args.subject_id, list) else [args.subject_id])
    if not any(value.lower() == "all" for value in values):
        return [subject for subject in dict.fromkeys(normalize_subject_id(value) for value in values) if subject not in skipped]
    if len(values) != 1:
        raise SystemExit("subject ID 'all' cannot be combined with individual subjects")
    subjects = sorted((path.name for path in args.preprocessed_dir.glob("Sub*") if path.is_dir() and re.fullmatch(r"Sub\d+", path.name)), key=lambda value: int(value[3:]))
    return [subject for subject in subjects if subject not in skipped]


def existing_outputs(output_dir):
    return [output_dir / name for name in OUTPUT_FILES if (output_dir / name).exists()]


def review_clip_hash(path, subject, channel, task):
    if path is None:
        return None
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.DictReader(handle) if (normalize_subject_id(row["subject_id"]), normalize_channel_id(row["channel_id"]), normalize_task_name(row["task_name"])) == (subject, channel, task)]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def clip_current(args):
    if len(existing_outputs(args.output_dir)) != len(OUTPUT_FILES) or (args.output_dir / ".pose_publish.json").exists():
        return False
    doc = json.loads((args.output_dir / "metadata.json").read_text())
    pose = doc["models"]["pose"]
    if doc.get("pipeline_version") != PIPELINE_VERSION or pose["name"] != POSE_NAME:
        return False
    if doc.get("automatic_selection") and doc["automatic_selection"].get("version") != SELECTION_VERSION:
        return False
    if pose.get("flip_test") != args.flip_test or doc["quality"]["threshold"] != args.keypoint_threshold:
        return False
    if doc.get("source_video_stat") != {"size": args.video.stat().st_size, "mtime_ns": args.video.stat().st_mtime_ns}:
        return False
    for key in ("seeds_csv", "tracklets_csv"):
        path = getattr(args, key)
        recorded = doc["review_inputs"].get(key)
        if bool(path) != bool(recorded) or (path and not path.is_file()):
            return False
        if path:
            clip_hash = doc["review_inputs"].get(key + "_clip_sha256")
            if clip_hash is not None:
                if review_clip_hash(path, args.subject, args.channel, args.task) != clip_hash:
                    return False
            elif sha256(path) != doc["review_inputs"].get(key + "_sha256"):
                return False
    track_csv = args.output_dir / ("tracking_cache.csv" if (args.output_dir / "tracking_cache.h5").is_file() else "tracks.csv")
    if (args.output_dir / ".tracking_publish.json").exists() or sha256(track_csv) != doc["review_inputs"].get("tracks_sha256"):
        return False
    return True


def resolve_batch_jobs(args):
    subject = normalize_subject_id(args.subject_id)
    subject_dir = args.preprocessed_dir / subject
    requested_tasks = selected_tasks(args.task_name)
    jobs = []
    for channel in selected_channels(subject_dir, args.channel_id):
        channel_dir = subject_dir / channel
        videos = channel_videos(channel_dir)
        tasks = [task for task in TASK_ORDER if task in videos] if requested_tasks is None else requested_tasks
        if not tasks:
            print(f"SKIP {subject}/{channel}: no recognized videos")
            continue
        for task in tasks:
            job = argparse.Namespace(**vars(args))
            job.video, job.output_dir = videos[task], subject_dir / args.output_name / channel / task
            job.subject, job.channel, job.task = subject, channel, task
            if job.seeds_csv is None:
                for path in [subject_dir / args.output_name / "pose_seeds.csv", subject_dir / "pose_seeds.csv"]:
                    if path.is_file():
                        job.seeds_csv = path
                        break
            if job.tracklets_csv is None:
                path = subject_dir / args.output_name / "pose_tracklets.csv"
                if path.is_file():
                    job.tracklets_csv = path
            jobs.append(job)

    pending, skipped = [], []
    for job in jobs:
        existing = existing_outputs(job.output_dir)
        if existing and (args.resume or not args.overwrite) and clip_current(job):
            skipped.append(job)
        elif existing and not args.overwrite:
            names = ", ".join(path.name for path in existing)
            raise FileExistsError(f"previous or partial outputs exist for {job.channel}/{job.task}: {names}; use --overwrite after checking them")
        else:
            pending.append(job)
    return subject, pending, skipped


def read_seed_csv(path, subject):
    seeds = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        reader.fieldnames = [name.strip() for name in reader.fieldnames or []]
        for row_number, row in enumerate(reader, 2):
            if normalize_subject_id(row["subject_id"]) != subject:
                continue
            if not any((row[name] or "").strip() for name in ("seed_time", "seed_x", "seed_y")):
                continue
            values = tuple(float(row[name]) for name in ("seed_time", "seed_x", "seed_y"))
            if not all(math.isfinite(value) and value >= 0 for value in values):
                raise SystemExit(f"seed values must be finite and non-negative at {path}:{row_number}")
            key = normalize_channel_id(row["channel_id"]), normalize_task_name(row["task_name"])
            if key in seeds:
                raise SystemExit(f"duplicate seed for {key} at {path}:{row_number}")
            seeds[key] = (*values, (row.get("participant_track_ids") or "").strip() or None)
    return seeds


def write_seed_template(path, subject, jobs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject_id", "channel_id", "task_name", "seed_time", "seed_x", "seed_y", "participant_track_ids"])
        for job in jobs:
            writer.writerow([subject, job.channel, job.task, "", "", "", ""])


def attach_seeds(args, subject, jobs):
    if not jobs:
        return
    if len(jobs) > 1 and args.participant_track_ids:
        raise SystemExit("--participant-track-ids can only apply to one clip; put per-clip values in the seed CSV")
    scalar_values = (args.seed_time, args.seed_x, args.seed_y)
    if args.seed_time is not None:
        if len(jobs) != 1:
            raise SystemExit("scalar seed arguments can only be used when one clip is selected")
        jobs[0].seed_time, jobs[0].seed_x, jobs[0].seed_y = scalar_values
        return

    seed_path = args.seeds_csv or jobs[0].seeds_csv
    default_path = args.preprocessed_dir / subject / "pose_seeds.csv"
    if seed_path is None and default_path.is_file():
        seed_path = default_path
    if seed_path is not None and not seed_path.is_file():
        write_seed_template(seed_path, subject, jobs)
        raise SystemExit(f"created seed template: {seed_path}\nfill seed_time, seed_x, and seed_y for each clip, then rerun the command")
    if seed_path is None:
        raise SystemExit(f"provide --seeds-csv or {default_path} with one participant seed per clip")
    seeds = read_seed_csv(seed_path, subject)
    missing = []
    for job in jobs:
        seed = seeds.get((job.channel, job.task))
        if seed is None:
            missing.append(f"{job.channel}/{job.task}")
            continue
        job.seed_time, job.seed_x, job.seed_y, row_track_ids = seed
        job.participant_track_ids = row_track_ids or args.participant_track_ids
        job.seeds_csv = seed_path
    if missing:
        raise SystemExit(f"missing seeds in {seed_path}: {', '.join(missing)}")


def resolve_single_job(args):
    required = {"--video": args.video, "--output-dir": args.output_dir, "--subject": args.subject, "--channel": args.channel, "--task": args.task}
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise SystemExit(f"single-clip mode requires: {', '.join(missing)}")
    args.subject = normalize_subject_id(args.subject)
    existing = existing_outputs(args.output_dir)
    if existing and not args.overwrite:
        raise FileExistsError(f"outputs already exist; use --overwrite: {existing}")
    return args.subject, [args], []


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_argument_group("subject selection")
    selection.add_argument("--subject-id", "--subject_id", nargs="+", help="Subject numbers, such as 003 004, or all")
    selection.add_argument("--skip-subjects", nargs="*", default=[], help="Subjects to skip when selecting all")
    selection.add_argument("--channel-id", "--channel_id", nargs="+", help="Channels such as ch1 ch2, or all")
    selection.add_argument("--task-name", "--task_name", nargs="+", help="Tasks such as tug walking, or all")
    selection.add_argument("--preprocessed-dir", type=Path, default=DEFAULT_PREPROCESSED)
    selection.add_argument("--auto", action="store_true", help="Run tracking, automatic participant selection, export and pose estimation without editing CSVs; reuse valid tracking")
    selection.add_argument("--seeds-csv", type=Path, help="Per-clip participant seeds for a multi-clip run")
    selection.add_argument("--tracklets-csv", type=Path, help="Reviewed participant IDs, frame intervals and seeds, with explicit subject/channel/task")
    selection.add_argument("--reuse-tracks-root", type=Path, help="Existing single-subject video_pose folder; retains its IDs and source tracker settings")
    selection.add_argument("--reuse-existing-tracks", action="store_true", help="Use each selected clip's existing tracks with exported participant intervals")
    selection.add_argument("--output-name", default="video_pose", help="Subject output folder (default: video_pose)")

    single = parser.add_argument_group("single-clip selection")
    single.add_argument("--video", type=Path)
    single.add_argument("--output-dir", type=Path)
    single.add_argument("--subject")
    single.add_argument("--channel")
    single.add_argument("--task")

    parser.add_argument("--seed-time", type=float, help="Clear-frame PTS in seconds; single clip only")
    parser.add_argument("--seed-x", type=float, help="Participant x coordinate; single clip only")
    parser.add_argument("--seed-y", type=float, help="Participant y coordinate; single clip only")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--detector-input", type=int, default=1280)
    parser.add_argument("--detector-batch", type=int, default=2)
    parser.add_argument("--keypoint-threshold", type=float, default=0.30)
    parser.add_argument("--pose-model", choices=["rtmw133"], default="rtmw133", help="RTMW-L WholeBody 133 landmarks")
    parser.add_argument("--pose-backend", choices=["torch", "onnx"], default="torch")
    parser.add_argument("--track-buffer", type=int, default=180, help="Lost-track retention, scaled from 30 fps (180 = about six seconds)")
    parser.add_argument("--proximity-threshold", type=float, default=1.0, help="Maximum IoU distance allowing appearance matching; 1 permits re-entry without box overlap")
    parser.add_argument("--audit-missing-stride", type=int, default=30, help="Re-detect sampled missing-box frames when reusing tracks; zero disables")
    parser.add_argument("--overlay-width", type=int, default=1344)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--flip-test", action="store_true", help="Average pose predictions from the original and flipped crop")
    parser.add_argument("--participant-track-ids", help="Comma-separated, manually reviewed track IDs in priority order")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip completed results matching the model, quality settings, video and review inputs")
    parser.add_argument("--dry-run", action="store_true", help="Resolve and validate clips without processing")
    parser.add_argument("--run-report", type=Path, default=Path(__file__).resolve().parent.parent / "logs" / "pose_run_report.csv", help="Append automatic-run progress and clip failures to this local CSV")
    args = parser.parse_args()
    if Path(args.output_name).name != args.output_name or args.output_name in {".", ".."}:
        parser.error("--output-name must be one folder name")
    if args.auto:
        if not args.subject_id or args.reuse_tracks_root or args.seeds_csv or args.tracklets_csv or args.participant_track_ids or any(value is not None for value in (args.seed_time, args.seed_x, args.seed_y)):
            parser.error("--auto uses subject selection and generates its own seeds and participant intervals")
        args.reuse_existing_tracks, args.overwrite = True, True
    if args.reuse_tracks_root and args.reuse_existing_tracks:
        parser.error("choose --reuse-tracks-root or --reuse-existing-tracks")
    if args.reuse_tracks_root and args.subject_id and (len(args.subject_id) != 1 or args.subject_id[0].lower() == "all"):
        parser.error("cached track assignments apply to one subject per run")
    if args.pose_backend == "onnx" and args.device != "cpu":
        parser.error("the ONNX backend currently supports --device cpu")
    scalar_values = (args.seed_time, args.seed_x, args.seed_y)
    if any(value is not None for value in scalar_values):
        if not all(value is not None for value in scalar_values):
            parser.error("--seed-time, --seed-x, and --seed-y must be supplied together")
        if args.seeds_csv:
            parser.error("use either scalar seed arguments or --seeds-csv")

    batch_values = (args.subject_id, args.channel_id, args.task_name)
    if any(value is not None for value in batch_values):
        if not all(value is not None for value in batch_values):
            parser.error("--subject-id, --channel-id, and --task-name must be supplied together")
        if any(value is not None for value in (args.video, args.output_dir, args.subject, args.channel, args.task)):
            parser.error("subject selection cannot be combined with single-clip selection")
        if (len(args.subject_id) > 1 or args.subject_id[0].strip().lower() == "all") and any(value is not None for value in (args.seed_time, args.seed_x, args.seed_y, args.participant_track_ids)):
            parser.error("all-subject mode requires per-clip values in subject seed CSV files")
    elif args.skip_subjects:
        parser.error("--skip-subjects requires --subject-id")
    return args


def run_job(args, detector, pose_model):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    info = inspect_video(args.video)
    stat = args.video.stat()
    video_stat = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    source_metadata = None
    cache = args.reuse_tracks_root / args.channel / args.task if args.reuse_tracks_root else args.output_dir if args.reuse_existing_tracks else None
    previous = json.loads((args.output_dir / "qc.json").read_text()) if (args.output_dir / "qc.json").is_file() else None
    outputs = {name: pending_path(args.output_dir, name) for name in OUTPUT_FILES + ["detections.h5", "detection_audit.h5"]}
    if cache is not None:
        if cache.resolve() == args.output_dir.resolve() and not args.overwrite:
            raise SystemExit("Replacing cached results in video_pose requires --overwrite")
        timestamps, tracks = read_cached_tracks(cache)
        prepared = (cache / "tracking_cache.h5").is_file()
        source_metadata = json.loads((cache / ("tracking_cache.json" if prepared else "metadata.json")).read_text())
        previous = json.loads((cache / "qc.json").read_text()) if (cache / "qc.json").is_file() else None
        if not same_source_video(source_metadata["source_video"], args.video):
            raise SystemExit("Cached tracks belong to a different source video")
        if source_metadata.get("source_video_stat") and source_metadata["source_video_stat"] != video_stat:
            raise SystemExit("Source video changed since tracking; prepare and review fresh tracks")
        track_seconds = 0.0
        print(f"[{args.subject}/{args.channel}/{args.task}] loaded existing tracks; applying participant intervals", flush=True)
    else:
        tracker = init_tracker(args.device, info.average_rate, args.track_buffer, args.proximity_threshold)
        print(f"[{args.subject}/{args.channel}/{args.task}] detecting and tracking", flush=True)
        if args.tracklets_csv:
            raise SystemExit("Reviewed tracklet IDs require cached tracking; use --reuse-existing-tracks")
        timestamps, tracks, track_seconds = track_people(args.video, detector, tracker, args.detector_batch, outputs["detections.h5"])
    tracklet_rows = read_tracklet_rows(args.tracklets_csv, args.subject, args.channel, args.task)
    automated = any(row.get("review_status") == "automatically_selected" for row in tracklet_rows)
    expected_id = int(args.participant_track_ids.split(",")[0]) if automated and args.participant_track_ids else None
    track_id, seed_frame, selection_method, actual_seed_time = select_track(timestamps, tracks, args.seed_time, args.seed_x, args.seed_y, expected_track_id=expected_id)
    track_priority = [int(value) for value in args.participant_track_ids.split(",")] if args.participant_track_ids else [track_id]
    if track_id not in track_priority:
        raise SystemExit(f"Seed-selected track {track_id} is absent from --participant-track-ids")
    if cache is not None and not tracklet_rows:
        raise SystemExit(f"Missing reviewed tracklet assignments for {args.subject}/{args.channel}/{args.task}")
    if any(row.get("review_status") != "automatically_selected" and not row.get("review_status", "").startswith(("reviewed", "representative_frames_reviewed")) for row in tracklet_rows):
        raise SystemExit("Participant intervals must be exported by automatic selection or manual review")
    automatic_selection = None
    if cache is not None:
        track_hash = sha256(cache / ("tracking_cache.csv" if prepared else "tracks.csv"))
        if any(row.get("tracks_sha256") and row["tracks_sha256"] != track_hash for row in tracklet_rows):
            raise SystemExit("Reviewed IDs belong to different tracking; regenerate and review the tracklet inputs")
        if automated:
            automatic_selection = json.loads((args.output_dir / "automatic_selection.json").read_text())
            if automatic_selection.get("version") != SELECTION_VERSION or automatic_selection.get("tracks_sha256") != track_hash or any(not row.get("tracks_sha256") for row in tracklet_rows):
                raise SystemExit("Automatic selection belongs to different tracking or an older algorithm; rerun --auto")
    if tracklet_rows:
        boxes, source_track_ids, tracklet_edits = assign_tracklets(tracks, timestamps, tracklet_rows, select_track)
        track_priority = list(dict.fromkeys(int(row["track_id"]) for row in tracklet_rows))
        if track_id not in track_priority:
            raise SystemExit("Initial seed does not belong to the reviewed participant tracklets")
    else:
        boxes, source_track_ids = selected_boxes(tracks, track_priority)
        tracklet_edits = []
    if automated:
        selection_method = "automatic_osnet_same_camera_intervals"
    print(f"[{args.subject}/{args.channel}/{args.task}] selected track {track_id} at frame {seed_frame}; estimating pose", flush=True)
    overlay_temp = outputs["overlay.mp4"]
    audit_detector = detector if cache is not None else None
    audit_path = outputs["detection_audit.h5"] if cache is not None else None
    keypoints, scores, quality_scores, pose_seconds = pose_arrays(args.video, boxes, pose_model, info.width, info.height, info.average_rate, overlay_temp, source_track_ids, args.keypoint_threshold, args.overlay_width, timestamps, audit_detector, audit_path, args.audit_missing_stride)
    names = [pose_model.dataset_meta["keypoint_id2name"][i] for i in range(pose_model.dataset_meta["num_keypoints"])]
    flags = quality_flags(keypoints, quality_scores, boxes, info.width, info.height, names, args.keypoint_threshold)

    write_h5(outputs["pose_raw.h5"], timestamps, boxes, source_track_ids, keypoints, scores, info.width, info.height, names, flags, quality_scores)
    interpolated = write_clean_pose(outputs["pose_clean.h5"], keypoints, timestamps, source_track_ids, flags, names)
    if cache is not None:
        outputs["tracks.csv"].write_bytes((cache / ("tracking_cache.csv" if prepared else "tracks.csv")).read_bytes())
    else:
        write_tracks_csv(outputs["tracks.csv"], timestamps, tracks)
    with outputs["track_edits.csv"].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["action", "track_id", "start_frame", "end_frame", "seed_requested_time", "seed_frame", "seed_actual_time", "seed_x", "seed_y", "selection_method", "review_status", "notes"])
        writer.writeheader()
        seed_edit = {"action": "select_participant", "track_id": track_id, "seed_requested_time": args.seed_time, "seed_frame": seed_frame, "seed_actual_time": f"{actual_seed_time:.9f}"}
        seed_edit.update(seed_x=args.seed_x, seed_y=args.seed_y, selection_method=selection_method, review_status="automatically_selected" if automated else "pending_overlay_review")
        writer.writerow(seed_edit)
        for edit in tracklet_edits:
            row = {key: edit[key] for key in ("track_id", "start_frame", "end_frame", "seed_frame", "seed_actual_time", "seed_x", "seed_y", "selection_method")}
            row.update({"action": "assign_tracklet", "seed_requested_time": edit["seed_time"], "review_status": edit.get("review_status", "pending_overlay_review"), "notes": edit.get("notes", "")})
            writer.writerow(row)
        for reconnected_id in track_priority:
            if reconnected_id == track_id:
                continue
            writer.writerow({"action": "reconnect_tracklet", "track_id": reconnected_id, "selection_method": "automatic_appearance_assignment" if automated else "manual_confirmed_priority", "review_status": "automatically_selected" if automated else "pending_overlay_review", "notes": f"priority order: {track_priority}"})

    qc = create_qc(timestamps, boxes, quality_scores, names, args.keypoint_threshold, track_seconds, pose_seconds, flags, tracks)
    if automated:
        qc.update(review_status="automatic_quality_checks_complete", participant_selection="automatic; not manually reviewed", automatic_selection_uncertain_frames=automatic_selection["uncertain_frames"])
    qc["interpolated_joint_fraction"] = float(interpolated.mean())
    qc["confidence_source"] = "keypoints/quality_confidence; model decoder confidence, not physical visibility"
    if previous is not None:
        qc["previous_participant_track_missing_fraction"] = previous.get("previous_participant_track_missing_fraction", previous["participant_track_missing_fraction"])
    if cache is not None:
        qc["source_pose_directory"] = str(cache.resolve())
    qc["source_timestamps_sha256"] = hashlib.sha256(timestamps.tobytes()).hexdigest()
    outputs["qc.json"].write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    metadata_doc = {"pipeline_version": PIPELINE_VERSION, "subject": args.subject, "task": args.task, "channel": args.channel}
    metadata_doc.update({"source_video": str(args.video.resolve()), "source_video_stat": video_stat, "processed_at_utc": datetime.now(timezone.utc).isoformat()})
    metadata_doc["video"] = {"decoded_frames": int(len(timestamps)), "width": info.width, "height": info.height, "average_frame_rate": info.average_rate, "time_base": info.time_base}
    metadata_doc["video"].update({"timestamps": "decoded presentation timestamps", "crop_xyxy": [0, 0, info.width, info.height]})
    models = {}
    if source_metadata:
        models = {name: source_metadata["models"][name] for name in ("detector", "tracker")}
    else:
        models["detector"] = {"name": DETECTOR_NAME, "input_size": [args.detector_input] * 2, "checkpoint": str(DETECTOR_CHECKPOINT), "sha256": sha256(DETECTOR_CHECKPOINT)}
        models["tracker"] = {"name": "BoT-SORT", "appearance_reid": REID_NAME, "reid_checkpoint": str(REID_CHECKPOINT), "reid_sha256": sha256(REID_CHECKPOINT), "camera_motion_compensation": False}
        models["tracker"].update({"track_high_threshold": 0.30, "track_low_threshold": 0.10, "new_track_threshold": 0.30, "track_buffer": args.track_buffer})
        models["tracker"].update({"match_threshold": 0.80, "proximity_threshold": args.proximity_threshold, "appearance_threshold": 0.25})
    models["pose"] = {"name": POSE_NAME, "landmarks": len(names), "input_size": list(pose_model.head.input_size), "input_size_order": "width,height"}
    models["pose"].update({"checkpoint": str(POSE_CHECKPOINT), "sha256": sha256(POSE_CHECKPOINT), "raw_confidence_threshold_applied": False, "flip_test": args.flip_test})
    metadata_doc["models"] = models
    metadata_doc["participant_selection"] = {"seed_track_id": track_id, "source_track_priority": track_priority, "seed_requested_time": args.seed_time, "seed_frame": seed_frame, "seed_actual_time": actual_seed_time}
    metadata_doc["participant_selection"].update({"seed_xy": [args.seed_x, args.seed_y], "method": selection_method, "review_status": "not_manually_reviewed" if automated else "pending_overlay_review"})
    if automated:
        metadata_doc["automatic_selection"] = automatic_selection
    metadata_doc["software"] = {name: metadata.version(name) for name in ["torch", "torchvision", "mmcv", "mmengine", "mmdet", "mmpose", "boxmot", "opencv-python", "av", "h5py", "numpy"]}
    metadata_doc["runtime"] = {"python": sys.version, "platform": platform.platform(), "device": args.device, "cpu_threads": args.cpu_threads, "pose_backend": args.pose_backend}
    metadata_doc["runtime"]["gpu"] = torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else None
    if args.device == "mps":
        metadata_doc["runtime"]["gpu"] = "Apple GPU (MPS)"
    metadata_doc["runtime"]["onnx_model_sha256"] = sha256(pose_model.onnx_path) if hasattr(pose_model, "onnx_path") else None
    metadata_doc["tracking_source"] = {"mode": "reused_automatic_tracklets" if automated else "reused_reviewed_tracklets" if source_metadata else "fresh_detection_and_tracking", "directory": str(cache.resolve()) if source_metadata else None}
    metadata_doc["missing_box_audit_detector"] = {"input_size": [args.detector_input] * 2, "checkpoint_sha256": sha256(DETECTOR_CHECKPOINT), "stride_frames": args.audit_missing_stride} if cache is not None else None
    metadata_doc["quality"] = {"threshold": args.keypoint_threshold, "confidence_source": "keypoints_visible decoder output", "actual_occlusion": "unknown", "joint_groups": joint_groups(names)}
    metadata_doc["quality"].update({"max_interpolation_gap_seconds": 0.12, "smoothing_cutoff_hz": 5.0, "edge_margin_pixels_xy": [max(4, .01 * info.width), max(4, .02 * info.height)], "top_box_margin_pixels": max(4, .005 * info.height)})
    metadata_doc["quality"]["smoothing_time_grid"] = "uniform resampling within continuous identity segments; output at original timestamps"
    metadata_doc["review_inputs"] = {"tracks_sha256": sha256(outputs["tracks.csv"])}
    for key in ("seeds_csv", "tracklets_csv"):
        path = getattr(args, key)
        metadata_doc["review_inputs"][key] = str(path) if path else None
        metadata_doc["review_inputs"][key + "_sha256"] = sha256(path) if path else None
        metadata_doc["review_inputs"][key + "_clip_sha256"] = review_clip_hash(path, args.subject, args.channel, args.task)
    outputs["metadata.json"].write_text(json.dumps(metadata_doc, indent=2) + "\n", encoding="utf-8")
    with h5py.File(outputs["pose_clean.h5"]) as handle:
        if not np.array_equal(np.isfinite(handle["keypoints/clean_xy"][:]).all(axis=2), flags["usable"] | interpolated):
            raise RuntimeError("Cleaned coordinates disagree with usability/interpolation flags")
    cap = cv2.VideoCapture(str(overlay_temp))
    overlay_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if overlay_frames != len(timestamps) or np.any(flags["usable"] & flags["edge_censored"]):
        raise RuntimeError("Pose output validation failed; existing results were preserved")
    published = OUTPUT_FILES + ["detection_audit.h5" if cache is not None else "detections.h5"]
    if cache is not None and prepared and (cache / "tracking_detections.h5").is_file():
        outputs["detections.h5"].write_bytes((cache / "tracking_detections.h5").read_bytes())
        published.append("detections.h5")
    publish_outputs(args.output_dir, published)
    if cache is None:
        (args.output_dir / "detection_audit.h5").unlink(missing_ok=True)
    print(f"[{args.subject}/{args.channel}/{args.task}] done: {len(timestamps)} frames, {qc['processing_frames_per_second']:.2f} fps -> {args.output_dir}", flush=True)


def main():
    args = parse_args()
    torch.set_num_threads(args.cpu_threads)
    cv2.setNumThreads(1)
    jobs, skipped = [], []
    if args.subject_id:
        all_subjects = any(value.lower() == "all" for value in expand_values(args.subject_id))
        for subject in selected_subjects(args):
            subject_dir = args.preprocessed_dir / subject
            if all_subjects and not has_recognized_videos(subject_dir):
                print(f"SKIP {subject}: no recognized videos")
                continue
            subject_args = argparse.Namespace(**vars(args))
            subject_args.subject_id = subject
            subject, subject_jobs, subject_skipped = resolve_batch_jobs(subject_args)
            if not args.auto:
                attach_seeds(subject_args, subject, subject_jobs)
                for job in subject_jobs:
                    if (job.reuse_existing_tracks or job.reuse_tracks_root) and not read_tracklet_rows(job.tracklets_csv, job.subject, job.channel, job.task):
                        raise SystemExit(f"Missing reviewed tracklets for {job.subject}/{job.channel}/{job.task}; export them with prepare_pose_review.py")
            jobs.extend(subject_jobs)
            skipped.extend(subject_skipped)
    else:
        subject, jobs, skipped = resolve_single_job(args)
        attach_seeds(args, subject, jobs)
    if args.auto:
        jobs.sort(key=lambda job: (int(job.subject[3:]), int(job.channel[2:]), REFERENCE_TASKS.index(job.task)))

    for job in skipped:
        print(f"[{job.subject}/{job.channel}/{job.task}] skipped: complete outputs already exist")
    print(f"{len(jobs)} clip(s) to process, {len(skipped)} skipped")
    if args.auto:
        print("Automatic mode: track missing clips, select participant intervals, export and estimate pose; no CSV editing", flush=True)
    for job in jobs:
        print(f"  {job.subject}/{job.channel}/{job.task}: {job.video} -> {job.output_dir}")
    if args.dry_run or not jobs:
        return

    detector_config = package_config("mmdet", "configs/rtmdet/rtmdet_m_8xb32-300e_coco.py")
    pose_config = package_config("mmpose", POSE_CONFIG)
    print(f"loading detector and pose models once on {args.device}", flush=True)
    detector = init_detector_model(detector_config, args.device, args.detector_input) if not (args.reuse_tracks_root or args.reuse_existing_tracks) or args.audit_missing_stride else None
    register_mmpose_modules()
    pose_model = init_pose_model(str(pose_config), str(POSE_CHECKPOINT), device=args.device)
    pose_model.test_cfg["flip_test"] = args.flip_test
    if args.pose_backend == "onnx":
        enable_onnx(pose_model, POSE_CHECKPOINT.with_suffix(".onnx"), args.cpu_threads)
    if args.auto:
        from prepare_pose_review import automatic_prepare, write_run_status
    models, references, failed = {"detector": detector}, {}, []
    for index, job in enumerate(jobs, 1):
        print(f"batch clip {index}/{len(jobs)}: {job.subject}/{job.channel}/{job.task}", flush=True)
        if not args.auto:
            run_job(job, detector, pose_model)
            continue
        write_run_status(args.run_report, job, "preparing")
        try:
            automatic_prepare(job, models, references)
            write_run_status(args.run_report, job, "estimating_pose")
            run_job(job, models["detector"], pose_model)
        except KeyboardInterrupt:
            write_run_status(args.run_report, job, "interrupted")
            raise
        except (Exception, SystemExit) as error:
            write_run_status(args.run_report, job, "failed", f"{type(error).__name__}: {error}")
            traceback.print_exc()
            failed.append(f"{job.subject}/{job.channel}/{job.task}")
            continue
        write_run_status(args.run_report, job, "completed")
    if args.auto:
        print(f"Automatic run finished: {len(jobs) - len(failed)} completed, {len(skipped)} skipped, {len(failed)} failed. Report: {args.run_report}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
