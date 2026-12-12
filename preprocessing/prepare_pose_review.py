#!/usr/bin/env python3
"""Prepare and export participant selections with --auto, or make manual review sheets."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import traceback

import cv2
import h5py
import numpy as np
import torch
from boxmot.appearance.reid_multibackend import ReIDDetectMultiBackend
from PIL import Image, ImageDraw

from pose_quality import read_cached_tracks
from pose_outputs import pending_path, publish_outputs, same_source_video
from pose_selection import REFERENCE_TASKS, appearance_samples, participant_intervals, participant_reference
from run_pose_pipeline import DEFAULT_PREPROCESSED, DETECTOR_CHECKPOINT, REID_CHECKPOINT, channel_videos, clip_current, has_recognized_videos, init_detector_model, init_tracker, inspect_video, package_config, selected_channels, selected_subjects, selected_tasks, select_track, sha256, track_people, write_tracks_csv


SEED_FIELDS = ["subject_id", "channel_id", "task_name", "seed_time", "seed_x", "seed_y", "participant_track_ids"]
TRACKLET_FIELDS = ["subject_id", "channel_id", "task_name", "track_id", "start_frame", "end_frame", "seed_time", "seed_x", "seed_y", "review_status", "notes", "tracks_sha256"]
DEFAULT_RUN_REPORT = Path(__file__).resolve().parent.parent / "logs" / "pose_run_report.csv"


def write_csv(path, rows, fields):
    with pending_path(path.parent, path.name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending_path(path.parent, path.name).replace(path)


def candidate_data(tracks):
    by_id = {}
    for frame, items in enumerate(tracks):
        for item in items:
            by_id.setdefault(int(item[4]), []).append((frame, item))
    return by_id


def prepare_clip(folder, video, overwrite=False):
    timestamps, tracks = read_cached_tracks(folder)
    source_csv = folder / ("tracking_cache.csv" if (folder / "tracking_cache.h5").exists() else "tracks.csv")
    digest = sha256(source_csv)
    by_id = candidate_data(tracks)
    review_path = folder / "tracklet_review.csv"
    if review_path.exists() and not overwrite:
        print(f"KEEP {review_path}; use --overwrite-review to rebuild", flush=True)
        return
    candidates, images = [], {}
    cap = cv2.VideoCapture(str(video))
    for track_id, items in sorted(by_id.items()):
        frames = [items[round(f * (len(items) - 1))][0] for f in [.15, .5, .85]]
        candidates.append(dict(include="", priority=track_id, track_id=track_id, frames=len(items), start_frame=items[0][0], end_frame=items[-1][0],
                               start_time=f"{timestamps[items[0][0]]:.3f}", end_time=f"{timestamps[items[-1][0]]:.3f}",
                               sample_frames=" ".join(map(str, frames)), tracks_sha256=digest))
        crops = []
        for frame in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot read {video}, frame {frame}")
            box = next(item for item in tracks[frame] if int(item[4]) == track_id)[:4]
            x1, y1, x2, y2 = np.rint(box).astype(int)
            crop = image[max(0, y1 - 12):min(image.shape[0], y2 + 12), max(0, x1 - 12):min(image.shape[1], x2 + 12)]
            thumbnail = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            thumbnail.thumbnail((150, 210))
            crops.append(thumbnail)
        images[track_id] = crops
    cap.release()
    if not candidates:
        raise RuntimeError(f"No tracked people available in {folder}; run --track")
    write_csv(review_path, candidates, list(candidates[0]))
    for page in range((len(candidates) + 17) // 18):
        page_rows = candidates[page * 18:(page + 1) * 18]
        canvas = Image.new("RGB", (3 * 480, ((len(page_rows) + 2) // 3) * 250), "white")
        draw = ImageDraw.Draw(canvas)
        for index, row in enumerate(page_rows):
            x, y = (index % 3) * 480, (index // 3) * 250
            draw.text((x + 5, y + 5), f"ID {row['track_id']} | {row['frames']} frames | {row['start_time']}-{row['end_time']}s", fill="black")
            for column, crop in enumerate(images[row["track_id"]]):
                canvas.paste(crop, (x + column * 160 + 4, y + 28))
        canvas.save(folder / f"track_candidates_{page + 1:02d}.jpg", quality=90)
    print(f"REVIEW {folder}: {len(candidates)} IDs; set include=1 only for the participant", flush=True)


def export_clip(folder, subject, channel, task, selection=None):
    if selection is None:
        with (folder / "tracklet_review.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        source_csv = folder / ("tracking_cache.csv" if (folder / "tracking_cache.h5").exists() else "tracks.csv")
        digest = sha256(source_csv)
        if any(row["tracks_sha256"] != digest for row in rows):
            raise RuntimeError(f"Tracking changed since review: {folder}; rebuild its candidates")
        selected = sorted([row for row in rows if row["include"].strip() == "1"], key=lambda row: (int(row["priority"]), int(row["track_id"])))
        if not selected:
            raise RuntimeError(f"No participant selected in {folder / 'tracklet_review.csv'}")
        timestamps, tracks = read_cached_tracks(folder)
        priority = [int(row["track_id"]) for row in selected]
        chosen = np.full(len(tracks), -1, dtype=int)
        for frame, items in enumerate(tracks):
            available = {int(item[4]) for item in items}
            chosen[frame] = next((track_id for track_id in priority if track_id in available), -1)
    else:
        timestamps, tracks, chosen, digest = selection
    if not np.any(chosen >= 0):
        raise RuntimeError(f"No confident participant intervals in {folder}; see automatic_selection.json")
    boundaries = np.r_[0, np.flatnonzero(chosen[1:] != chosen[:-1]) + 1, len(chosen)]
    assignments = []
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        track_id = int(chosen[start])
        if track_id < 0:
            continue
        midpoint = (int(start) + int(stop) - 1) // 2
        box = next(item[:4] for item in tracks[midpoint] if int(item[4]) == track_id)
        x, y = (box[:2] + box[2:]) / 2
        status = "automatically_selected" if selection is not None else "reviewed_selected"
        notes = "OSNet same-camera appearance selection; uncertain frames omitted; no manual review" if selection is not None else "Participant IDs selected in tracklet_review.csv; full pose overlay review pending"
        assignments.append(dict(subject_id=subject, channel_id=channel, task_name=task, track_id=track_id, start_frame=int(start), end_frame=int(stop - 1), seed_time=float(timestamps[midpoint]), seed_x=float(x), seed_y=float(y), review_status=status, notes=notes, tracks_sha256=digest))
    seed = max(assignments, key=lambda row: row["end_frame"] - row["start_frame"])
    point = select_track(timestamps, tracks, seed["seed_time"], seed["seed_x"], seed["seed_y"], expected_track_id=seed["track_id"] if selection is not None else None)
    if point[0] != seed["track_id"]:
        raise RuntimeError(f"Seed overlaps another track in {folder}; inspect priorities")
    return {name: seed[name] for name in SEED_FIELDS[:-1]} | {"participant_track_ids": str(seed["track_id"]) if selection is not None else ""}, assignments


def merge_rows(path, rows, fields, keys):
    previous = []
    if path.is_file():
        with path.open(newline="") as handle:
            previous = list(csv.DictReader(handle))
    updated = {tuple(str(row[key]) for key in keys) for row in rows}
    kept = [row for row in previous if tuple(row[key] for key in keys) not in updated]
    write_csv(path, [{name: row.get(name, "") for name in fields} for row in kept + rows], fields)


def make_tracking_cache(folder, video, detector, args):
    info = inspect_video(video)
    tracker = init_tracker(args.device, info.average_rate, args.track_buffer, args.proximity_threshold)
    names = ["tracking_detections.h5", "tracking_cache.h5", "tracking_cache.csv", "tracking_cache.json"]
    outputs = {name: pending_path(folder, name) for name in names}
    timestamps, tracks, seconds = track_people(video, detector, tracker, args.detector_batch, outputs["tracking_detections.h5"])
    with h5py.File(outputs["tracking_cache.h5"], "w") as handle:
        handle.create_dataset("timestamps", data=timestamps)
    write_tracks_csv(outputs["tracking_cache.csv"], timestamps, tracks)
    models = {"detector": {"name": "RTMDet-m COCO", "input_size": [args.detector_input] * 2, "sha256": sha256(DETECTOR_CHECKPOINT)}}
    models["tracker"] = dict(name="BoT-SORT", track_buffer=args.track_buffer, proximity_threshold=args.proximity_threshold, frame_rate=info.average_rate, appearance_reid="OSNet x0.25 MSMT17", reid_sha256=sha256(REID_CHECKPOINT), track_high_threshold=.30, track_low_threshold=.10, new_track_threshold=.30, match_threshold=.80, appearance_threshold=.25, camera_motion_compensation=False)
    stat = {"size": video.stat().st_size, "mtime_ns": video.stat().st_mtime_ns}
    doc = dict(source_video=str(video.resolve()), decoded_frames=len(timestamps), tracking_seconds=seconds, tracks_sha256=sha256(outputs["tracking_cache.csv"]), source_video_stat=stat, models=models)
    outputs["tracking_cache.json"].write_text(json.dumps(doc, indent=2) + "\n")
    publish_outputs(folder, names, "tracking_cache.json", ".tracking_publish.json")


def tracking_cache_current(folder, video):
    names = ["tracking_cache.h5", "tracking_cache.csv", "tracking_cache.json"] if (folder / "tracking_cache.h5").is_file() else ["pose_raw.h5", "tracks.csv", "metadata.json"]
    if (folder / ".tracking_publish.json").exists() or (names[0] == "pose_raw.h5" and (folder / ".pose_publish.json").exists()) or any(not (folder / name).is_file() for name in names):
        return False
    meta = json.loads((folder / names[-1]).read_text())
    stat = {"size": video.stat().st_size, "mtime_ns": video.stat().st_mtime_ns}
    if not same_source_video(meta.get("source_video", ""), video):
        return False
    if meta.get("tracks_sha256") and meta["tracks_sha256"] != sha256(folder / names[1]):
        return False
    if meta.get("source_video_stat"):
        return meta["source_video_stat"] == stat
    metadata_path = folder / "metadata.json"
    if meta.get("origin") == "tracking_preserved_before_legacy_pose_removal" and meta.get("tracks_sha256") and metadata_path.is_file():
        original = json.loads(metadata_path.read_text())
        return same_source_video(original.get("source_video", ""), video) and original.get("source_video_stat") == stat
    return False


def ensure_tracking(folder, video, args, models, force=False):
    folder.mkdir(parents=True, exist_ok=True)
    if not force and tracking_cache_current(folder, video):
        print(f"KEEP tracking cache: {folder}", flush=True)
        return
    if models.get("detector") is None:
        models["detector"] = init_detector_model(package_config("mmdet", "configs/rtmdet/rtmdet_m_8xb32-300e_coco.py"), args.device, args.detector_input)
    print(f"TRACK {video}", flush=True)
    make_tracking_cache(folder, video, models["detector"], args)


def automatic_prepare(job, models, references, force_tracking=False):
    ensure_tracking(job.output_dir, job.video, job, models, force_tracking)
    if models.get("appearance") is None:
        model = ReIDDetectMultiBackend(REID_CHECKPOINT, device=torch.device(job.device), fp16=job.device.startswith("cuda"))
        model.weights_sha256 = sha256(REID_CHECKPOINT)
        models["appearance"] = model
    base = job.output_dir.parent.parent
    key = job.subject, job.channel
    if key not in references:
        videos = channel_videos(job.video.parent)
        path = base / "pose_tracklets.csv"
        rows = []
        if path.is_file():
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
        reviewed = {}
        for task, video in videos.items():
            task_rows = [row for row in rows if (row["subject_id"], row["channel_id"], row["task_name"]) == (job.subject, job.channel, task) and row.get("review_status", "").startswith(("reviewed", "representative_frames_reviewed"))]
            folder = base / job.channel / task
            if task_rows and tracking_cache_current(folder, video):
                digest = sha256(folder / ("tracking_cache.csv" if (folder / "tracking_cache.h5").is_file() else "tracks.csv"))
                task_rows = [row for row in task_rows if row.get("tracks_sha256") == digest]
            else:
                task_rows = []
            reviewed[task] = task_rows
        tasks = sorted(videos, key=lambda task: (not bool(reviewed[task]), REFERENCE_TASKS.index(task)))
        for task in tasks:
            folder, video = base / job.channel / task, videos[task]
            try:
                ensure_tracking(folder, video, job, models)
                timestamps, tracks = read_cached_tracks(folder)
                digest = sha256(folder / ("tracking_cache.csv" if (folder / "tracking_cache.h5").is_file() else "tracks.csv"))
                valid_rows = [row for row in reviewed[task] if row.get("tracks_sha256") == digest]
                samples = appearance_samples(folder, video, timestamps, tracks, models["appearance"], digest)
                info = inspect_video(video)
                reference = participant_reference(samples, tracks, info.width, info.height, valid_rows)
            except (Exception, SystemExit) as error:
                print(f"REFERENCE SKIP {job.subject}/{job.channel}/{task}: {error}", flush=True)
                continue
            reference["details"].update(task=task, tracks_sha256=digest, source_video=str(video.resolve()))
            references[key] = reference
            break
        if key not in references:
            raise RuntimeError(f"No usable same-camera participant reference for {job.subject}/{job.channel}")
    timestamps, tracks = read_cached_tracks(job.output_dir)
    digest = sha256(job.output_dir / ("tracking_cache.csv" if (job.output_dir / "tracking_cache.h5").is_file() else "tracks.csv"))
    samples = appearance_samples(job.output_dir, job.video, timestamps, tracks, models["appearance"], digest)
    chosen, report = participant_intervals(timestamps, tracks, samples, references[key])
    report.update(tracks_sha256=digest, reid_sha256=models["appearance"].weights_sha256, source_video=str(job.video.resolve()), status="selected" if np.any(chosen >= 0) else "no_confident_participant")
    report_path = job.output_dir / "automatic_selection.json"
    pending_path(job.output_dir, report_path.name).write_text(json.dumps(report, indent=2) + "\n")
    pending_path(job.output_dir, report_path.name).replace(report_path)
    candidates = []
    for row in report["candidates"]:
        track_id = row["track_id"]
        frames = [frame for frame, items in enumerate(tracks) if np.any(items[:, 4] == track_id)]
        candidates.append(dict(include=int(np.any(chosen == track_id)), priority=track_id, track_id=track_id, frames=len(frames), start_frame=frames[0], end_frame=frames[-1], sample_frames=" ".join(map(str, samples["frames"][samples["track_ids"] == track_id])), tracks_sha256=digest, selection_method="automatic_osnet", selected_frames=int(np.sum(chosen == track_id))))
    write_csv(job.output_dir / "tracklet_review.csv", candidates, list(candidates[0]))
    seed, intervals = export_clip(job.output_dir, job.subject, job.channel, job.task, (timestamps, tracks, chosen, digest))
    job.seeds_csv, job.tracklets_csv = base / "pose_seeds.csv", base / "pose_tracklets.csv"
    merge_rows(job.seeds_csv, [seed], SEED_FIELDS, ["subject_id", "channel_id", "task_name"])
    merge_rows(job.tracklets_csv, intervals, TRACKLET_FIELDS, ["subject_id", "channel_id", "task_name"])
    job.seed_time, job.seed_x, job.seed_y = (seed[name] for name in ["seed_time", "seed_x", "seed_y"])
    job.participant_track_ids = seed["participant_track_ids"]
    print(f"AUTO {job.subject}/{job.channel}/{job.task}: {report['selected_frames']}/{len(tracks)} frames, {len(intervals)} participant intervals; exported", flush=True)


def write_run_status(path, job, status, error=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["time_utc", "subject_id", "channel_id", "task_name", "status", "error"]
    header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if header:
            writer.writeheader()
        writer.writerow(dict(time_utc=datetime.now(timezone.utc).isoformat(), subject_id=job.subject, channel_id=job.channel, task_name=job.task, status=status, error=error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject-id", nargs="+", required=True)
    parser.add_argument("--skip-subjects", nargs="*", default=[])
    parser.add_argument("--channel-id", nargs="+", default=["all"])
    parser.add_argument("--task-name", nargs="+", default=["all"])
    parser.add_argument("--preprocessed-dir", type=Path, default=DEFAULT_PREPROCESSED)
    parser.add_argument("--auto", action="store_true", help="Track missing clips, automatically select participant intervals and export seeds; no CSV editing")
    parser.add_argument("--run-report", type=Path, default=DEFAULT_RUN_REPORT, help="Append per-clip progress and errors to this local CSV")
    parser.add_argument("--track", action="store_true", help="Generate fresh tuned tracks before review; original pose results remain untouched")
    parser.add_argument("--export", action="store_true", help="Export seeds and exclusive participant intervals after editing include in the review CSVs")
    parser.add_argument("--overwrite-review", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip clips with current RTMW-133 results and unchanged review inputs/video")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--detector-input", type=int, default=1280)
    parser.add_argument("--detector-batch", type=int, default=2)
    parser.add_argument("--track-buffer", type=int, default=180)
    parser.add_argument("--proximity-threshold", type=float, default=1.0)
    args = parser.parse_args()
    if args.track and args.export and not args.auto:
        parser.error("--track changes IDs; review them before a separate --export invocation")
    torch.set_num_threads(args.cpu_threads)
    cv2.setNumThreads(1)
    models, references, failed = {}, {}, []
    for subject in selected_subjects(args):
        subject_dir = args.preprocessed_dir / subject
        if not has_recognized_videos(subject_dir):
            print(f"SKIP {subject}: no recognized videos", flush=True)
            continue
        seeds, assignments = [], []
        for channel in selected_channels(subject_dir, args.channel_id):
            videos = channel_videos(subject_dir / channel)
            tasks = selected_tasks(args.task_name)
            for task in tasks if tasks is not None else videos:
                folder = subject_dir / "video_pose" / channel / task
                base = subject_dir / "video_pose"
                current = argparse.Namespace(output_dir=folder, pose_model="rtmw133", flip_test=False, keypoint_threshold=.30, video=videos[task],
                                             subject=subject, channel=channel, task=task,
                                             seeds_csv=base / "pose_seeds.csv" if (base / "pose_seeds.csv").is_file() else None,
                                             tracklets_csv=base / "pose_tracklets.csv" if (base / "pose_tracklets.csv").is_file() else None)
                if args.resume and clip_current(current):
                    print(f"SKIP {subject}/{channel}/{task}: current RTMW-133 outputs", flush=True)
                    continue
                folder.mkdir(parents=True, exist_ok=True)
                if args.auto:
                    job = argparse.Namespace(**(vars(args) | vars(current)))
                    write_run_status(args.run_report, job, "preparing")
                    try:
                        automatic_prepare(job, models, references, args.track and not args.resume)
                    except KeyboardInterrupt:
                        write_run_status(args.run_report, job, "interrupted")
                        raise
                    except (Exception, SystemExit) as error:
                        write_run_status(args.run_report, job, "failed", f"{type(error).__name__}: {error}")
                        traceback.print_exc()
                        failed.append(f"{subject}/{channel}/{task}")
                        continue
                    write_run_status(args.run_report, job, "prepared")
                    continue
                reused_tracking = args.track and args.resume and tracking_cache_current(folder, videos[task])
                if args.track and not reused_tracking:
                    ensure_tracking(folder, videos[task], args, models, force=True)
                elif reused_tracking:
                    print(f"KEEP tracking cache for {subject}/{channel}/{task}", flush=True)
                if args.export:
                    seed, intervals = export_clip(folder, subject, channel, task)
                    seeds.append(seed)
                    assignments.extend(intervals)
                else:
                    prepare_clip(folder, videos[task], args.overwrite_review or (args.track and not reused_tracking))
        if args.export and seeds:
            base = subject_dir / "video_pose"
            merge_rows(base / "pose_seeds.csv", seeds, SEED_FIELDS, ["subject_id", "channel_id", "task_name"])
            merge_rows(base / "pose_tracklets.csv", assignments, TRACKLET_FIELDS, ["subject_id", "channel_id", "task_name"])
            print(f"EXPORTED {subject}: {len(seeds)} clips, {len(assignments)} reviewed intervals", flush=True)
    if args.auto:
        print(f"Automatic preparation finished; {len(failed)} failed clips. Report: {args.run_report}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
