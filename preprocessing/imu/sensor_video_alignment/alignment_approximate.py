"""Explicitly requested provisional timing; never independent validation."""

from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np

if __package__:
    from .alignment_provenance import read_split_clip_provenance
else:
    from alignment_provenance import read_split_clip_provenance


def map_times(times, mapping, inverse=False):
    times = np.asarray(times, float)
    if "segments" not in mapping:
        return (times - mapping["offset_s"]) / mapping["rate"] if inverse else mapping["offset_s"] + mapping["rate"] * times
    result = np.full(times.shape, np.nan)
    for segment in mapping["segments"]:
        start, end = segment["video_interval_s" if inverse else "imu_interval_s"]
        inside = (times >= start) & (times < end)
        result[inside] = (times[inside] - segment["offset_s"]) / segment["rate"] if inverse else segment["offset_s"] + segment["rate"] * times[inside]
    return result


def duration_gap_map(imu_start, imu_end, durations):
    """Match retained-task endpoints and put the duration difference at one join."""
    if len(durations) != 2 or not np.isfinite([imu_start, imu_end, *durations]).all() or min(durations) <= 0:
        raise ValueError("duration-based gap estimation requires two finite positive video segments")
    gap = imu_end - imu_start - sum(durations)
    if gap < 0:
        raise ValueError("video exceeds the sensor task duration; a missing-interval estimate is not supported")
    first_end = imu_start + durations[0]
    second_start = first_end + gap
    segments = [dict(imu_interval_s=[imu_start, first_end], video_interval_s=[0.0, durations[0]], offset_s=-imu_start, rate=1.0), dict(imu_interval_s=[second_start, imu_end], video_interval_s=[durations[0], sum(durations)], offset_s=durations[0] - second_start, rate=1.0)]
    return dict(model="piecewise_offset", method="requested_duration_gap_estimate", offset_s=-imu_start, rate=1.0, segments=segments, estimated_gap_s=gap, missing_video_imu_interval_s=[first_end, second_start], imu_task_interval_s=[imu_start, imu_end], coverage=sum(durations) / (imu_end - imu_start), overlap_s=sum(durations), correlation=None)


def apply_approximate_alignments(reports, settings):
    by_id = {report["id"]: report for report in reports}
    for report in reports:
        request = report["configuration"].get("approximate_alignment")
        if not request:
            continue
        if not request.get("notes", "").strip():
            raise ValueError("an approximate alignment needs recorded assumptions and user authorization")
        camera = request["camera"]
        mapping = report["imu_camera_maps"][camera]
        if mapping["status"] == "estimated":
            continue
        original = deepcopy(mapping)
        method = request["method"]
        provenance = mapping.get("provenance", {})
        assumptions = [request["notes"], "Timing accuracy is unmeasured and this estimate is not independently validated."]
        if method == "motion_candidate":
            allowed = {"local motion correlation is below the configured threshold", "whole-recording correlation is below the configured threshold"}
            if not mapping.get("reasons") or not set(mapping["reasons"]).issubset(allowed):
                raise ValueError("provisional motion recovery only supports an otherwise unambiguous below-threshold candidate")
            if provenance.get("status") != "auto_verified_clip_source" or not np.isfinite([mapping.get("offset_s", np.nan), mapping.get("rate", np.nan), mapping.get("correlation", np.nan)]).all():
                raise ValueError("provisional motion recovery needs a finite candidate and a verified clip source")
            result = dict(method="requested_motion_estimate", automatic_checks_passed=False)
            assumptions.append("The recorded motion candidate failed the unchanged automatic correlation threshold; its offset is retained provisionally.")
        elif method == "source_clock_transfer":
            anchor = by_id[request["source_pair_id"]]
            source = anchor["imu_camera_maps"][camera]
            source_provenance = source.get("provenance", {})
            same_session = all(anchor[key] == report[key] for key in ["subject", "session"])
            verified = all(p.get("status") == "auto_verified_clip_source" for p in [provenance, source_provenance])
            same_source = provenance.get("source_file") == source_provenance.get("source_file")
            if source["status"] != "estimated" or not same_session or not verified or not same_source or "segments" in source:
                raise ValueError("provisional transfer requires the same subject, session, camera and verified source file")
            elapsed = (report["origin_us"] - anchor["origin_us"]) / 1e6
            offset = source["offset_s"] + source["rate"] * elapsed + source_provenance["source_start_s"] - provenance["source_start_s"]
            overlap = max(0.0, min(mapping["pose_end_s"], offset + source["rate"] * report["imu_end_s"]) - max(mapping["pose_start_s"], offset + source["rate"] * report["imu_start_s"]))
            duration = min(mapping["pose_end_s"] - mapping["pose_start_s"], source["rate"] * (report["imu_end_s"] - report["imu_start_s"]))
            coverage = overlap / duration
            if overlap < settings["min_overlap_s"] or coverage < settings["min_coverage"]:
                raise ValueError("provisional source-clock transfer has insufficient task coverage")
            result = dict(method="requested_source_clock_transfer", model="offset", offset_s=offset, rate=source["rate"], correlation=source.get("correlation"), correlation_is_inherited=True, coverage=coverage, overlap_s=overlap, approximate_source_pair_id=anchor["id"], anchor_approximate=source.get("approximate", False))
            assumptions.append("The source and IMU clocks are assumed continuous; the anchor's provisional timing uncertainty is inherited.")
        elif method == "duration_gap":
            config = report["configuration"]
            root = Path(report["data_root"])
            video = root / config["cameras"][camera]["source_video"]
            provenance = read_split_clip_provenance(video, root)
            if provenance["status"] != "auto_verified_clip_segments":
                raise ValueError("split clip verification failed: " + "; ".join(provenance["reasons"]))
            if mapping.get("pose_video_stat") != provenance["clip_stat"]:
                raise ValueError("split clip differs from the video used for pose extraction")
            with h5py.File(root / config["imu_file"], "r") as handle:
                times = handle["Time"][:]
                origin = int(handle.attrs["recording_start_us"])
            start = float((times[0] - origin) / 1e6)
            end = float((times[-1] - origin + np.median(np.diff(times))) / 1e6)
            durations = [segment["duration_s"] for segment in provenance["segments"]]
            result = duration_gap_map(start, end, durations)
            result["provenance"] = provenance
            if result["coverage"] < settings["min_coverage"] or result["overlap_s"] < settings["min_overlap_s"]:
                raise ValueError("duration-based estimate has insufficient video coverage")
            assumptions.extend(["The retained clean IMU interval approximates the task from beginning to end; its last sample includes one sample period.", "The duration difference is assigned entirely to missing video at the join; playback speed is unchanged within each part.", "No pose is inferred during the missing video interval; native IMU samples in that interval are omitted from this video-aligned export and remain in cleanData."])
        else:
            raise ValueError(f"unknown approximate alignment method: {method}")
        mapping.update(result, status="estimated", approximate=True, independently_validated=False, timing_uncertainty_s=None, reasons=[], original_fit=original, approximate_request=deepcopy(request), assumptions=assumptions)
        report["assumptions"].extend(assumptions)
    return reports
