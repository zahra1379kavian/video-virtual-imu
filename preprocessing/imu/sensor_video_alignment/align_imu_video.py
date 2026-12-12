#!/usr/bin/env python3
"""Estimate IMU/video timing automatically from a generated candidate manifest.

    python preprocessing/imu/sensor_video_alignment/align_imu_video.py alignment_manifest.json
    python preprocessing/imu/sensor_video_alignment/align_imu_video.py alignment_manifest.json --estimate-only

Inputs are read only. Default runs save one dataset per trial under
<data_root>/SubXXX/imu/alignedData/<run>, using the shared synchronized-camera
timeline and an automatically selected reference view for fitting.
Use --reviewed for independently validated exports under imu/alignedData.
Automatic fits that pass signal checks export imu_aligned_estimated.h5.
Use --estimate-only to save diagnostics without HDF5 exports.
See alignment_manifest.example.json and the pipeline guide for the input contract.
Requires numpy, scipy, h5py and PyAV.
"""

from study_paths import DATA_ROOT

import argparse
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, correlate, find_peaks, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp

if __package__:
    from .alignment_motion import fit_local_motion
    from .alignment_conditions import reviewed_condition
    from .alignment_approximate import apply_approximate_alignments, map_times
    from .alignment_provenance import read_clip_provenance
    from .alignment_session import transfer_automatic_sessions
else:
    from alignment_motion import fit_local_motion
    from alignment_conditions import reviewed_condition
    from alignment_approximate import apply_approximate_alignments, map_times
    from alignment_provenance import read_clip_provenance
    from alignment_session import transfer_automatic_sessions

DEFAULT_DATA_ROOT = (DATA_ROOT / 'preprocessed')
THIGH_SENSORS = {"left": "6306", "right": "6307"}
POSE_TASKS = {"walking": "walk", "360_turn": "turn_360", "sway_open": "sway", "sway_close": "sway"}
POSE_CONDITIONS = {"sway_open": "eyes_open", "sway_close": "eyes_closed"}
H5_OPTIONS = dict(compression="gzip", shuffle=True)


def check_settings(settings):
    positive = ["fit_hz", "offset_step_s", "min_overlap_s", "min_motion_rad_s", "peak_separation_s", "max_gap_s", "boundary_s", "event_exclusion_s", "event_tolerance_ms", "min_drift_span_s", "min_drift_improvement_ms"]
    for name in positive:
        if not np.isfinite(settings[name]) or settings[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ["min_coverage", "min_correlation", "min_peak_margin"]:
        if not 0 < settings[name] <= 1:
            raise ValueError(f"{name} must be in (0, 1]")
    if settings["min_validation_events"] < 3 or int(settings["min_validation_events"]) != settings["min_validation_events"]:
        raise ValueError("min_validation_events must be an integer of at least three")
    if not np.isfinite(settings["max_drift_ppm"]) or settings["max_drift_ppm"] < 0:
        raise ValueError("max_drift_ppm must be finite and nonnegative")
    if not isinstance(settings["pilot_reviewed"], bool):
        raise ValueError("pilot_reviewed must be true or false")


def check_times(times):
    if times.ndim != 1 or len(times) < 3 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("timestamps must contain at least three finite, strictly increasing values")


def interval_mask(times, exclusions):
    valid = np.ones(len(times), bool)
    for start, end in exclusions:
        if not np.isfinite([start, end]).all() or end <= start:
            raise ValueError("exclusion intervals need finite, increasing endpoints")
        valid &= (times < start) | (times > end)
    return valid


def segments(times, valid, max_gap_s, tracks=None):
    breaks = np.diff(times) > max_gap_s
    if tracks is not None:
        breaks |= tracks[1:] != tracks[:-1]
    starts = np.flatnonzero(valid & np.r_[True, ~valid[:-1] | breaks])
    ends = np.flatnonzero(valid & np.r_[~valid[1:] | breaks, True]) + 1
    return list(zip(starts, ends))


def resample_values(times, values, query, settings, target_hz=None, valid=None, tracks=None, boundary_s=None, orientations=False):
    """Filter and interpolate separately inside each valid interval; never bridge gaps."""
    values = np.asarray(values, float)
    scalar = values.ndim == 1
    values = values[:, None] if scalar else values
    finite = np.isfinite(values).all(axis=1)
    finite &= valid if valid is not None else True
    if orientations:
        finite &= np.linalg.norm(values, axis=1) > 0
    result = np.full((len(query), values.shape[1]), np.nan)
    boundary = settings["boundary_s"] if boundary_s is None else boundary_s
    for start, end in segments(times, finite, settings["max_gap_s"], tracks):
        if end - start < 2:
            continue
        t, y = times[start:end], values[start:end]
        guard = boundary
        if not orientations and target_hz is not None and 1 / np.median(np.diff(t)) > target_hz * 1.01:
            count = int(np.ceil((t[-1] - t[0]) / np.median(np.diff(t)))) + 1
            uniform = np.linspace(t[0], t[-1], count)
            rate = (count - 1) / (t[-1] - t[0])
            cutoff = 0.4 * target_hz
            sos = butter(4, cutoff, fs=rate, output="sos")
            if count <= 3 * (2 * len(sos) + 1):
                continue
            y = np.column_stack([np.interp(uniform, t, column) for column in y.T])
            y = sosfiltfilt(sos, y, axis=0)
            t = uniform
            guard = max(guard, 3 / cutoff)
        inside = (query >= t[0] + guard) & (query <= t[-1] - guard)
        if not inside.any():
            continue
        if orientations:
            rotations = Rotation.from_quat(y[:, [1, 2, 3, 0]])
            result[inside] = Slerp(t, rotations)(query[inside]).as_quat()[:, [3, 0, 1, 2]]
        else:
            result[inside] = np.column_stack([np.interp(query[inside], t, column) for column in y.T])
    return result[:, 0] if scalar else result


def prepare_signal(signal, settings):
    times = signal["times"]
    grid = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * settings["fit_hz"])) + 1) / settings["fit_hz"]
    values = resample_values(times, signal["values"], grid, settings, settings["fit_hz"], tracks=signal.get("tracks"))
    return dict(times=grid, values=values)


def check_events(events, source, reference, settings):
    labels, source_times, reference_times = [], [], []
    for event in events:
        if event["role"] not in {"drift", "validate"}:
            raise ValueError("event role must be drift or validate")
        source_s, reference_s = event["source_s"], event["reference_s"]
        if not np.isfinite([source_s, reference_s]).all():
            raise ValueError("event timestamps must be finite")
        for signal, time in [(source, source_s), (reference, reference_s)]:
            covered = resample_values(signal["times"], np.ones(len(signal["times"])), np.array([time]), settings, boundary_s=0)
            if not np.isfinite(covered[0]):
                raise ValueError(f"event {event['label']} lies outside recorded coverage or inside a timestamp gap")
        labels.append(event["label"])
        source_times.append(source_s)
        reference_times.append(reference_s)
    if len(set(labels)) != len(labels) or len(set(source_times)) != len(events):
        raise ValueError("events must have distinct labels and source timestamps")
    ordered = np.asarray(reference_times)[np.argsort(source_times)]
    if np.any(np.diff(ordered) <= 0):
        raise ValueError("corresponding events must retain their order; check repeated attempts/repetitions")


def fit_offset(reference, source, window, offset_range, events, settings):
    """Search t_reference = offset + t_source on one fixed reference-time window."""
    start, end = window
    low, high = offset_range
    if not np.isfinite([start, end, low, high]).all() or end <= start or high <= low:
        raise ValueError("fit_window_s and offset_range_s need finite, increasing endpoints")
    grid = start + np.arange(int(np.floor((end - start) * settings["fit_hz"]))) / settings["fit_hz"]
    eligible = np.ones(len(grid), bool)
    for event in events:
        eligible &= np.abs(grid - event["reference_s"]) > settings["event_exclusion_s"]
    reference_grid, source_grid = prepare_signal(reference, settings), prepare_signal(source, settings)
    video = np.interp(grid, reference_grid["times"], reference_grid["values"], left=np.nan, right=np.nan)
    offsets = np.arange(low, high + settings["offset_step_s"] * 0.5, settings["offset_step_s"])
    offsets = offsets[offsets <= high + 1e-10]
    scores, coverages = [], []
    for offset in offsets:
        query = grid - offset
        other = np.interp(query, source_grid["times"], source_grid["values"], left=np.nan, right=np.nan)
        valid = eligible & np.isfinite(video) & np.isfinite(other)
        for event in events:
            valid &= np.abs(query - event["source_s"]) > settings["event_exclusion_s"]
        coverage = float(valid.sum() / max(1, eligible.sum()))
        coverages.append(coverage)
        if coverage < settings["min_coverage"] or valid.sum() / settings["fit_hz"] < settings["min_overlap_s"]:
            scores.append(np.nan)
            continue
        x, y = video[valid], other[valid]
        x, y = x - x.mean(), y - y.mean()
        if min(x.std(), y.std()) < settings["min_motion_rad_s"]:
            scores.append(np.nan)
            continue
        scores.append(float(np.clip(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)), -1, 1)))
    scores = np.asarray(scores)
    search = dict(offset_s=offsets.tolist(), correlation=[float(x) if np.isfinite(x) else None for x in scores], coverage=coverages)
    report = dict(status="unresolved", model="offset", fit_window_s=window, search=search, reasons=[])
    if not np.isfinite(scores).any():
        report["reasons"].append("insufficient valid overlap or angular motion in the fixed fitting window")
        return report
    best = int(np.nanargmax(scores))
    curve = np.where(np.isfinite(scores), scores, -2)
    peaks = [i for i in find_peaks(curve)[0] if np.isfinite(scores[i])]
    for index in [0, len(curve) - 1]:
        if np.isfinite(scores[index]) and (len(curve) == 1 or curve[index] >= curve[1 if index == 0 else -2]):
            peaks.append(index)
    competitors = [i for i in peaks if abs(offsets[i] - offsets[best]) >= settings["peak_separation_s"]]
    competing = max(competitors, key=lambda i: scores[i]) if competitors else None
    margin = float(scores[best] - scores[competing]) if competing is not None else None
    report.update(offset_s=float(offsets[best]), rate=1.0, correlation=float(scores[best]), coverage=coverages[best], peak_margin=margin)
    report["competing_peak"] = dict(offset_s=float(offsets[competing]), correlation=float(scores[competing])) if competing is not None else None
    if best in {0, len(offsets) - 1} or not np.isfinite(scores[max(0, best - 1):min(len(scores), best + 2)]).all():
        report["reasons"].append("best offset is at a search/valid-overlap boundary; review the fitting window and search range")
    if scores[best] < settings["min_correlation"]:
        report["reasons"].append("motion correlation is below the reviewed threshold")
    if margin is not None and margin < settings["min_peak_margin"]:
        report["reasons"].append("competing correlation peaks make the repetition match ambiguous")
    report["status"] = "estimated" if not report["reasons"] else "unresolved"
    return report


def validate_map(offset, rate, events, source, reference, settings):
    heldout = [event for event in events if event["role"] == "validate"]
    errors = [(offset + rate * event["source_s"] - event["reference_s"]) * 1000 for event in heldout]
    absolute = np.abs(errors)
    start = max(reference["times"][0], offset + rate * source["times"][0])
    end = min(reference["times"][-1], offset + rate * source["times"][-1])
    phases = set()
    if end > start:
        for event in heldout:
            position = (event["reference_s"] - start) / (end - start)
            if 0 <= position <= 1:
                phases.add(min(2, int(position * 3)))
    reasons = []
    if len(heldout) < settings["min_validation_events"]:
        reasons.append("too few independent validation events")
    if phases != {0, 1, 2}:
        reasons.append("independent events must cover the beginning, middle and end of common coverage")
    if len(absolute) and absolute.max() > settings["event_tolerance_ms"]:
        reasons.append("independent event timing error exceeds the declared tolerance")
    rows = [dict(label=event["label"], source_s=event["source_s"], reference_s=event["reference_s"], error_ms=float(error)) for event, error in zip(heldout, errors)]
    return dict(passed=not reasons, reasons=reasons, events=rows, median_abs_error_ms=float(np.median(absolute)) if len(absolute) else None, max_abs_error_ms=float(absolute.max()) if len(absolute) else None)


def estimate_map(reference, source, config, settings, estimate_only):
    events = config.get("events", [])
    check_events(events, source, reference, settings)
    report = fit_offset(reference, source, config["fit_window_s"], config["offset_range_s"], events, settings)
    if report["status"] == "unresolved":
        return report
    validation = validate_map(report["offset_s"], 1.0, events, source, reference, settings)
    report["offset_validation"] = validation
    drift = [event for event in events if event["role"] == "drift"]
    report["drift_check"] = dict(status="not_estimated", reason="provide separate drift events spanning min_drift_span_s to test clock rate")
    if len(drift) >= 2 and np.ptp([event["source_s"] for event in drift]) >= settings["min_drift_span_s"]:
        rate, offset = np.polyfit([event["source_s"] for event in drift], [event["reference_s"] for event in drift], 1)
        ppm = float((rate - 1) * 1e6)
        candidate = dict(status="rejected", offset_s=float(offset), rate=float(rate), drift_ppm=ppm)
        if rate > 0 and abs(ppm) <= settings["max_drift_ppm"]:
            candidate["validation"] = validate_map(offset, rate, events, source, reference, settings)
            before, after = validation["max_abs_error_ms"], candidate["validation"]["max_abs_error_ms"]
            improvement = before - after if before is not None and after is not None else 0
            median_better = after is not None and candidate["validation"]["median_abs_error_ms"] < validation["median_abs_error_ms"]
            if candidate["validation"]["passed"] and improvement >= settings["min_drift_improvement_ms"] and median_better:
                report.update(model="offset_and_rate", offset_s=float(offset), rate=float(rate))
                validation = candidate["validation"]
                candidate["status"] = "selected"
            candidate["max_error_improvement_ms"] = improvement
        else:
            candidate["reason"] = "clock rate is outside the declared drift range"
        report["drift_check"] = candidate
    report["validation"] = validation
    report["drift_ppm"] = (report["rate"] - 1) * 1e6
    if estimate_only:
        return report
    if not settings["pilot_reviewed"]:
        report["reasons"].append("fitting and acceptance thresholds need pilot review before export")
    report["reasons"].extend(validation["reasons"])
    report["status"] = "accepted" if not report["reasons"] else "unresolved"
    return report


def angular_values(values, spec, times, valid, tracks, settings):
    values = np.asarray(values, float)
    if values.shape != times.shape:
        raise ValueError("a fitting signal must have one scalar value per timestamp")
    sign, units = spec["sign"], spec["units"]
    if sign not in {-1, 1} or units not in {"rad", "deg", "rad/s", "deg/s"}:
        raise ValueError("declare sign as -1 or 1 and angular units as rad, deg, rad/s or deg/s")
    values = np.deg2rad(values) if units.startswith("deg") else values.copy()
    valid = valid & np.isfinite(values)
    if units in {"rad", "deg"}:
        if not spec.get("derivative", False):
            raise ValueError("angle datasets require derivative=true to match angular velocity")
        velocity = np.full(len(times), np.nan)
        for start, end in segments(times, valid, settings["max_gap_s"], tracks):
            if end - start >= 3:
                velocity[start:end] = np.gradient(np.unwrap(values[start:end]), times[start:end])
        values = velocity
    elif spec.get("derivative", False):
        raise ValueError("angular velocity datasets must not be differentiated again")
    values[~valid] = np.nan
    return sign * values


def read_imu(path, spec, exclusions, settings):
    with h5py.File(path, "r") as handle:
        attrs = {key: value.decode() if isinstance(value, bytes) else value for key, value in handle.attrs.items()}
        time_us = handle["Time"][:]
        if time_us.dtype.kind not in "iu":
            raise ValueError("IMU Time must be integer microseconds")
        time_us = time_us.astype(np.int64)
        if not isinstance(attrs["recording_start_us"], (int, np.integer)):
            raise ValueError("recording_start_us must be integer microseconds")
        origin = int(attrs["recording_start_us"])
        times = (time_us - origin) / 1e6
        check_times(times)
        if times[0] < 0 or not np.allclose(handle["t"][:], (time_us - time_us[0]) / 1e6, rtol=0, atol=1e-9):
            raise ValueError("clean t/Time/origin are inconsistent")
        sensors = handle["Sensors"]
        if attrs.get("stage") != "clean" or len(sensors) != 15 or not attrs.get("time_identical_all_sensors", False):
            raise ValueError("use a clean trial with 15 IMUs and verified identical sensor timestamps")
        for sensor in sensors.values():
            for name in ["Accelerometer", "Gyroscope"]:
                if sensor[name].shape != (len(times), 3):
                    raise ValueError("all sensor signals must share the clean Time axis")
            if "Time" in sensor and not np.array_equal(sensor["Time"][:], time_us):
                raise ValueError("sensor timestamps differ; one shared timing map is invalid")
        valid = interval_mask(times, exclusions)
        if spec["kind"] == "gyro":
            sensor_id = spec["sensor"]
            if sensor_id not in THIGH_SENSORS.values() or spec["axis"] not in {"x", "y", "z"}:
                raise ValueError("thigh matching needs sensor 6306/6307 and a signed x/y/z gyroscope component")
            values = sensors[sensor_id]["Gyroscope"][:, "xyz".index(spec["axis"])]
            side = next(side for side, sid in THIGH_SENSORS.items() if sid == sensor_id)
            quantity = f"{side}_thigh_angular_velocity"
            units = dict(spec, units="rad/s")
        elif spec["kind"] == "dataset" and spec.get("calibration_verified") is True:
            values = handle[spec["dataset"]][:]
            values = values[:, spec["column"]] if "column" in spec else values
            quantity, units = spec["quantity"], spec
            if "valid_dataset" in spec:
                valid &= handle[spec["valid_dataset"]][:].astype(bool)
        else:
            raise ValueError("imu_signal must be gyro or a verified calibrated angular dataset")
        values = angular_values(values, units, times, valid, None, settings)
    return dict(times=times, values=values, quantity=quantity, time_us=time_us, origin_us=origin, attrs=attrs, path=path, valid=valid)


def read_pose(path, spec, exclusions, settings, automatic=False):
    with h5py.File(path, "r") as handle:
        times = handle["timestamps"][:].astype(float)
        check_times(times)
        tracks = handle["track_id"][:]
        if tracks.shape != times.shape:
            raise ValueError("pose track_id must have one identity per timestamp")
        valid = interval_mask(times, exclusions) & (tracks >= 0)
        if spec["kind"] == "thigh_velocity" and (automatic or spec.get("plane_verified") is True):
            side = spec["side"]
            if side not in THIGH_SENSORS:
                raise ValueError("thigh side must be left or right")
            names = json.loads(handle.attrs["keypoint_names"])
            joints = [names.index(f"{side}_hip"), names.index(f"{side}_knee")]
            points = handle["keypoints/clean_xy"][:][:, joints]
            valid &= handle["flags/usable_raw"][:][:, joints].all(axis=1)
            valid &= ~handle["flags/interpolated"][:][:, joints].any(axis=1)
            valid &= np.isfinite(points).all(axis=(1, 2))
            vector = points[:, 1] - points[:, 0]
            valid &= np.linalg.norm(vector, axis=1) > 0
            angle = np.arctan2(vector[:, 0], vector[:, 1])
            units = dict(spec, units="rad", derivative=True)
            values = angular_values(angle, units, times, valid, tracks, settings)
            quantity = f"{side}_thigh_angular_velocity"
        elif spec["kind"] == "dataset" and spec.get("calibration_verified") is True:
            values = handle[spec["dataset"]][:]
            values = values[:, spec["column"]] if "column" in spec else values
            valid &= handle[spec["valid_dataset"]][:].astype(bool)
            values = angular_values(values, spec, times, valid, tracks, settings)
            quantity = spec["quantity"]
        else:
            raise ValueError("choose a verified movement plane or a verified calibrated angular dataset")
        smoothing = str(handle.attrs.get("smoothing", "unspecified"))
    metadata_path = path.parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    return dict(times=times, values=values, tracks=tracks, quantity=quantity, path=path, metadata=metadata, smoothing=smoothing)


def transfer_map(transfer, history, pair, settings, source_delta, camera=None, estimate_only=False):
    if transfer.get("continuity_verified") is not True or not transfer.get("notes"):
        raise ValueError("timing transfer requires verified uninterrupted acquisition and clip-boundary notes")
    prior = history[transfer["pair_id"]]
    if any(prior[key] != pair[key] for key in ["subject", "session", "reference_camera"]):
        raise ValueError("transfer requires the same subject, session and reference camera")
    mapping = prior["imu_map"] if camera is None else prior["camera_maps"][camera]
    if mapping["status"] not in {"accepted", "reference"}:
        raise ValueError("transfer source must have a validated timing map")
    reference_delta = transfer["reference_start_delta_s"]
    if not np.isfinite([source_delta, reference_delta]).all():
        raise ValueError("verified clip-boundary deltas must be finite")
    validation = mapping.get("validation", {})
    if not settings["pilot_reviewed"] or validation.get("max_abs_error_ms", np.inf) > settings["event_tolerance_ms"]:
        raise ValueError("transferred validation must meet the current reviewed timing tolerance")
    inherited = dict(passed=True, inherited_from=transfer["pair_id"], median_abs_error_ms=validation["median_abs_error_ms"], max_abs_error_ms=validation["max_abs_error_ms"])
    offset = mapping["offset_s"] + mapping["rate"] * source_delta - reference_delta
    return dict(status="estimated" if estimate_only else "accepted", model="continuous_transfer", offset_s=offset, rate=mapping["rate"], validation=inherited, transfer=transfer, reasons=[])


def export_aligned(path, imu, pose, reference, imu_map, camera_map, settings, report, orientations):
    """Keep original frame indices and source microseconds; masks describe invalid inputs."""
    times, frames = imu["times"], pose["times"]
    shared = report.get("shared_camera_timeline", False)
    offset, rate = imu_map["offset_s"], imu_map["rate"]
    camera_offset, camera_rate = camera_map["offset_s"], camera_map["rate"]
    reference_native = map_times(times, imu_map)
    mapped = (reference_native - camera_offset) / camera_rate
    reference_times = camera_offset + camera_rate * frames
    query = map_times(reference_times, imu_map, inverse=True)
    covered = resample_values(times, np.ones(len(times)), query, settings, valid=imu["valid"], boundary_s=0)
    common = resample_values(reference["times"], np.ones(len(reference["times"])), reference_times, settings, boundary_s=0)
    keep_frames = np.isfinite(covered) & np.isfinite(common)
    if keep_frames.sum() < 3:
        raise ValueError("validated maps have insufficient common frame coverage")
    query, frames = query[keep_frames], frames[keep_frames]
    native_coverage = resample_values(pose["times"], np.ones(len(pose["times"])), mapped, settings, boundary_s=0)
    keep_native = np.isfinite(native_coverage) & imu["valid"]
    keep_native &= (reference_native >= reference["times"][0]) & (reference_native <= reference["times"][-1])
    target_hz = rate / camera_rate / np.median(np.diff(pose["times"]))
    pose_valid = np.isfinite(resample_values(pose["times"], pose["values"], frames, settings, tracks=pose["tracks"]))
    if "segments" in imu_map:
        for segment in imu_map["segments"][1:]:
            pose_valid &= np.abs(camera_offset + camera_rate * frames - segment["video_interval_s"][0]) > settings["boundary_s"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(imu["path"], "r") as source, h5py.File(path, "x") as output:
        output.attrs.update(stage="aligned_estimated" if report.get("mode") == "automatic_estimate" else "aligned", time_convention="t_reference = offset_s + rate * raw_origin_elapsed_s", imu_source=str(imu["path"]), pose_source=str(pose["path"]), recording_start_us=imu["origin_us"])
        output.attrs.update(imu_offset_s=offset, imu_rate=rate, camera_offset_s=camera_offset, camera_rate=camera_rate, cut_elapsed_s=float(times[0]))
        output.attrs["timing_approximate"] = imu_map.get("approximate", False)
        if "segments" in imu_map:
            del output.attrs["imu_offset_s"]
            del output.attrs["imu_rate"]
            output.attrs.update(imu_mapping_model="piecewise_offset", time_convention="Use alignment_metadata.imu_map.segments; no global affine timing map exists.")
        metadata = {key: report[key] for key in ["id", "subject", "session", "task", "condition", "attempt", "reference_camera", "configuration", "settings"]}
        metadata.update(imu_map=imu_map, camera_map=camera_map, mode=report.get("mode", "reviewed"), independently_validated=report.get("mode") != "automatic_estimate")
        metadata.update(shared_camera_timeline=shared, synchronized_cameras=report.get("synchronized_cameras", []), timing_approximate=imu_map.get("approximate", False))
        if shared:
            metadata["camera_synchronization_basis"] = "user_declared_synchronized_channels"
            output.attrs.update(reference_camera=report["reference_camera"], shared_camera_timeline=True, synchronized_cameras=json.dumps(report["synchronized_cameras"]), frame_validity="all IMU sensors valid; pose_valid is separate reference-view information")
        output.attrs["alignment_metadata"] = json.dumps(metadata, allow_nan=False)
        output.attrs["alignment_report_file"] = str((path.parent if shared else path.parent.parent) / "alignment.json")
        output.attrs["frame_resampling"] = "4th-order zero-phase low-pass at 0.4 of target rate before downsampling; interpolation within valid intervals"
        output.attrs["orientation_resampling"] = "optional Slerp of body-to-world w,x,y,z rotations; no quaternion component filtering"
        output.create_dataset("Native/Time", data=imu["time_us"][keep_native])
        output.create_dataset("Native/u", data=times[keep_native])
        output.create_dataset("Native/timestamps", data=mapped[keep_native])
        output.create_dataset("Native/source_sample_index", data=np.flatnonzero(keep_native))
        output.create_dataset("Frames/frame_index", data=np.flatnonzero(keep_frames))
        output.create_dataset("Frames/timestamps", data=frames)
        output.create_dataset("Frames/imu_query_u", data=query)
        output.create_dataset("Frames/pose_valid", data=pose_valid)
        if "segments" in imu_map:
            joins = [segment["video_interval_s"][0] for segment in imu_map["segments"][1:]]
            output.create_dataset("Native/segment_index", data=np.searchsorted(joins, reference_native[keep_native], side="right"))
            output.create_dataset("Frames/segment_index", data=np.searchsorted(joins, camera_offset + camera_rate * frames, side="right"))
        all_valid = np.ones(len(frames), bool) if shared else pose_valid.copy()
        native_valid = np.ones(keep_native.sum(), bool)
        for sensor_id, sensor in source["Sensors"].items():
            native = output.create_group(f"Native/Sensors/{sensor_id}")
            native.attrs.update(dict(sensor.attrs))
            for name in ["Accelerometer", "Gyroscope", "Angles", "Orientation"]:
                if name in sensor:
                    native.create_dataset(name, data=sensor[name][:][keep_native], **H5_OPTIONS)
            sampled = output.create_group(f"Frames/Sensors/{sensor_id}")
            sampled.attrs["position"] = sensor.attrs["position"]
            values = np.column_stack([sensor["Accelerometer"][:], sensor["Gyroscope"][:]])
            valid_native = np.isfinite(values[keep_native]).all(axis=1)
            native.create_dataset("valid", data=valid_native)
            native_valid &= valid_native
            result = resample_values(times, values, query, settings, target_hz, valid=imu["valid"])
            valid = np.isfinite(result).all(axis=1)
            all_valid &= valid
            sampled.create_dataset("Accelerometer", data=result[:, :3], **H5_OPTIONS).attrs["units"] = "m/s^2"
            sampled.create_dataset("Gyroscope", data=result[:, 3:], **H5_OPTIONS).attrs["units"] = "rad/s"
            sampled.create_dataset("valid", data=valid)
            if orientations and "Orientation" in sensor:
                rotations = resample_values(times, sensor["Orientation"][:], query, settings, valid=imu["valid"], orientations=True)
                sampled.create_dataset("Orientation", data=rotations, **H5_OPTIONS).attrs["order"] = "w,x,y,z"
                sampled.create_dataset("orientation_valid", data=np.isfinite(rotations).all(axis=1))
        output.create_dataset("Frames/valid", data=all_valid)
        output.create_dataset("Native/valid", data=native_valid)
    return dict(path=str(path), frames=int(keep_frames.sum()), valid_frames=int(all_valid.sum()), native_samples=int(keep_native.sum()))


def fit_automatic(reference, source, settings, local=False):
    """Compare whole recordings, retaining missing-data masks and testing both signs."""
    ref, src = prepare_signal(reference, settings), prepare_signal(source, settings)
    if local:
        return fit_local_motion(ref, src, settings)
    x, y = ref["values"], src["values"]
    mx, my = np.isfinite(x).astype(float), np.isfinite(y).astype(float)
    x, y = np.nan_to_num(x), np.nan_to_num(y)
    count = np.maximum(0, correlate(mx, my, method="fft"))
    safe = np.maximum(count, 1)
    sx, sy = correlate(x, my, method="fft"), correlate(mx, y, method="fft")
    covariance = correlate(x, y, method="fft") - sx * sy / safe
    vx = np.maximum(0, correlate(x * x, my, method="fft") - sx * sx / safe)
    vy = np.maximum(0, correlate(mx, y * y, method="fft") - sy * sy / safe)
    score = np.abs(covariance) / np.maximum(np.sqrt(vx * vy), 1e-12)
    offsets = (np.arange(len(score)) - len(y) + 1) / settings["fit_hz"] + ref["times"][0] - src["times"][0]
    duration = min(np.ptp(ref["times"]), np.ptp(src["times"]))
    overlap = np.minimum(ref["times"][-1], src["times"][-1] + offsets) - np.maximum(ref["times"][0], src["times"][0] + offsets)
    required = max(settings["min_overlap_s"] * settings["fit_hz"], settings["min_coverage"] * min(mx.sum(), my.sum()))
    valid = (count >= required) & (overlap >= settings["min_coverage"] * duration)
    valid &= (vx / safe >= settings["min_motion_rad_s"] ** 2) & (vy / safe >= settings["min_motion_rad_s"] ** 2)
    score[~valid] = -1
    report = dict(status="unresolved", model="offset", rate=1.0, method="whole_recording_signed_correlation", reasons=[])
    report["motion"] = dict(reference_usable_s=float(mx.sum() / settings["fit_hz"]), source_usable_s=float(my.sum() / settings["fit_hz"]), reference_std_rad_s=float(np.std(x[mx > 0])) if mx.any() else None, source_std_rad_s=float(np.std(y[my > 0])) if my.any() else None)
    if not valid.any():
        report["reasons"].append("insufficient usable motion or whole-recording overlap")
        return report
    best = int(np.argmax(score))
    sign = 1 if covariance[best] >= 0 else -1
    offset = float(offsets[best])
    best_score = float(score[best])
    step = 1 / settings["fit_hz"]
    for candidate in np.arange(offset - step, offset + step + settings["offset_step_s"] / 2, settings["offset_step_s"]):
        other = np.interp(ref["times"] - candidate, src["times"], src["values"], left=np.nan, right=np.nan)
        mask = np.isfinite(ref["values"]) & np.isfinite(other)
        common = min(ref["times"][-1], src["times"][-1] + candidate) - max(ref["times"][0], src["times"][0] + candidate)
        if mask.sum() < required or common < settings["min_coverage"] * duration:
            continue
        a, b = ref["values"][mask], other[mask]
        if min(a.std(), b.std()) < settings["min_motion_rad_s"]:
            continue
        value = float(sign * np.corrcoef(a, b)[0, 1])
        if value > best_score:
            offset, best_score = float(candidate), value
    peaks = list(find_peaks(score)[0]) + [0, len(score) - 1]
    competitors = [i for i in peaks if valid[i] and abs(offsets[i] - offset) >= settings["peak_separation_s"]]
    second = max(competitors, key=lambda i: score[i]) if competitors else None
    margin = best_score - float(score[second]) if second is not None else None
    report.update(offset_s=offset, correlation=best_score, sign=sign, coverage=float(count[best] / max(1, min(mx.sum(), my.sum()))), overlap_s=float(overlap[best]), peak_margin=margin)
    report["competing_peak"] = dict(offset_s=float(offsets[second]), correlation=float(score[second])) if second is not None else None
    if best_score < settings["min_correlation"]:
        report["reasons"].append("whole-recording correlation is below the configured threshold")
    if margin is not None and margin < settings["min_peak_margin"]:
        report["reasons"].append("competing timing peaks remain ambiguous")
    if best == 0 or best == len(score) - 1 or not valid[best - 1:best + 2].all():
        report["reasons"].append("best timing peak is at the usable-overlap boundary")
    report["status"] = "estimated" if not report["reasons"] else "unresolved"
    return report


def automatic_pair(pair, data_root, pose_root, settings):
    report = {key: pair[key] for key in ["id", "subject", "session", "task", "condition", "attempt", "reference_camera"]}
    report.update(status="unresolved", mode="automatic_estimate", settings=settings, configuration=pair, data_root=str(data_root), pose_root=str(pose_root), camera_maps={}, exports={}, reasons=[])
    report["assumptions"] = ["Signal-selected timing estimate; recording identity, camera geometry and timing accuracy are not independently validated."]
    report["imu_camera_maps"] = {}
    try:
        signals = {}
        condition = None
        for side, sensor in THIGH_SENSORS.items():
            for axis in "xyz":
                spec = dict(kind="gyro", sensor=sensor, axis=axis, sign=1)
                imu = read_imu(data_root / pair["imu_file"], spec, pair.get("imu_exclusions_s", []), settings)
                if condition is None:
                    condition = reviewed_condition(imu["path"], imu["attrs"], pair.get("condition_review"))
                for key in ["subject", "session", "task", "condition"]:
                    value = condition if key == "condition" else imu["attrs"][key]
                    if str(value) != str(pair[key]):
                        raise ValueError(f"IMU {key} differs from the candidate recording")
                signals[side, axis] = imu
        report.update(origin_us=imu["origin_us"], cut_elapsed_s=float(imu["times"][0]), imu_source=str(imu["path"]), imu_start_s=float(imu["times"][0]), imu_end_s=float(imu["times"][-1]))
        for camera, config in pair["cameras"].items():
            candidates = []
            try:
                for side in THIGH_SENSORS:
                    spec = dict(kind="thigh_velocity", side=side, sign=1)
                    try:
                        pose = read_pose(pose_root / config["pose_file"], spec, config.get("exclusions_s", []), settings, automatic=True)
                    except (ValueError, KeyError) as error:
                        candidates.append(dict(status="unresolved", reasons=[str(error)], signal=spec))
                        continue
                    for key, expected in [("subject", pair["subject"]), ("channel", camera), ("task", pair["task"])]:
                        actual = pose["metadata"].get(key)
                        actual = POSE_TASKS.get(actual, actual) if key == "task" else actual
                        if actual is not None and actual != expected:
                            raise ValueError(f"pose metadata {key} differs from the candidate recording")
                    condition = POSE_CONDITIONS.get(pose["metadata"].get("task"))
                    if condition is not None and condition != pair["condition"]:
                        raise ValueError("pose sway condition differs from the candidate recording")
                    for axis in "xyz":
                        for local in [False, True]:
                            mapping = fit_automatic(pose, signals[side, axis], settings, local=local)
                            mapping.update(signal=spec, imu_signal=dict(kind="gyro", sensor=THIGH_SENSORS[side], axis=axis, sign=mapping.get("sign", 1)), pose_source=str(pose["path"]), pose_start_s=float(pose["times"][0]), pose_end_s=float(pose["times"][-1]), pose_video_stat=pose["metadata"].get("source_video_stat"))
                            candidates.append(mapping)
                mapping = max(candidates, key=lambda row: (row["status"] == "estimated", row.get("correlation", -1)))
                alternatives = [row for row in candidates if "offset_s" in row and abs(row["offset_s"] - mapping.get("offset_s", 0)) >= settings["peak_separation_s"]]
                competing = any(row["status"] == "estimated" or (row.get("method") == mapping.get("method") and mapping["correlation"] - row["correlation"] < settings["min_peak_margin"]) for row in alternatives)
                if mapping["status"] == "estimated" and competing:
                    mapping["status"] = "unresolved"
                    mapping["reasons"].append("alternative thigh/axis signals support a different timing shift")
                report["imu_camera_maps"][camera] = dict(mapping, candidates=candidates)
            except (ValueError, KeyError, OSError) as error:
                report["imu_camera_maps"][camera] = dict(status="unresolved", reasons=[str(error)])
    except (ValueError, KeyError, OSError) as error:
        report["reasons"].append(str(error))
    return report


def add_automatic_provenance(reports, data_root):
    clips = {}
    for report in reports:
        for camera, mapping in report["imu_camera_maps"].items():
            config = report["configuration"]["cameras"][camera]
            source = config.get("source_video")
            if source is None or "pose_start_s" not in mapping:
                continue
            path = (data_root / source).resolve()
            if path not in clips:
                print(f"Checking source clip timing: {path.parent.name}/{path.name}...", flush=True)
                clips[path] = read_clip_provenance(path, data_root)
            mapping["provenance"] = clips[path]
            expected = mapping.get("pose_video_stat")
            actual = clips[path].get("clip_stat")
            if expected and actual and expected != actual:
                reason = "source video has changed since pose extraction"
                mapping.update(status="unresolved", reasons=mapping.get("reasons", []) + [reason], provenance=dict(clips[path], status="unresolved", reasons=[reason]))


def finish_automatic(report, data_root, pose_root, output, settings, estimate_only, orientations):
    pair = report["configuration"]
    maps = report["imu_camera_maps"]
    report.update(shared_camera_timeline=True, synchronized_cameras=list(pair["cameras"]))
    usable = {camera: mapping for camera, mapping in maps.items() if mapping["status"] == "estimated"}
    if not usable:
        unmatched = [mapping for mapping in maps.values() if mapping["status"] == "unmatched"]
        if unmatched:
            report["status"] = "unmatched"
            report["reasons"].append("the verified session clock places this IMU attempt outside the synchronized video clip")
        else:
            report["reasons"].extend(f"{camera}: {'; '.join(mapping['reasons'])}" for camera, mapping in maps.items())
        return
    reference_id = max(usable, key=lambda camera: (not usable[camera].get("approximate", False), usable[camera].get("correlation") or -1))
    reference_map = usable[reference_id]
    report.update(reference_camera=reference_id, imu_map=reference_map, timing_approximate=reference_map.get("approximate", False))
    for camera in pair["cameras"]:
        report["camera_maps"][camera] = dict(status="reference" if camera == reference_id else "shared", offset_s=0.0, rate=1.0, method="user_declared_synchronized_channels", reasons=[])
    report["status"] = "estimated"
    if estimate_only:
        return
    path = output / pair["id"] / "imu_aligned_estimated.h5"
    existing = path.exists() or path.is_symlink()
    try:
        if existing:
            raise FileExistsError(f"existing aligned output is protected: {path}")
        imu = read_imu(data_root / pair["imu_file"], reference_map["imu_signal"], pair.get("imu_exclusions_s", []), settings)
        config = pair["cameras"][reference_id]
        reference = read_pose(pose_root / config["pose_file"], reference_map["signal"], config.get("exclusions_s", []), settings, automatic=True)
        export = export_aligned(path, imu, reference, reference, reference_map, report["camera_maps"][reference_id], settings, report, orientations)
        report["exports"]["imu"] = dict(export, reference_camera=reference_id, synchronized_cameras=report["synchronized_cameras"])
    except (ValueError, KeyError, OSError) as error:
        if not existing and path.exists():
            path.unlink()
        report["status"] = "unresolved"
        report["reasons"].append(str(error))


def resolve_automatic_attempts(reports, settings):
    groups = {}
    for report in reports:
        pair = report["configuration"]
        maps = report["imu_camera_maps"]
        excluded = [camera for camera, mapping in maps.items() if mapping["status"] == "unmatched" and mapping.get("provenance", {}).get("status") == "auto_verified_clip_source" and mapping.get("session_transfer", {}).get("overlap_s") == 0]
        if excluded:
            for mapping in maps.values():
                if mapping["status"] == "estimated":
                    mapping.update(status="unmatched", reasons=["the verified session clock excludes this attempt on the synchronized video timeline"], shared_trial_exclusion_cameras=excluded)
        usable = [mapping for mapping in maps.values() if mapping["status"] == "estimated"]
        if usable:
            clips = tuple(sorted(str((Path(report["pose_root"]) / camera["pose_file"]).resolve()) for camera in pair["cameras"].values()))
            key = (pair["subject"], pair["session"], clips)
            groups.setdefault(key, []).append((report, max(mapping.get("correlation") if mapping.get("correlation") is not None else -1 for mapping in usable)))
    for candidates in groups.values():
        if len(candidates) < 2:
            continue
        ranked = sorted(candidates, key=lambda row: row[1], reverse=True)
        ambiguous = ranked[0][1] - ranked[1][1] < settings["min_peak_margin"]
        for report, score in ranked if ambiguous else ranked[1:]:
            for mapping in report["imu_camera_maps"].values():
                if mapping["status"] == "estimated":
                    mapping.update(status="unresolved", reasons=["multiple IMU attempts compete for this synchronized video trial" if ambiguous else "another IMU attempt matches this synchronized video trial more strongly"])


def process_pair(pair, data_root, output, history, settings, estimate_only=False, orientations=False, pose_root=None, automatic=False):
    pose_root = data_root if pose_root is None else pose_root
    if automatic:
        report = automatic_pair(pair, data_root, pose_root, settings)
        finish_automatic(report, data_root, pose_root, output, settings, estimate_only, orientations)
        return report
    report = {key: pair[key] for key in ["id", "subject", "session", "task", "condition", "attempt", "reference_camera"]}
    report.update(status="unresolved", settings=settings, configuration=pair, data_root=str(data_root), pose_root=str(pose_root), camera_maps={}, exports={}, reasons=[])
    report["mode"] = "reviewed"
    if pair.get("verified") is not True or not pair.get("match_notes") or not str(pair["attempt"]).strip():
        report["reasons"].append("verify subject, session, activity, condition and attempt; record match_notes")
        return report
    try:
        imu_path = (data_root / pair["imu_file"]).resolve()
        imu = read_imu(imu_path, pair["imu_signal"], pair.get("imu_exclusions_s", []), settings)
        condition = reviewed_condition(imu["path"], imu["attrs"], pair.get("condition_review"))
        for key in ["subject", "session", "task", "condition"]:
            value = condition if key == "condition" else imu["attrs"][key]
            if str(value) != str(pair[key]):
                raise ValueError(f"IMU {key} differs from the verified pair: {imu['attrs'][key]!r} versus {pair[key]!r}")
        report.update(imu_source=str(imu_path), raw_imu_source=str(imu["attrs"]["source_file"]), origin_us=imu["origin_us"], cut_elapsed_s=float(imu["times"][0]), fitting_quantity=imu["quantity"], fitting_units="rad/s")
        cameras = {}
        reference_id = pair["reference_camera"]
        for camera_id, config in pair["cameras"].items():
            try:
                if config.get("verified") is not True:
                    raise ValueError("verify the camera recording, participant identity and pose quality")
                pose = read_pose((pose_root / config["pose_file"]).resolve(), config["signal"], config.get("exclusions_s", []), settings)
                for key, expected in [("subject", pair["subject"]), ("task", pair["task"]), ("channel", camera_id)]:
                    actual = pose["metadata"].get(key)
                    actual = POSE_TASKS.get(actual, actual) if key == "task" else actual
                    if key in pose["metadata"] and actual != expected:
                        raise ValueError(f"pose metadata {key} differs from the verified pair")
                condition = POSE_CONDITIONS.get(pose["metadata"].get("task"))
                if condition is not None and condition != pair["condition"]:
                    raise ValueError("pose sway condition differs from the verified IMU trial")
                if pose["quantity"] != imu["quantity"]:
                    raise ValueError("camera and IMU signals must describe the same segment/joint angular velocity")
                cameras[camera_id] = pose
                report["camera_maps"][camera_id] = dict(status="reference" if camera_id == reference_id else "unresolved", offset_s=0.0, rate=1.0, pose_source=str(pose["path"]), smoothing=pose["smoothing"], reasons=[])
            except (ValueError, KeyError, OSError) as error:
                report["camera_maps"][camera_id] = dict(status="unresolved", reasons=[str(error)])
        if reference_id not in cameras:
            raise ValueError("reference camera is unresolved")
        if len({pose["path"] for pose in cameras.values()}) != len(cameras):
            raise ValueError("each camera must use its own pose recording")
        reference = cameras[reference_id]
        if "transfer" in pair:
            prior_origin = history[pair["transfer"]["pair_id"]]["origin_us"]
            source_delta = (imu["origin_us"] - prior_origin) / 1e6
            imu_map = transfer_map(pair["transfer"], history, pair, settings, source_delta, estimate_only=estimate_only)
        elif pair["task"] == "sway":
            raise ValueError("quiet sway requires a validated continuous-session transfer with verified clip boundaries")
        else:
            imu_map = estimate_map(reference, imu, pair, settings, estimate_only)
        report["imu_map"] = imu_map
        for camera_id, pose in cameras.items():
            if camera_id == reference_id:
                continue
            config = pair["cameras"][camera_id]
            try:
                if "transfer" in config:
                    transfer = config["transfer"]
                    mapping = transfer_map(transfer, history, pair, settings, transfer["source_start_delta_s"], camera_id, estimate_only)
                elif pair["task"] == "sway":
                    raise ValueError("quiet sway needs a separately validated camera transfer")
                else:
                    mapping = estimate_map(reference, pose, config, settings, estimate_only)
                report["camera_maps"][camera_id].update(mapping)
            except (ValueError, KeyError, OSError) as error:
                report["camera_maps"][camera_id].update(status="unresolved", reasons=[str(error)])
        if imu_map["status"] == "accepted" and not estimate_only:
            for camera_id, pose in cameras.items():
                mapping = report["camera_maps"][camera_id]
                if mapping["status"] not in {"accepted", "reference"}:
                    continue
                path = output / pair["id"] / camera_id / "imu_aligned.h5"
                existing = path.exists() or path.is_symlink()
                try:
                    if existing:
                        raise FileExistsError(f"existing aligned output is protected: {path}")
                    report["exports"][camera_id] = export_aligned(path, imu, pose, reference, imu_map, mapping, settings, report, orientations)
                except (ValueError, KeyError, OSError) as error:
                    if not existing and path.exists():
                        path.unlink()
                    mapping.update(status="unresolved", reasons=[str(error)])
        if imu_map["status"] == "unresolved":
            report["reasons"].extend(imu_map["reasons"])
        elif any(mapping["status"] == "unresolved" for mapping in report["camera_maps"].values()):
            report["status"] = "partial"
            report["reasons"].append("one or more camera maps remain unresolved")
        else:
            report["status"] = imu_map["status"]
    except (ValueError, KeyError, OSError) as error:
        report["reasons"].append(str(error))
    return report


def write_export_index(folder, reports):
    path = folder / "exports.csv"
    fields = ["pair_id", "subject", "reference_camera", "synchronized_cameras", "hdf5_path", "file_bytes", "frames", "valid_frames", "native_samples", "report_path"]
    rows = []
    for report in reports:
        for camera, export in report["exports"].items():
            data = Path(export["path"])
            channels = export.get("synchronized_cameras", [camera])
            reference = export.get("reference_camera", camera)
            rows.append(dict(pair_id=report["id"], subject=report["subject"], reference_camera=reference, synchronized_cameras=json.dumps(channels), hdf5_path=str(data), file_bytes=data.stat().st_size, frames=export["frames"], valid_frames=export["valid_frames"], native_samples=export["native_samples"], report_path=str(folder / report["id"] / "alignment.json")))
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=argparse.FileType("r", encoding="utf-8"), help="Generated candidate manifest; no manual JSON edits required for automatic estimates")
    parser.add_argument("--data-root", type=Path, help=f"IMU dataset root; overrides manifest data_root (fallback: {DEFAULT_DATA_ROOT})")
    parser.add_argument("--pose-root", type=Path, help="Pose dataset root; overrides manifest pose_root (default: data_root)")
    parser.add_argument("--output", type=Path, help="Save all subjects in one explicit output directory; existing outputs are protected")
    parser.add_argument("--reviewed", action="store_true", help="Require recorded verification and independent validation before exporting accepted alignments")
    parser.add_argument("--allow-approximate", action="store_true", help="Apply explicitly requested provisional fallback maps recorded in each pair; never independent validation")
    parser.add_argument("--estimate-only", action="store_true", help="Save estimates and diagnostics without accepting or exporting alignments")
    parser.add_argument("--orientations", action="store_true", help="Also interpolate body-to-world quaternions with Slerp")
    args = parser.parse_args()
    with args.manifest as handle:
        manifest = Path(handle.name).resolve()
        config = json.load(handle)
    settings = config["settings"]
    check_settings(settings)
    data_root = (args.data_root or manifest.parent / Path(config.get("data_root", DEFAULT_DATA_ROOT))).resolve(strict=True)
    pose_root = (args.pose_root or manifest.parent / Path(config.get("pose_root", data_root))).resolve(strict=True)
    output = args.output.resolve() if args.output else None
    pairs = config["pairs"]
    identifiers = [pair["id"] for pair in pairs]
    if not pairs or len(set(identifiers)) != len(identifiers):
        raise ValueError("provide at least one pair and a unique id for each pair")
    if args.reviewed and args.allow_approximate:
        parser.error("approximate fallback maps cannot be combined with independently reviewed alignment")
    automatic = not args.reviewed
    estimate_only = args.estimate_only
    run_name = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    outputs = {}
    for pair in pairs:
        for name in [pair["id"], pair["subject"], *pair["cameras"]]:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError("pair, subject and camera ids may contain only letters, numbers, underscores and hyphens")
        if pair["reference_camera"] not in pair["cameras"]:
            raise ValueError("reference_camera must be present in cameras")
        folder = output or data_root / pair["subject"] / "imu" / "alignedData"
        if automatic and output is None:
            folder = folder / run_name
        outputs[pair["id"]] = folder
        if (folder / pair["id"]).exists():
            raise FileExistsError(f"existing pair output is protected: {folder / pair['id']}; choose a new --output directory")
    for folder in dict.fromkeys(outputs.values()):
        if (folder / "summary.json").exists():
            raise FileExistsError(f"existing summary is protected: {folder / 'summary.json'}; choose a new --output directory")
        if (folder / "exports.csv").exists():
            raise FileExistsError(f"existing export index is protected: {folder / 'exports.csv'}; choose a new --output directory")
    history = {}
    if automatic:
        for pair in pairs:
            print(f"Fitting {pair['id']} across cameras, thighs, axes and motion windows...", flush=True)
            history[pair["id"]] = automatic_pair(pair, data_root, pose_root, settings)
        add_automatic_provenance(list(history.values()), data_root)
        transfer_automatic_sessions(list(history.values()), settings)
        resolve_automatic_attempts(list(history.values()), settings)
        if args.allow_approximate:
            apply_approximate_alignments(list(history.values()), settings)
            resolve_automatic_attempts(list(history.values()), settings)
    for pair in pairs:
        output = outputs[pair["id"]]
        if automatic:
            report = history[pair["id"]]
            finish_automatic(report, data_root, pose_root, output, settings, estimate_only, args.orientations)
        else:
            report = process_pair(pair, data_root, output, history, settings, estimate_only, args.orientations, pose_root)
        folder = output / pair["id"]
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "alignment.json").open("x") as handle:
            handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        history[pair["id"]] = report
        print(f"{pair['id']}: {report['status']} | {len(report['exports'])} sensor datasets | {'; '.join(report['reasons'])}")
        for export in report["exports"].values():
            print(f"  HDF5: {export['path']}", flush=True)
    rows = [dict(id=report["id"], subject=report["subject"], status=report["status"], reference_camera=report["reference_camera"], synchronized_cameras=report.get("synchronized_cameras", []), cameras=report.get("synchronized_cameras", list(report["exports"])), exports=report["exports"], report=str(outputs[report["id"]] / report["id"] / "alignment.json")) for report in history.values()]
    for folder in dict.fromkeys(outputs.values()):
        selected = [row for row in rows if outputs[row["id"]] == folder]
        index, count = write_export_index(folder, [history[row["id"]] for row in selected])
        summary = dict(manifest=str(manifest), data_root=str(data_root), pose_root=str(pose_root), estimate_only=estimate_only, mode="automatic_estimate" if automatic else "reviewed", dataset_layout="one_sensor_dataset_per_trial" if automatic else "per_camera", hdf5_files=count, export_index=str(index), pairs=selected)
        with (folder / "summary.json").open("x") as handle:
            handle.write(json.dumps(summary, indent=2) + "\n")
        print(f"Aligned HDF5 files: {count} | Data folder: {folder}")
        print(f"HDF5 file index: {index}")
        print(f"Reports: {folder / 'summary.json'}")
        if not count:
            print("No HDF5 files were written: --estimate-only was requested." if estimate_only else "No HDF5 files were written: no camera alignment passed the checks and export.")
    return int(any(row["status"] in {"unresolved", "partial"} for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
