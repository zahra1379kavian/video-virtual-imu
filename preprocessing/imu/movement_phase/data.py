"""Read cleaned signals and retain the existing IMU/video clock map."""

import csv
import json
from pathlib import Path

import h5py
import numpy as np


SENSOR_IDS = ("6360", "6306", "6307", "7450", "7464", "7469", "7452")


def read_trial(path):
    path = Path(path)
    with h5py.File(path, "r") as handle:
        aligned = "Native" in handle
        group = handle["Native"] if aligned else handle
        metadata = json.loads(handle.attrs.get("alignment_metadata", "{}"))
        attrs = dict(handle.attrs)
        clean_path = Path(attrs["imu_source"]) if aligned else path
        source_metadata_available = not aligned or clean_path.is_file()
        if aligned and source_metadata_available:
            with h5py.File(clean_path, "r") as source:
                attrs = dict(source.attrs) | attrs
        info = attrs | metadata
        time_us = group["Time"][:]
        if aligned:
            u = group["u"][:]
            t = u - float(attrs["cut_elapsed_s"])
            video_t = group["timestamps"][:]
            source_index = group["source_sample_index"][:]
        else:
            t = group["t"][:]
            video_t = np.full(len(t), np.nan)
            source_index = np.arange(len(t))
        if len(t) < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
            raise ValueError("At least three finite, strictly increasing native timestamps are required")
        if time_us.shape != t.shape or source_index.shape != t.shape or video_t.shape != t.shape:
            raise ValueError("Native sample indices and time arrays have different lengths")
        sensors = {}
        for sid in SENSOR_IDS:
            if sid not in group["Sensors"]:
                continue
            sensor = group["Sensors"][sid]
            values = {name: sensor[name][:] for name in ("Accelerometer", "Gyroscope", "Angles", "Orientation") if name in sensor}
            for name, array in values.items():
                columns = 3 if name in ("Accelerometer", "Gyroscope") else 4
                if array.shape != (len(t), columns):
                    raise ValueError(f"Sensor {sid}/{name} has an incompatible shape")
            valid = sensor["valid"][:] if "valid" in sensor else np.ones(len(t), bool)
            if valid.shape != t.shape:
                raise ValueError(f"Sensor {sid} validity mask has an incompatible shape")
            sensors[sid] = dict(values=values, attrs=dict(sensor.attrs), valid=valid)
        valid = group["valid"][:] if "valid" in group else np.ones(len(t), bool)
        if valid.shape != t.shape:
            raise ValueError("Native validity mask has an incompatible shape")
        frames = {name: handle[f"Frames/{name}"][:] for name in ("frame_index", "timestamps", "imu_query_u", "valid") if aligned and f"Frames/{name}" in handle}
    configuration = metadata.get("configuration", {})
    independently_validated = metadata.get("independently_validated", False)
    quality = []
    if aligned and not independently_validated:
        quality.append("alignment_not_independently_validated")
    if not source_metadata_available:
        quality.append("clean_source_metadata_unavailable")
    status = info.get("status", configuration.get("imu_status", "unknown"))
    if status != "valid":
        quality.append(f"source_status:{status}")
    sensor_quality = []
    for sid, sensor in sensors.items():
        for key in ("frame_ok", "quiet_ok"):
            if not sensor["attrs"].get(key, True):
                flag = f"{sid}:{key}=false"
                sensor_quality.append(flag)
                if info.get("task") != "sway" or sid == "6360":
                    quality.append(flag)
    return dict(path=path, clean_path=clean_path, t=t, video_t=video_t, time_us=time_us, source_index=source_index, sensors=sensors, valid=valid, frames=frames, fs=1 / np.median(np.diff(t)), subject=info.get("subject", "unknown"), task=info.get("task", "unknown"), condition=info.get("condition", "unknown"), posture=info.get("quiet_posture", "unknown"), status=status, alignment=metadata, quality=quality, sensor_quality=sensor_quality, attrs=attrs)


def discover_trials(subject_dir, stage="aligned", alignment_run="latest", camera=None):
    root = subject_dir / "imu" / ("alignedData" if stage == "aligned" else "cleanData")
    if stage == "clean":
        return sorted(root.glob("*.h5"))
    runs = sorted(p for p in root.glob("run_*") if p.is_dir())
    if alignment_run != "latest":
        root = root / alignment_run
    elif runs:
        root = runs[-1]
    files = {}
    for path in sorted(root.rglob("*.h5")):
        with h5py.File(path, "r") as handle:
            if "Native/Sensors" not in handle:
                continue
            metadata = json.loads(handle.attrs.get("alignment_metadata", "{}"))
            reference = metadata.get("reference_camera")
            shared = handle.attrs.get("shared_camera_timeline", False)
            if camera and not shared and path.parent.name != camera:
                continue
            if not camera and not shared and reference and path.parent.name != reference:
                continue
            key = str(handle.attrs.get("imu_source", metadata.get("id", path.parent)))
            if key in files:
                raise ValueError(f"Multiple aligned files for {key}; select --camera or a specific --alignment-run")
            files[key] = path
    return sorted(files.values())


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")
