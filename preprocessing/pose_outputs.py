"""Publish checked pose outputs inside their existing clip directory."""

import json
from pathlib import Path


PIPELINE_VERSION = "rtmw-reviewed-uniform-time-v1"
OUTPUT_FILES = ["pose_raw.h5", "pose_clean.h5", "overlay.mp4", "tracks.csv", "track_edits.csv", "qc.json", "metadata.json"]


def same_source_video(recorded, current):
    paths = [Path(recorded), Path(current)]
    if paths[0].resolve() == paths[1].resolve():
        return True
    roots = [Path("/mnt/TeamShare"), Path("/Volumes/McKeownLab")]
    relative = []
    for path in paths:
        root = next((root for root in roots if path.is_relative_to(root)), None)
        if root is None:
            return False
        relative.append(path.relative_to(root))
    return relative[0] == relative[1]


def pending_path(folder, name):
    path = Path(name)
    return folder / f".{path.stem}.pending{path.suffix}"


def publish_outputs(folder, names, metadata_name="metadata.json", marker_name=".pose_publish.json"):
    names = [name for name in names if name != metadata_name] + [metadata_name]
    missing = [name for name in names if not pending_path(folder, name).is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot publish incomplete pose results: {missing}")
    marker = folder / marker_name
    marker.write_text(json.dumps({"files": names}) + "\n")
    for name in names:
        pending_path(folder, name).replace(folder / name)
    marker.unlink()
