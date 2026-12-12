"""Apply reviewed sway labels without changing the recorded sensor metadata."""

import hashlib
from pathlib import Path


def reviewed_condition(path, attrs, review):
    if not review:
        return str(attrs["condition"])
    if attrs["task"] != "sway" or review.get("status") != "corrected" or review.get("recorded_condition") != attrs["condition"]:
        raise ValueError("condition review does not match the recorded sway condition")
    if review.get("condition") not in {"eyes_open", "eyes_closed"} or not review.get("reviewer") or not review.get("evidence"):
        raise ValueError("condition correction requires a reviewer, evidence and an explicit sway condition")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != review.get("source_sha256"):
        raise ValueError("condition review source hash differs from the clean IMU recording")
    return review["condition"]
