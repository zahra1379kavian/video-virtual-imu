"""Independent video annotation templates and strict reference validation."""

import csv
from pathlib import Path

import numpy as np

if __package__:
    from .data import write_csv
else:
    from data import write_csv


FIELDS = {"reviewed_intervals.csv": ["review_id", "trial_id", "lane", "start_s", "end_s", "clock", "reviewer", "events_complete", "phases_complete", "event_types", "phase_types", "video_path", "pairing_verified", "alignment_verified", "alignment_uncertainty_s", "notes"]}
FIELDS["reference_events.csv"] = ["review_id", "event", "time_s", "uncertainty_s", "status", "rater", "notes"]
FIELDS["reference_phases.csv"] = ["review_id", "phase", "start_s", "end_s", "uncertainty_s", "status", "rater", "notes"]


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_templates(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, fields in FIELDS.items():
        path = directory / name
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite annotation work: {path}")
    for name, fields in FIELDS.items():
        write_csv(directory / name, [], fields)


def validate_plan(plan):
    splits = plan["participants"]
    if any(value not in ("development", "test") for value in splits.values()):
        raise ValueError("Every participant must have one development/test assignment")
    ids = [trial["trial_id"] for trial in plan["trials"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate trial IDs in comparison plan")
    for trial in plan["trials"]:
        if trial["subject"] not in splits or trial["split"] != splits[trial["subject"]]:
            raise ValueError("Participant split leakage or inconsistent trial assignment")


def finite_number(row, key):
    number = float(row[key])
    if not np.isfinite(number):
        raise ValueError(f"{key} must be finite")
    return number


def load_annotations(directory, plan):
    validate_plan(plan)
    trials = {trial["trial_id"]: trial for trial in plan["trials"]}
    reviews = read_csv(Path(directory) / "reviewed_intervals.csv")
    by_id = {}
    for row in reviews:
        key = row["review_id"]
        if not key or key in by_id or row["trial_id"] not in trials or not row["reviewer"]:
            raise ValueError("Reviews require unique IDs, known trials, and an independent reviewer")
        if row["clock"] not in ("clean", "video"):
            raise ValueError("Review clock must be clean or video")
        if row["lane"] not in ("left", "right", "task", "posture", "turns"):
            raise ValueError("Unknown comparison lane")
        row["start_s"], row["end_s"] = finite_number(row, "start_s"), finite_number(row, "end_s")
        if row["end_s"] <= row["start_s"]:
            raise ValueError("Review interval must have positive duration")
        trial = trials[row["trial_id"]]
        prefix = "video_" if row["clock"] == "video" else ""
        lo, hi = trial[prefix + "start_s"], trial[prefix + "end_s"]
        if lo is None or hi is None or row["start_s"] < lo - 1e-6 or row["end_s"] > hi + 1e-6:
            raise ValueError("Review is outside the saved trial clock bounds")
        for kind in ("events", "phases"):
            if row[kind + "_complete"] not in ("yes", "no"):
                raise ValueError("Review completeness must explicitly be yes or no")
        scored = row["events_complete"] == "yes" or row["phases_complete"] == "yes"
        if scored:
            required = row["clock"] == "video" and row["video_path"] and row["pairing_verified"] == "yes" and row["alignment_verified"] == "yes"
            if not required:
                raise ValueError("Scoring requires independent video review, verified pairing, and a verified shared clock map")
            row["alignment_uncertainty_s"] = finite_number(row, "alignment_uncertainty_s")
            if row["alignment_uncertainty_s"] < 0:
                raise ValueError("Alignment uncertainty must be nonnegative")
        for kind in ("event", "phase"):
            row[kind + "_types"] = [name for name in row[kind + "_types"].split(";") if name]
            if row[kind + "s_complete"] == "yes" and not row[kind + "_types"]:
                raise ValueError("Complete reviews must declare the fully reviewed event/phase types")
        row["events"], row["phases"] = [], []
        by_id[key] = row
    for i, first in enumerate(reviews):
        for second in reviews[i + 1:]:
            if (first["trial_id"], first["lane"]) != (second["trial_id"], second["lane"]):
                continue
            if first["clock"] != second["clock"] or max(first["start_s"], second["start_s"]) < min(first["end_s"], second["end_s"]):
                raise ValueError("Reviews of a trial/lane must share one clock and must not overlap; adjudicate raters separately")
    for kind in ("event", "phase"):
        seen = set()
        for item in read_csv(Path(directory) / f"reference_{kind}s.csv"):
            if item["review_id"] not in by_id:
                raise ValueError("Reference label has no reviewed interval")
            review = by_id[item["review_id"]]
            if review[kind + "s_complete"] != "yes" or item[kind] not in review[kind + "_types"]:
                raise ValueError("Reference label must belong to its declared complete review")
            if item["status"] != "confirmed" or not item["rater"]:
                raise ValueError("Uncertain/occluded references must be adjudicated or excluded by splitting the shared review interval")
            uncertainty = finite_number(item, "uncertainty_s")
            if uncertainty < 0:
                raise ValueError("Label uncertainty must be nonnegative")
            item["uncertainty_s"] = uncertainty
            keys = ("time_s",) if kind == "event" else ("start_s", "end_s")
            for key in keys:
                item[key] = finite_number(item, key)
            a, b = (item["time_s"], item["time_s"]) if kind == "event" else (item["start_s"], item["end_s"])
            if a < review["start_s"] or b > review["end_s"] or (kind == "event" and a >= review["end_s"]) or (kind == "phase" and b <= a):
                raise ValueError("Reference labels must lie inside their reviewed interval")
            identity = (item["review_id"], item[kind], a, b)
            if identity in seen:
                raise ValueError("Duplicate reference label")
            seen.add(identity)
            review[kind + "s"].append(item)
    for review in reviews:
        phases = sorted(review["phases"], key=lambda item: item["start_s"])
        if any(a["end_s"] > b["start_s"] for a, b in zip(phases[:-1], phases[1:])):
            raise ValueError("Overlapping phases belong in separate lanes (e.g. posture and turns)")
    return reviews
