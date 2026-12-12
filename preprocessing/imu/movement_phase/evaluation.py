"""Common interval-based scoring; detector agreement is never called accuracy."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_events(reference, predicted, tolerance):
    """Maximum-cardinality one-to-one matching, then minimum absolute timing error."""
    a, b = np.asarray(reference, float), np.asarray(predicted, float)
    if not len(a) or not len(b):
        return []
    difference = np.abs(a[:, None] - b[None, :])
    penalty = (min(len(a), len(b)) + 1) * (tolerance + 1)
    rows, cols = linear_sum_assignment(np.where(difference <= tolerance, difference, penalty))
    return [(int(i), int(j)) for i, j in zip(rows, cols) if difference[i, j] <= tolerance]


def error_summary(values):
    values = np.asarray(values, float)
    if not len(values):
        return dict(n=0, bias_s=None, mae_s=None, rmse_s=None, loa_low_s=None, loa_high_s=None)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else None
    return dict(n=len(values), bias_s=mean, mae_s=float(np.abs(values).mean()), rmse_s=float(np.sqrt(np.mean(values ** 2))), loa_low_s=mean - 1.96 * sd if sd is not None else None, loa_high_s=mean + 1.96 * sd if sd is not None else None)


def event_metrics(reference, predicted, tolerance):
    pairs = match_events(reference, predicted, tolerance)
    tp, fp, fn = len(pairs), len(predicted) - len(pairs), len(reference) - len(pairs)
    errors = [predicted[j] - reference[i] for i, j in pairs]
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None, timing=error_summary(errors), timing_errors_s=errors)


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def interval_duration(intervals):
    return sum(end - start for start, end in merge_intervals(intervals))


def intersection_duration(first, second):
    a, b = merge_intervals(first), merge_intervals(second)
    i, j, total = 0, 0, 0.0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def clip_intervals(intervals, start, end):
    return [(max(a, start), min(b, end)) for a, b in intervals if a < end and b > start]


def phase_metrics(reference, predicted, start, end, match_iou=0.1):
    """Temporal IoU on all support; duration errors only for matched uncensored phases."""
    a = clip_intervals(reference, start, end)
    b = clip_intervals(predicted, start, end)
    intersection = intersection_duration(a, b)
    union = interval_duration(a) + interval_duration(b) - intersection
    # Boundary-censored intervals still contribute to IoU, never to timing/duration errors.
    full_a = [(lo, hi) for lo, hi in reference if start < lo and hi < end]
    full_b = [(lo, hi) for lo, hi in predicted if start < lo and hi < end]
    pairs = []
    if full_a and full_b:
        overlaps = np.array([[max(0, min(y, v) - max(x, u)) / (max(y, v) - min(x, u)) for u, v in full_b] for x, y in full_a])
        penalty = min(len(full_a), len(full_b)) + 1
        rows, cols = linear_sum_assignment(np.where(overlaps >= match_iou, 1 - overlaps, penalty))
        pairs = [(i, j) for i, j in zip(rows, cols) if overlaps[i, j] >= match_iou]
    onset = [full_b[j][0] - full_a[i][0] for i, j in pairs]
    offset = [full_b[j][1] - full_a[i][1] for i, j in pairs]
    durations = [(full_b[j][1] - full_b[j][0]) - (full_a[i][1] - full_a[i][0]) for i, j in pairs]
    return dict(iou=intersection / union if union else None, intersection_s=intersection, union_s=union, matched_phases=len(pairs), missed_phases=len(full_a) - len(pairs), extra_phases=len(full_b) - len(pairs), censored_reference=len(a) - len(full_a), censored_prediction=len(b) - len(full_b), onset=error_summary(onset), offset=error_summary(offset), duration=error_summary(durations), onset_errors_s=onset, offset_errors_s=offset, duration_errors_s=durations)


def output_disagreement(first, second, start, end, tolerance):
    event_rows, phase_rows = [], []
    common_events = set(first["event_types"]) & set(second["event_types"])
    for name in sorted(common_events):
        a = [item["time_s"] for item in first["events"] if item["event"] == name and start <= item["time_s"] < end]
        b = [item["time_s"] for item in second["events"] if item["event"] == name and start <= item["time_s"] < end]
        pairs = match_events(a, b, tolerance)
        delta = [abs(a[i] - b[j]) for i, j in pairs]
        event_rows.append(dict(event=name, first_count=len(a), second_count=len(b), unmatched_first=len(a) - len(pairs), unmatched_second=len(b) - len(pairs), mean_absolute_difference_s=float(np.mean(delta)) if delta else None))
    common_phases = set(first["phase_types"]) & set(second["phase_types"])
    for name in sorted(common_phases):
        a = clip_intervals([(p["start_s"], p["end_s"]) for p in first["phases"] if p["phase"] == name], start, end)
        b = clip_intervals([(p["start_s"], p["end_s"]) for p in second["phases"] if p["phase"] == name], start, end)
        difference = interval_duration(a) + interval_duration(b) - 2 * intersection_duration(a, b)
        phase_rows.append(dict(phase=name, symmetric_difference_s=difference, reviewed_fraction=difference / (end - start)))
    status = "compared" if common_events or common_phases else "no_common_label_definitions"
    return dict(events=event_rows, phases=phase_rows, status=status, interpretation="output_disagreement_only_not_accuracy")


def participant_metrics(rows, kind):
    """Aggregate within people; never treat repeated events as independent participants."""
    groups = {}
    for row in rows:
        if row["status"] == "scored":
            key = tuple(row[name] for name in ("subject", "split", "method", "lane", "label"))
            groups.setdefault(key, []).append(row)
    output = []
    for key, group in sorted(groups.items()):
        summary = dict(zip(("subject", "split", "method", "lane", "label"), key))
        summary["review_count"] = len(group)
        if kind == "event":
            tp, fp, fn = [sum(row[name] for row in group) for name in ("tp", "fp", "fn")]
            errors = [value for row in group for value in row["timing_errors_s"]]
            summary.update(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None, timing=error_summary(errors))
        else:
            for name in ("intersection_s", "union_s", "matched_phases", "missed_phases", "extra_phases", "censored_reference", "censored_prediction"):
                summary[name] = sum(row[name] for row in group)
            summary["iou"] = summary["intersection_s"] / summary["union_s"] if summary["union_s"] else None
            for name in ("onset", "offset", "duration"):
                summary[name] = error_summary([value for row in group for value in row[name + "_errors_s"]])
        output.append(summary)
    return output
