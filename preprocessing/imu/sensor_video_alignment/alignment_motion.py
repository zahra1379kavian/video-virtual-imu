"""Automatic timing from local motion, allowing camera projection to change sign."""

import numpy as np
from scipy.signal import correlate, find_peaks


def fit_local_motion(reference, source, settings):
    """Fit prepared uniform signals using every eligible fixed-duration window."""
    tx, ty = reference["times"], source["times"]
    x, y = reference["values"], source["values"]
    mx, my = np.isfinite(x).astype(float), np.isfinite(y).astype(float)
    filled_x, filled_y = np.nan_to_num(x), np.nan_to_num(y)
    hz = settings["fit_hz"]
    width = max(3, int(np.ceil(settings["min_overlap_s"] * hz)))
    length = len(x) + len(y) - 1
    offsets = (np.arange(length) - len(y) + 1) / hz + tx[0] - ty[0]
    count = np.maximum(0, np.rint(correlate(mx, my, method="fft")))
    duration = min(np.ptp(tx), np.ptp(ty))
    overlap = np.minimum(tx[-1], ty[-1] + offsets) - np.maximum(tx[0], ty[0] + offsets)
    required = max(settings["min_overlap_s"] * hz, settings["min_coverage"] * min(mx.sum(), my.sum()))
    valid = (count >= required) & (overlap >= settings["min_coverage"] * duration)
    weighted, weights, support, possible = [np.zeros(length) for _ in range(4)]
    windows = []
    local_required = settings["min_coverage"] * width
    motion = settings["min_motion_rad_s"]
    for start in range(0, len(x) - width + 1, max(1, width // 2)):
        stop = start + width
        mask = mx[start:stop]
        observed = x[start:stop][mask.astype(bool)]
        if mask.sum() < local_required or observed.std() < motion:
            continue
        windows.append((start, stop))
        values = filled_x[start:stop]
        paired = np.maximum(0, np.rint(correlate(mask, my, method="fft")))
        safe = np.maximum(paired, 1)
        sx, sy = correlate(values, my, method="fft"), correlate(mask, filled_y, method="fft")
        covariance = correlate(values, filled_y, method="fft") - sx * sy / safe
        vx = np.maximum(0, correlate(values * values, my, method="fft") - sx * sx / safe)
        vy = np.maximum(0, correlate(mask, filled_y * filled_y, method="fft") - sy * sy / safe)
        usable = (paired >= local_required) & (vx / safe >= motion ** 2) & (vy / safe >= motion ** 2)
        local = np.clip(np.abs(covariance) / np.maximum(np.sqrt(vx * vy), 1e-12), 0, 1)
        target = slice(start, start + len(local))
        weighted[target] += np.where(usable, local * paired, 0)
        weights[target] += np.where(usable, paired, 0)
        support[target] += usable
        common = np.minimum(tx[stop - 1], ty[-1] + offsets) - np.maximum(tx[start], ty[0] + offsets)
        possible += common >= settings["min_coverage"] * (tx[stop - 1] - tx[start])
    report = dict(status="unresolved", model="offset", rate=1.0, method="local_motion_correlation", reasons=[])
    report["local_motion"] = dict(window_s=width / hz, step_s=max(1, width // 2) / hz, eligible_windows=len(windows), aggregation="sample-weighted mean absolute Pearson correlation over all eligible windows")
    valid &= (support >= 3) & (support >= settings["min_coverage"] * possible)
    scores = np.where(valid, weighted / np.maximum(weights, 1), -1)
    if not valid.any():
        report["reasons"].append("insufficient usable motion or coverage across at least three local windows")
        return report
    best = int(np.argmax(scores))
    offset, best_score = float(offsets[best]), float(scores[best])

    def evaluate(candidate):
        other = np.interp(tx - candidate, ty, y, left=np.nan, right=np.nan)
        full_mask = np.isfinite(x) & np.isfinite(other)
        common = min(tx[-1], ty[-1] + candidate) - max(tx[0], ty[0] + candidate)
        if full_mask.sum() < required or common < settings["min_coverage"] * duration:
            return None
        rows, available = [], 0
        for start, stop in windows:
            local_overlap = min(tx[stop - 1], ty[-1] + candidate) - max(tx[start], ty[0] + candidate)
            available += local_overlap >= settings["min_coverage"] * (tx[stop - 1] - tx[start])
            mask = full_mask[start:stop]
            if mask.sum() < local_required:
                continue
            a, b = x[start:stop][mask], other[start:stop][mask]
            if min(a.std(), b.std()) < motion:
                continue
            correlation = float(np.corrcoef(a, b)[0, 1])
            rows.append(dict(start_s=float(tx[start]), end_s=float(tx[stop - 1]), samples=int(mask.sum()), correlation=abs(correlation), sign=1 if correlation >= 0 else -1))
        if len(rows) < max(3, settings["min_coverage"] * available):
            return None
        score = float(np.average([row["correlation"] for row in rows], weights=[row["samples"] for row in rows]))
        return dict(score=score, rows=rows, coverage=float(full_mask.sum() / max(1, min(mx.sum(), my.sum()))), overlap_s=float(common))

    details = evaluate(offset)
    best_score = details["score"] if details is not None else -1
    for candidate in np.arange(offset - 1 / hz, offset + 1 / hz + settings["offset_step_s"] / 2, settings["offset_step_s"]):
        candidate_details = evaluate(candidate)
        if candidate_details is not None and candidate_details["score"] > best_score:
            offset, best_score, details = float(candidate), candidate_details["score"], candidate_details
    if details is None:
        report["reasons"].append("local timing peak does not retain sufficient interpolated coverage")
        return report
    peaks = list(find_peaks(scores)[0]) + [0, len(scores) - 1]
    competitors = [i for i in peaks if valid[i] and abs(offsets[i] - offset) >= settings["peak_separation_s"]]
    second = max(competitors, key=lambda i: scores[i]) if competitors else None
    margin = best_score - float(scores[second]) if second is not None else None
    signs = {row["sign"] for row in details["rows"]}
    dominant = max(details["rows"], key=lambda row: row["correlation"])["sign"]
    report.update(offset_s=offset, correlation=best_score, sign=dominant, coverage=details["coverage"], overlap_s=details["overlap_s"], peak_margin=margin)
    report["competing_peak"] = dict(offset_s=float(offsets[second]), correlation=float(scores[second])) if second is not None else None
    report["local_motion"].update(contributing_windows=len(details["rows"]), passing_windows=sum(row["correlation"] >= settings["min_correlation"] for row in details["rows"]), changing_projection_sign=len(signs) > 1, windows=details["rows"])
    if best_score < settings["min_correlation"]:
        report["reasons"].append("local motion correlation is below the configured threshold")
    if margin is not None and margin < settings["min_peak_margin"]:
        report["reasons"].append("competing local timing peaks remain ambiguous")
    if best == 0 or best == len(scores) - 1 or not valid[best - 1:best + 2].all():
        report["reasons"].append("best local timing peak is at the usable-overlap boundary")
    report["status"] = "estimated" if not report["reasons"] else "unresolved"
    return report
