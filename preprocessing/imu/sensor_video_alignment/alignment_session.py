"""Transfer automatic timing estimates between verified clips of one camera source."""

from collections import defaultdict
from copy import deepcopy
from itertools import combinations

import numpy as np


def fit_session_clock(anchors, settings):
    epoch = min(report["origin_us"] for report, camera, mapping in anchors)
    x = np.array([(report["origin_us"] - epoch) / 1e6 for report, camera, mapping in anchors])
    y = np.array([mapping["provenance"]["source_start_s"] + mapping["offset_s"] for report, camera, mapping in anchors])
    rates = np.array([mapping.get("rate", 1.0) for report, camera, mapping in anchors])
    span = float(np.ptp(x))
    assumed = len(anchors) < 2 or span < settings["min_drift_span_s"]
    rate = float(np.median(rates)) if assumed else float(np.dot(x - x.mean(), y - y.mean()) / np.dot(x - x.mean(), x - x.mean()))
    offset = float(np.mean(y - rate * x))
    residuals = y - offset - rate * x
    tolerance = max(settings["event_tolerance_ms"] / 1000, 1 / settings["fit_hz"], settings["offset_step_s"])
    reasons = []
    if not np.isfinite([rate, offset]).all() or rate <= 0 or abs(rate - 1) * 1e6 > settings["max_drift_ppm"] + 1e-6:
        reasons.append("shared-source clock drift exceeds the configured limit")
    if np.max(np.abs(residuals)) > tolerance:
        reasons.append("direct timing anchors disagree on a shared-source clock")
    rows = []
    for (report, camera, mapping), error in zip(anchors, residuals):
        rows.append(dict(pair_id=report["id"], camera=camera, origin_us=report["origin_us"], source_start_s=mapping["provenance"]["source_start_s"], offset_s=mapping["offset_s"], rate=mapping.get("rate", 1.0), correlation=mapping["correlation"], residual_s=float(error)))
    return dict(status="rejected" if reasons else "estimated", epoch_us=epoch, offset_s=offset, rate=rate, rate_assumed=assumed, drift_ppm=float((rate - 1) * 1e6), anchor_span_s=span, anchor_tolerance_s=tolerance, max_anchor_residual_s=float(np.max(np.abs(residuals))), anchors=rows, independently_validated=False, reasons=reasons)


def consensus_session_clock(anchors, settings):
    """Find a unique clock supported by the largest number of distinct clips."""
    clips = [mapping["provenance"]["source_start_s"] for report, camera, mapping in anchors]
    hypotheses = [(index,) for index in range(len(anchors))]
    hypotheses.extend((first, second) for first, second in combinations(range(len(anchors)), 2) if clips[first] != clips[second])
    candidates = {}
    for indices in hypotheses:
        clock = fit_session_clock([anchors[index] for index in indices], settings)
        if clock["status"] != "estimated":
            continue
        matching = []
        for index, (report, camera, mapping) in enumerate(anchors):
            elapsed = (report["origin_us"] - clock["epoch_us"]) / 1e6
            expected = clock["offset_s"] + clock["rate"] * elapsed
            observed = mapping["provenance"]["source_start_s"] + mapping["offset_s"]
            if abs(observed - expected) <= clock["anchor_tolerance_s"] + 1e-9:
                matching.append(index)
        clock = fit_session_clock([anchors[index] for index in matching], settings)
        if clock["status"] == "estimated":
            candidates[tuple(matching)] = clock
    if not candidates:
        return fit_session_clock(anchors, settings), set()
    score = max(len({clips[index] for index in indices}) for indices in candidates)
    winners = [(indices, clock) for indices, clock in candidates.items() if len({clips[index] for index in indices}) == score]
    combined = sorted({index for indices, clock in winners for index in indices})
    clock = fit_session_clock([anchors[index] for index in combined], settings)
    clock["consensus"] = dict(distinct_clips=score, direct_candidates=len(anchors), retained_anchors=len(combined), competing_clocks=len(winners))
    if len(winners) > 1 and clock["status"] != "estimated":
        clock["reasons"].append("equally supported incompatible shared-source clocks make the recording assignment ambiguous")
        return clock, set()
    return clock, set(combined)


def transfer_automatic_sessions(reports, settings):
    """Resolve direct conflicts and transfer timing within the identical source stream."""
    groups = defaultdict(list)
    for report in reports:
        if any(report.get(key) is None for key in ["subject", "session", "origin_us"]):
            continue
        for camera, mapping in report.get("imu_camera_maps", {}).items():
            provenance = mapping.get("provenance", {})
            if provenance.get("status") != "auto_verified_clip_source" or not provenance.get("source_file"):
                continue
            if not np.isfinite(provenance.get("source_start_s", np.nan)):
                continue
            key = (report["subject"], report["session"], camera, provenance["source_file"])
            groups[key].append((report, camera, mapping))
    for entries in groups.values():
        anchors = []
        for report, camera, mapping in entries:
            if mapping["status"] != "estimated" or mapping.get("method") == "shared_source_clock_transfer":
                continue
            if np.isfinite([mapping.get("offset_s", np.nan), mapping.get("rate", 1.0), mapping.get("correlation", np.nan)]).all():
                anchors.append((report, camera, mapping))
        if not anchors:
            continue
        clock, supported = consensus_session_clock(anchors, settings)
        for index, (report, camera, mapping) in enumerate(anchors):
            if clock["status"] == "estimated" and index in supported:
                continue
            reason = "direct motion timing is inconsistent with the shared-source clock consensus" if clock["status"] == "estimated" else "direct motion timing cannot resolve conflicting shared-source clock candidates"
            mapping["direct_clock_conflict"] = dict(offset_s=mapping["offset_s"], correlation=mapping["correlation"], reasons=[reason])
            mapping.update(status="unresolved", reasons=list(mapping.get("reasons", [])) + [reason])
        for report, camera, mapping in entries:
            if mapping["status"] != "unresolved":
                continue
            mapping["session_transfer"] = deepcopy(clock)
            if clock["status"] == "rejected":
                mapping["reasons"] = list(mapping.get("reasons", [])) + clock["reasons"]
                continue
            bounds = [report.get("imu_start_s", np.nan), report.get("imu_end_s", np.nan), mapping.get("pose_start_s", np.nan), mapping.get("pose_end_s", np.nan)]
            if not np.isfinite(bounds).all() or "signal" not in mapping or "imu_signal" not in mapping:
                mapping["session_transfer"].update(status="unresolved", reasons=["recording timestamps or export signal specifications are unavailable"])
                continue
            imu_start, imu_end, pose_start, pose_end = bounds
            x = (report["origin_us"] - clock["epoch_us"]) / 1e6
            offset = clock["offset_s"] + clock["rate"] * x - mapping["provenance"]["source_start_s"]
            common_start = max(pose_start, offset + clock["rate"] * imu_start)
            common_end = min(pose_end, offset + clock["rate"] * imu_end)
            overlap = max(0.0, common_end - common_start)
            duration = min(pose_end - pose_start, clock["rate"] * (imu_end - imu_start))
            coverage = overlap / duration if duration > 0 else 0.0
            diagnostics = mapping["session_transfer"]
            diagnostics.update(target_offset_s=float(offset), overlap_s=float(overlap), coverage=float(coverage))
            if overlap < settings["min_overlap_s"] or coverage < settings["min_coverage"]:
                reason = "shared-source clock places this IMU attempt outside sufficient coverage of the video clip"
                mapping.update(status="unmatched", reasons=list(mapping.get("reasons", [])) + [reason])
                diagnostics.update(status="unmatched", reasons=[reason])
                continue
            anchor_times = [(anchor["origin_us"] - clock["epoch_us"]) / 1e6 for anchor in clock["anchors"]]
            extrapolation = max(0.0, min(anchor_times) - x, x - max(anchor_times))
            drift_exposure = min(abs(x - time) for time in anchor_times) * settings["max_drift_ppm"] / 1e6
            diagnostics.update(extrapolation_s=float(extrapolation), configured_drift_exposure_s=float(drift_exposure), timing_uncertainty_s=None, correlation_is_inherited=True)
            diagnostics["assumptions"] = ["The verified source video and IMU timestamps share a continuous clock within this session.", "Anchor correlations are inherited; target motion and timing accuracy have not been independently validated.", "Timing uncertainty is unmeasured; configured_drift_exposure_s is a sensitivity bound from the configured drift limit, not a confidence interval."]
            if clock["rate_assumed"]:
                diagnostics["assumptions"].append("The clock rate is assumed from the anchors because they do not span enough time to estimate drift.")
            original = deepcopy({key: value for key, value in mapping.items() if key != "session_transfer"})
            for key in ["peak_margin", "competing_peak", "local_motion", "candidates", "search", "fit_window_s"]:
                mapping.pop(key, None)
            correlation = min(anchor["correlation"] for anchor in clock["anchors"])
            model = "offset_and_rate" if not clock["rate_assumed"] or clock["rate"] != 1.0 else "offset"
            mapping.update(status="estimated", model=model, method="shared_source_clock_transfer", offset_s=float(offset), rate=clock["rate"], correlation=correlation, correlation_is_inherited=True, coverage=float(coverage), overlap_s=float(overlap), independently_validated=False, reasons=[], original_fit=original)
    return reports
