"""Rashid 2025 signal processing plus declared local segmentation decisions.

Sections 3.3.1-2 do not give all boundary rules/thresholds or released classifiers.
This is an adaptation, not a reproduction of the full AI pipeline.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d

if __package__:
    from .algorithms import lowpass, runs
    from .published import empty_result, valid_blocks
else:
    from algorithms import lowpass, runs
    from published import empty_result, valid_blocks


PARAMETERS = dict(lowpass_hz=6.0, lowpass_order=4, baseline_hz=0.25, baseline_order=2, acc_rms_s=0.15, gyro_rms_s=0.2, early_s=1.5, acc_early_mad=2.0, acc_late_mad=2.25, gyro_mad=2.0, angle_window_s=1.0, turn_min_s=0.25, sitting_quiet_s=0.6, area_mad=2.0, turn_gap_s=0.2, transfer_gap_s=0.15, minimum_block_s=4.0)


def mad(values):
    return np.median(np.abs(values - np.median(values)))


def envelopes(t, acc, gyro, fs, parameters):
    p = parameters
    acc = lowpass(acc, fs, p["lowpass_hz"], int(p["lowpass_order"]))
    gyro = lowpass(gyro, fs, p["lowpass_hz"], int(p["lowpass_order"]))
    magnitude = np.linalg.norm(acc, axis=1)
    dynamic = magnitude - lowpass(magnitude, fs, p["baseline_hz"], int(p["baseline_order"]))
    acc_env = np.sqrt(np.maximum(0, uniform_filter1d(dynamic ** 2, max(1, round(p["acc_rms_s"] * fs)), mode="nearest")))
    gyro_env = np.sqrt(np.maximum(0, uniform_filter1d(np.sum(gyro ** 2, axis=1), max(1, round(p["gyro_rms_s"] * fs)), mode="nearest")))
    multiplier = np.where(t - t[0] <= p["early_s"], p["acc_early_mad"], p["acc_late_mad"])
    acc_threshold = np.median(acc_env) + multiplier * mad(acc_env)
    gyro_threshold = np.median(gyro_env) + p["gyro_mad"] * mad(gyro_env)
    area = uniform_filter1d(np.abs(gyro[:, 2]), max(1, round(p["angle_window_s"] * fs)), mode="nearest") * p["angle_window_s"]
    return acc_env, gyro_env, area, acc_threshold, gyro_threshold


def extract_rashid(trial, parameters=None):
    p = PARAMETERS | (parameters or {})
    result = empty_result(trial, "rashid_2025_adaptive_adaptation", p)
    result["provenance"] = dict(source="https://doi.org/10.3390/electronics14234650", fidelity="paper_based_adaptation_no_author_code_or_classifiers", preprocessing="6 Hz channel lowpass; magnitude minus 0.25 Hz second-order baseline; centered 150/200 ms RMS; unscaled MAD; native sample rate", published_parameters=["lowpass_hz", "baseline_hz", "baseline_order", "acc_rms_s", "gyro_rms_s", "early_s", "acc_early_mad", "acc_late_mad", "gyro_mad", "angle_window_s", "turn_min_s", "sitting_quiet_s"], adaptations=["6 Hz lowpass order 4 and zero-phase application are local choices", "Centered nearest-edge RMS and absolute corrected lumbar Z gyro for angle-area path are local choices", "Area threshold median+2 MAD; no unspecified early/late turn adjustment", "Merge candidate turns up to 0.2 s; retain at most two by integrated absolute Z rotation", "Rise is first acceleration activity before first turn; lowering is last activity followed by 0.6 s quiet", "Transfer activity merges up to 0.15 s; no separate unspecified deceleration-impulse rule", "Ambiguous/inactive internal intervals remain pause; never fill all gaps with walking", "Native 128 Hz and valid blocks replace smartphone common gyro timebase; no learned classifier"])
    n, fs = len(trial["t"]), trial["fs"]
    for lane in ("task", "turns", "posture"):
        result["lanes"][lane] = np.full(n, "unclassified", dtype="U32")
        result["processed"][lane] = np.zeros(n, bool)
    sensor = trial["sensors"]["6360"]["values"]
    for start, end in valid_blocks(trial, {"6360": ["Accelerometer", "Gyroscope"]}, p["minimum_block_s"]):
        t = trial["t"][start:end]
        acc, gyro, area, acc_th, gyro_th = envelopes(t, sensor["Accelerometer"][start:end], sensor["Gyroscope"][start:end], fs, p)
        active = acc > acc_th
        turn_mask = (gyro > gyro_th) | (area > np.median(area) + p["area_mad"] * mad(area))
        # Merges are local adaptations, recorded above and in the parameters.
        for a, b in runs(~turn_mask):
            if a and b < len(t) and (b - a) / fs <= p["turn_gap_s"]:
                turn_mask[a:b] = True
        turns = [(a, b) for a, b in runs(turn_mask) if (b - a) / fs >= p["turn_min_s"]]
        turns = sorted(sorted(turns, key=lambda pair: area[pair[0]:pair[1]].sum(), reverse=True)[:2])
        for a, b in runs(~active):
            if a and b < len(t) and (b - a) / fs <= p["transfer_gap_s"]:
                active[a:b] = True
        bouts = runs(active)
        rise = next(((a, b) for a, b in bouts if turns and b <= turns[0][0]), None)
        quiet = max(1, round(p["sitting_quiet_s"] * fs))
        lowers = [(a, b) for a, b in bouts if turns and a >= turns[0][1] and b + quiet <= len(t) and not active[b:b + quiet].any()]
        lower = lowers[-1] if lowers else None
        labels = np.full(len(t), "pause", dtype="U32")
        posture = np.full(len(t), "unclassified", dtype="U32")
        turn_labels = np.full(len(t), "no_turn", dtype="U32")
        if rise:
            labels[rise[0]:rise[1]] = "chair_rise"
            posture[rise[0]:rise[1]] = "rising"
        else:
            result["quality"].append("missing_chair_rise")
        if turns:
            a, b = turns[0]
            lo = rise[1] if rise else 0
            labels[lo:a][active[lo:a]] = "outward_walk"
            hi = turns[1][0] if len(turns) == 2 else lower[0] if lower else len(t)
            labels[b:hi][active[b:hi]] = "return_walk"
        else:
            result["quality"].append("missing_180_turn")
        for i, (a, b) in enumerate(turns):
            labels[a:b] = "180_turn" if i == 0 else "chair_turn_and_sit"
            turn_labels[a:b] = "turn"
            result["turns"].append(dict(start=start + a, end=start + b, direction="unknown", flags=["adaptive_candidate_angle_not_180_verified"]))
            for index, name in ((a, "turn_start"), (b, "turn_end")):
                result["events"].append(dict(index=start + index, event=name, side="", flags=["adaptation"]))
        if lower:
            labels[lower[0]:lower[1]] = "chair_turn_and_sit"
            posture[lower[0]:lower[1]] = "lowering"
        else:
            result["quality"].append("missing_chair_lowering")
        for phase, span in (("rising", rise), ("lowering", lower)):
            if span:
                a, b = span
                result["transitions"].append(dict(start=start + a, end=start + b, phase=phase, complete=False, flags=["posture_completion_not_established"]))
                for index, suffix in ((a, "start"), (b, "end")):
                    result["events"].append(dict(index=start + index, event=f"{phase}_{suffix}", side="", flags=["adaptation"]))
        for lane, values in (("task", labels), ("posture", posture), ("turns", turn_labels)):
            result["lanes"][lane][start:end] = values
            result["processed"][lane][start:end] = True
    result["quality"] = sorted(set(result["quality"]))
    return result
