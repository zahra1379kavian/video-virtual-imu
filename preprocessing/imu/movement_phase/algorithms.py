"""Explicitly adapted research candidates; these are not validated cohort labels.

See README.md for sources, physical definitions, and implementation differences.
All filters start from corrected unfiltered native signals. Times are in seconds.
"""

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.spatial.transform import Rotation


PARAMETERS = dict(turn_low_deg_s=5.0, turn_peak_deg_s=15.0, turn_gap_s=0.5, turn_min_deg=90.0, turn_tolerance_deg=60.0, thigh_standing_deg=20.0, thigh_seated_deg=30.0, thigh_excursion_deg=12.0, thigh_boundary_deg=3.0, trunk_rate_deg_s=8.0, gait_gap_s=0.8, gait_rate_deg_s=20.0, max_stride_s=4.0, min_stride_s=0.35, sway_rate_deg_s=15.0, sway_acc_deviation=2.0)
METHODS = dict(walk="romijnders_2021_shank_adaptation", sit_to_stand="lumbar_thigh_transition_adaptation", turn_360="pham_2017_heading_adaptation", tug="declared_multisensor_composite", sway="recorded_condition_standing_window_qc")
GAIT_METHODS = dict(shank="romijnders_2021_shank_adaptation", shank_foot="shank_seeded_foot_gyro_contacts_v1", foot_baseline="custom_foot_threshold_baseline")
GAIT_SENSORS = dict(shank="7450;7464", shank_foot="7450;7464;7469;7452", foot_baseline="7469;7452")


def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def close_gaps(mask, max_gap):
    result = mask.copy()
    for a, b in runs(~mask):
        if a > 0 and b < len(mask) and b - a <= max_gap:
            result[a:b] = True
    return result


def lowpass(values, fs, cutoff, order=4):
    return sosfiltfilt(butter(order, cutoff, fs=fs, output="sos"), values, axis=0)


def signal(trial, sid, name):
    return trial["sensors"][sid]["values"][name]


def heading_turns(trial, parameters, minimum=None):
    # Diagram 2A: find heading-rate runs, merge hesitations, and retain large enough turns.
    t, fs = trial["t"], trial["fs"]
    yaw = np.degrees(np.unwrap(np.radians(signal(trial, "6360", "Angles")[:, 2])))
    yaw = lowpass(yaw, fs, 1.5)
    rate = np.gradient(yaw, t)
    low, peak = parameters["turn_low_deg_s"], parameters["turn_peak_deg_s"]
    pieces = []
    for sign in (1, -1):
        for a, b in runs(sign * rate > low):
            angle = float(yaw[b - 1] - yaw[a])
            if np.max(sign * rate[a:b]) >= peak and abs(angle) >= 10:
                pieces.append(dict(start=a, end=b, sign=sign, angle_deg=angle, hesitations=[]))
    merged = []
    for item in sorted(pieces, key=lambda row: row["start"]):
        previous = merged[-1] if merged else None
        if previous and previous["sign"] == item["sign"] and t[item["start"]] - t[previous["end"] - 1] <= parameters["turn_gap_s"]:
            a, b = previous["end"], item["start"]
            reversal = abs(float(yaw[b] - yaw[max(0, a - 1)]))
            if reversal <= 0.1 * min(abs(previous["angle_deg"]), abs(item["angle_deg"])):
                previous["hesitations"].append((a, b))
                previous["end"] = item["end"]
                previous["angle_deg"] = float(yaw[item["end"] - 1] - yaw[previous["start"]])
                continue
        merged.append(item)
    minimum = parameters["turn_min_deg"] if minimum is None else minimum
    result = []
    for item in merged:
        if abs(item["angle_deg"]) < minimum:
            continue
        item["direction"] = "left" if item.pop("sign") > 0 else "right"
        item["flags"] = []
        if t[item["end"] - 1] - t[item["start"]] > 10:
            item["flags"].append("outside_published_10s_duration")
        if item["start"] == 0 or item["end"] == len(t):
            item["flags"].append("boundary_truncated")
        result.append(item)
    return result


def thigh_inclination(trial):
    """Angle of the saved standing-reference axis to world vertical, not quiet Z."""
    values = []
    for sid in ("6306", "6307"):
        if sid not in trial["sensors"]:
            continue
        sensor = trial["sensors"][sid]
        attrs = sensor["attrs"]
        if not attrs.get("standing_ref_file"):
            raise ValueError(f"Sensor {sid} has no standing reference; seated/upright posture is unresolved")
        pitch, roll = np.radians([attrs["quiet_pitch_vs_standing_deg"], attrs["quiet_roll_vs_standing_deg"]])
        axis = np.array([-np.sin(pitch) * np.cos(roll), -np.sin(roll) * np.cos(pitch), np.cos(pitch) * np.cos(roll)])
        axis /= np.linalg.norm(axis)
        quaternion = signal(trial, sid, "Orientation")[:, [1, 2, 3, 0]]
        vertical = Rotation.from_quat(quaternion).apply(axis)[:, 2]
        values.append(np.degrees(np.arccos(np.clip(vertical, -1, 1))))
    return lowpass(np.mean(values, axis=0), trial["fs"], 2.5)


def posture_phases(trial, parameters):
    # Diagram 2B: label posture by thigh angle and transitions between angle extrema.
    t, fs = trial["t"], trial["fs"]
    theta = thigh_inclination(trial)
    pitch = lowpass(signal(trial, "6360", "Angles")[:, 0], fs, 2.5)
    trunk_rate = np.gradient(pitch, t)
    seated, standing = parameters["thigh_seated_deg"], parameters["thigh_standing_deg"]
    labels = np.full(len(t), "unclassified", dtype="U32")
    labels[theta >= seated] = "seated"
    labels[theta <= standing] = "standing"
    prominence = parameters["thigh_excursion_deg"]
    highs, _ = find_peaks(theta, prominence=prominence, distance=max(1, round(0.25 * fs)))
    lows, _ = find_peaks(-theta, prominence=prominence, distance=max(1, round(0.25 * fs)))
    anchors = sorted(set([0, len(t) - 1, *highs, *lows]))
    transitions = []
    for a, b in zip(anchors[:-1], anchors[1:]):
        delta = float(theta[b] - theta[a])
        if abs(delta) < prominence:
            continue
        sign = np.sign(delta)
        margin = min(parameters["thigh_boundary_deg"], 0.15 * abs(delta))
        start = a + int(np.flatnonzero(sign * (theta[a:b + 1] - theta[a]) >= margin)[0])
        end = a + int(np.flatnonzero(sign * (theta[b] - theta[a:b + 1]) <= margin)[0]) + 1
        search = max(a, start - round(0.6 * fs))
        quiet = np.flatnonzero(np.abs(trunk_rate[search:start]) < parameters["trunk_rate_deg_s"])
        start = search + int(quiet[-1]) + 1 if len(quiet) else search
        if transitions:
            start = max(start, transitions[-1]["end"])
        phase = "rising" if delta < 0 else "lowering"
        origin = "seated" if theta[a] >= seated else "standing" if theta[a] <= standing else "uncertain"
        complete = (theta[b] <= standing and origin == "seated") if delta < 0 else (theta[b] >= seated and origin == "standing")
        flags = [] if complete else ["partial_attempt"]
        if b == len(t) - 1 and abs(np.gradient(theta, t)[b]) > 4:
            flags.append("boundary_truncated")
        transitions.append(dict(start=start, end=end, phase=phase, origin_posture=origin, complete=bool(complete), excursion_deg=abs(delta), flags=flags))
        labels[start:end] = phase
    return labels, transitions, theta


def gait_candidates(trial, parameters, method="shank"):
    # Diagram 2C: use movement strength for walking bouts and gyro peaks for step events.
    t, fs = trial["t"], trial["fs"]
    movement = np.zeros(len(t), bool)
    contacts, quality = {}, []
    positions = (("left", "7450"), ("right", "7464")) if method in ("shank", "shank_foot") else (("left", "7469"), ("right", "7452"))
    for side, sid in positions:
        if sid not in trial["sensors"]:
            quality.append(f"missing_{side}_{method}_sensor")
            continue
        gyro = lowpass(np.degrees(signal(trial, sid, "Gyroscope")), fs, 10)
        envelope = lowpass(np.linalg.norm(gyro, axis=1), fs, 3)
        active = envelope > parameters["gait_rate_deg_s"]
        movement |= close_gaps(active, round(parameters["gait_gap_s"] * fs))
        if method in ("shank", "shank_foot"):
            rate = sosfiltfilt(butter(1, 0.15, btype="highpass", fs=fs, output="sos"), gyro[:, 1])
            threshold = max(5.0, 0.1 * abs(float(np.min(rate))))
            peaks, _ = find_peaks(-rate, height=threshold, distance=max(1, round(0.3 * fs)), prominence=threshold)
            if method == "shank_foot":
                foot = "7469" if side == "left" else "7452"
                if foot not in trial["sensors"]:
                    quality.append(f"missing_{side}_foot_contact_sensor")
                    contacts[side] = []
                    continue
                rate = lowpass(np.degrees(signal(trial, foot, "Gyroscope")), fs, 10)[:, 1]
                threshold = max(5.0, 0.1 * abs(float(np.min(rate))))
                maxima, _ = find_peaks(rate, height=threshold, prominence=threshold)
                slope = np.gradient(rate, t)
            else:
                maxima, _ = find_peaks(rate, height=0)
            strides = []
            for mid in peaks:
                before = maxima[(maxima < mid) & (t[mid] - t[maxima] <= 0.7)]
                after = maxima[(maxima > mid) & (t[maxima] - t[mid] <= 0.7)]
                if len(before) and len(after) and active[mid]:
                    tc, ic = int(before[-1]), int(after[0])
                    if method == "shank_foot":
                        # Foot push-off peak precedes swing; impact onset precedes the contact-rate peak.
                        ic = int(mid + np.argmax(slope[mid:ic + 1]))
                        if not tc < mid < ic or strides and tc <= strides[-1]["ic"]:
                            continue
                    strides.append(dict(tc=tc, mid=int(mid), ic=ic))
        else:
            rate = np.abs(gyro[:, 1])
            scale = float(np.percentile(rate, 85))
            active = close_gaps(rate > max(38, 0.23 * scale), round(0.1 * fs))
            strides = [dict(tc=int(a), mid=int(a + np.argmax(rate[a:b])), ic=int(b)) for a, b in runs(active) if 0.16 * fs <= b - a <= 0.85 * fs and b < len(t) and np.max(rate[a:b]) > max(90, 0.55 * scale)]
        contacts[side] = strides
        if not strides:
            quality.append(f"no_{side}_contact_candidates")
    return movement, contacts, quality


def gait_labels(trial, contacts, task, parameters):
    # Diagram 2C: label stance and swing only between ordered contacts during straight walking.
    labels, events, cycles = {}, [], []
    for side, strides in contacts.items():
        lane = np.full(len(task), "unclassified", dtype="U32")
        seen = set()
        for stride in strides:
            for key, name in (("tc", "TC"), ("mid", "mid_swing"), ("ic", "IC")):
                index = stride[key]
                if (index, name) not in seen:
                    events.append(dict(index=index, event=name, side=side, flags=[] if task[index] == "straight_walking" else ["outside_straight_walking"]))
                    seen.add((index, name))
        for first, second in zip(strides[:-1], strides[1:]):
            a, b, c = first["ic"], second["tc"], second["ic"]
            if not a < b < c:
                continue
            duration = trial["t"][c] - trial["t"][a]
            flags = []
            if not parameters["min_stride_s"] <= duration <= parameters["max_stride_s"]:
                flags.append("stride_duration_outside_configured_range")
            if not np.all(task[a:c + 1] == "straight_walking"):
                flags.append("cycle_crosses_turn_pause_or_task_boundary")
            cycles.append(dict(side=side, ic=a, tc=b, next_ic=c, eligible=not flags, flags=flags))
            if not flags:
                lane[a:b] = "stance"
                lane[b:c] = "swing"
        labels[side] = lane
    return labels, events, cycles


def turn_labels(trial, turns):
    labels = np.full(len(trial["t"]), "no_turn", dtype="U32")
    events = []
    for item in turns:
        labels[item["start"]:item["end"]] = f"{item['direction']}_turn"
        events.extend([dict(index=item["start"], event="turn_start", side=item["direction"], flags=item["flags"]), dict(index=item["end"], event="turn_end", side=item["direction"], flags=item["flags"])])
    return labels, events


def detect_block(trial, parameters, gait_method):
    task, n = trial["task"], len(trial["t"])
    result = dict(lanes={}, events=[], turns=[], transitions=[], cycles=[], quality=[])
    labels = np.full(n, "unclassified", dtype="U32")
    if task == "sway":
        # Diagram 2D: retain recorded standing periods outside gross-motion windows.
        condition = trial["condition"]
        known = condition in ("eyes_open", "eyes_closed")
        label = f"standing_{condition}" if known else "standing_condition_unknown"
        if not known:
            result["quality"].append("unknown_eye_condition")
        gyro = lowpass(np.degrees(signal(trial, "6360", "Gyroscope")), trial["fs"], 3.5)
        acc = lowpass(signal(trial, "6360", "Accelerometer"), trial["fs"], 3.5)
        bad = (np.linalg.norm(gyro, axis=1) > parameters["sway_rate_deg_s"]) | (np.abs(np.linalg.norm(acc, axis=1) - 9.80665) > parameters["sway_acc_deviation"])
        bad = binary_dilation(bad, iterations=max(1, round(0.2 * trial["fs"])))
        labels[~bad] = label
        if np.any(bad):
            result["quality"].append("sway_window_contains_gross_motion")
    if task in ("walk", "tug", "turn_360"):
        turns = heading_turns(trial, parameters, minimum=45 if task == "turn_360" else None)
        result["turns"] = turns
        turn_lane, turn_events = turn_labels(trial, turns)
        result["lanes"]["turns"] = turn_lane
        result["events"].extend(turn_events)
    if task in ("walk", "tug"):
        movement, contacts, quality = gait_candidates(trial, parameters, gait_method)
        result["quality"].extend(quality)
    if task == "walk":
        labels[:] = "pause"
        labels[movement] = "straight_walking"
        indices = np.flatnonzero(movement)
        if len(indices):
            a, b = int(indices[0]), int(indices[-1]) + 1
            labels[:a] = "standing_before"
            labels[b:] = "standing_after"
            edge = round(0.25 * trial["fs"])
            labels[a:min(a + edge, b)] = "gait_start"
            labels[max(a, b - edge):b] = "gait_stop"
            result["events"].extend([dict(index=a, event="gait_start", side="", flags=[]), dict(index=b, event="gait_stop", side="", flags=[])])
        else:
            labels[:] = "standing"
            result["quality"].append("no_walking_bout")
        for item in turns:
            complete = abs(abs(item["angle_deg"]) - 180) <= parameters["turn_tolerance_deg"]
            labels[item["start"]:item["end"]] = "180_turn" if complete else "other_turn"
        legs, events, cycles = gait_labels(trial, contacts, labels, parameters)
        result["lanes"].update({f"{side}_{gait_method}": values for side, values in legs.items()})
        result["events"].extend(events)
        result["cycles"] = cycles
        if not any(item["eligible"] for item in cycles):
            result["quality"].append("no_complete_straight_gait_cycles")
    if task == "turn_360":
        labels[:] = "standing"
        for item in turns:
            item["complete"] = 'boundary_truncated' not in item['flags'] and abs(abs(item["angle_deg"]) - 360) <= parameters["turn_tolerance_deg"]
            if not item["complete"]:
                item["flags"].append("incomplete_or_excess_rotation")
            labels[item["start"]:item["end"]] = f"{item['direction']}_turn"
        if turns:
            labels[:turns[0]["start"]] = "standing_before"
            labels[turns[-1]["end"]:] = "standing_after"
            for first, second in zip(turns[:-1], turns[1:]):
                labels[first["end"]:second["start"]] = "inter_turn_transition"
        if [item["direction"] for item in turns] != ["right", "left"]:
            result["quality"].append("turn_sequence_differs_from_right_then_left")
    if task in ("sit_to_stand", "tug"):
        posture, transitions, theta = posture_phases(trial, parameters)
        if task == "tug":
            middle = turns[0] if turns else None
            final_turn = turns[-1] if len(turns) >= 2 else None
            selected = []
            for item in transitions:
                rising = item["phase"] == "rising" and item["origin_posture"] == "seated"
                after_middle = not middle or item["start"] >= middle["end"]
                near_seated = theta[item["end"] - 1] >= parameters["thigh_seated_deg"] - parameters["thigh_boundary_deg"]
                at_chair = final_turn and item["start"] >= final_turn["start"]
                lowering = item["phase"] == "lowering" and after_middle and (item["complete"] or near_seated or at_chair)
                if rising or lowering:
                    selected.append(item)
                else:
                    posture[item["start"]:item["end"]] = "standing"
            transitions = selected
        result["transitions"] = transitions
        if not transitions:
            result["quality"].append("no_postural_transitions")
        result["lanes"]["posture"] = posture
        for item in transitions:
            result["events"].extend([dict(index=item["start"], event=f"{item['phase']}_start", side="", flags=item["flags"]), dict(index=item["end"], event=f"{item['phase']}_end", side="", flags=item["flags"])])
        if task == "sit_to_stand":
            labels = posture.copy()
        else:
            labels = tug_labels(trial, posture, transitions, turns, movement, result, parameters)
    result["lanes"]["task"] = labels
    return result


def tug_labels(trial, posture, transitions, turns, movement, result, parameters):
    labels = np.full(len(posture), "pause", dtype="U32")
    labels[posture == "seated"] = "seated"
    rise = next((item for item in transitions if item["phase"] == "rising"), None)
    lower = next((item for item in reversed(transitions) if item["phase"] == "lowering"), None)
    start = rise["end"] if rise else 0
    finish = lower["start"] if lower else len(labels)
    if rise:
        labels[rise["start"]:rise["end"]] = "chair_rise"
    else:
        result["quality"].append("missing_chair_rise")
    middle = next((item for item in turns if item["start"] >= start and item["start"] < finish and abs(abs(item["angle_deg"]) - 180) <= parameters["turn_tolerance_deg"]), None)
    if middle:
        outward = movement.copy()
        outward[:start] = False
        outward[middle["start"]:] = False
        labels[outward] = "outward_walk"
        labels[middle["start"]:middle["end"]] = "180_turn"
        final = next((item for item in reversed(turns) if item["start"] >= middle["end"]), None)
        return_end = min(finish, final["start"]) if final else finish
        returning = movement.copy()
        returning[:middle["end"]] = False
        returning[return_end:] = False
        labels[returning] = "return_walk"
        if final:
            end = max(final["end"], lower["end"]) if lower else final["end"]
            labels[final["start"]:end] = "chair_turn_and_sit" if lower else "chair_turn"
    else:
        result["quality"].append("missing_180_turn")
        labels[start:finish][movement[start:finish]] = "walking_unassigned"
    if lower:
        labels[lower["start"]:lower["end"]] = "chair_turn_and_sit"
    else:
        result["quality"].append("missing_chair_lowering")
    for phase in ("outward_walk", "return_walk"):
        if not np.any(labels == phase):
            result["quality"].append(f"missing_{phase}")
    return labels


def extract(trial, parameters=None, gait_method="shank_foot"):
    parameters = PARAMETERS | (parameters or {})
    task = trial["task"]
    if gait_method not in GAIT_METHODS:
        raise ValueError(f"Unsupported gait method: {gait_method}")
    if task != "walk" and gait_method == "shank_foot":
        gait_method = "shank"
    if task not in METHODS:
        raise ValueError(f"Unsupported task: {task}")
    required = {"6360": ["Accelerometer", "Gyroscope"] if task == "sway" else ["Accelerometer", "Gyroscope", "Angles"]}
    if task in ("sit_to_stand", "tug"):
        thighs = [sid for sid in ("6306", "6307") if sid in trial["sensors"]]
        if not thighs:
            raise ValueError("At least one thigh sensor with a standing reference is required")
        required.update({sid: ["Orientation"] for sid in thighs})
    if task in ("walk", "tug"):
        ids = GAIT_SENSORS[gait_method].split(";")
        required.update({sid: ["Gyroscope"] for sid in ids if sid in trial["sensors"]})
        activity_ids = ("7450", "7464") if gait_method in ("shank", "shank_foot") else ("7469", "7452")
        if not any(sid in trial["sensors"] for sid in activity_ids):
            raise ValueError(f"No {gait_method} sensors are available for walking-bout detection")
    valid = trial["valid"].copy()
    for sid, names in required.items():
        if sid not in trial["sensors"]:
            raise ValueError(f"Missing required sensor {sid}")
        sensor = trial["sensors"][sid]
        valid &= sensor["valid"]
        for name in names:
            if name not in sensor["values"]:
                raise ValueError(f"Missing required signal {sid}/{name}")
            valid &= np.isfinite(sensor["values"][name]).all(axis=1)
        if "Orientation" in names:
            valid &= np.linalg.norm(sensor["values"]["Orientation"], axis=1) > 0
    result = dict(lanes={"task": np.full(len(valid), "unclassified", dtype="U32")}, events=[], turns=[], transitions=[], cycles=[], quality=list(trial["quality"]), parameters=parameters, method=METHODS[task], gait_method=gait_method, processed={})
    if task == "walk":
        result.update(method=GAIT_METHODS[gait_method], gait_sensors=GAIT_SENSORS[gait_method])
    gaps = np.flatnonzero(np.diff(trial["t"]) > 1.5 / trial["fs"]) + 1
    segments = sorted(set([0, len(valid), *gaps]))
    blocks = [(a + start, a + end) for a, b in zip(segments[:-1], segments[1:]) for start, end in runs(valid[a:b])]
    for a, b in blocks:
        if b - a < max(32, trial["fs"] * 0.75):
            continue
        block = trial | {"t": trial["t"][a:b], "sensors": {sid: sensor | {"values": {name: value[a:b] for name, value in sensor["values"].items()}} for sid, sensor in trial["sensors"].items()}}
        found = detect_block(block, parameters, gait_method)
        for name, values in found["lanes"].items():
            if name not in result["lanes"]:
                result["lanes"][name] = np.full(len(valid), "unclassified", dtype="U32")
            if name not in result["processed"]:
                result["processed"][name] = np.zeros(len(valid), bool)
            result["processed"][name][a:b] = True
            result["lanes"][name][a:b] = values
        for key in ("events", "turns", "transitions", "cycles"):
            for item in found[key]:
                for field in ("index", "start", "end", "ic", "tc", "next_ic"):
                    if field in item:
                        item[field] += a
                if "hesitations" in item:
                    item["hesitations"] = [(start + a, end + a) for start, end in item["hesitations"]]
                result[key].append(item)
        result["quality"].extend(found["quality"])
    for key in ("turns", "transitions"):
        result["quality"].extend(flag for item in result[key] for flag in item["flags"])
    if task in ("sit_to_stand", "tug") and len(thighs) == 1:
        result["quality"].append("posture_uses_one_thigh")
    if len(gaps) or not valid.all():
        result["quality"].append("native_gaps_or_invalid_samples_preserved")
    if not blocks or not np.any(result["lanes"]["task"] != "unclassified"):
        result["quality"].append("no_classified_task_samples")
    result["quality"] = sorted(set(result["quality"]))
    result["events"] = [dict(index=0, event="trial_start", side="", flags=[]), *result["events"], dict(index=len(valid), event="trial_end", side="", flags=[])]
    return result
