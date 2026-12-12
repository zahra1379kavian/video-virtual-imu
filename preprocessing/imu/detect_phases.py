#!/usr/bin/env python3
"""Detect IMU movement phases and plot every clean trial for one subject.

Run after preprocess_imu.py. Outputs are separate from the clean HDF5 files so
reviewed boundaries can be edited without changing the source signals.
"""

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

DEFAULT_PREPROCESSED = Path(
    "/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/"
    "Zahra-Thesis-Data/fall_datasets/preprocessed"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "tmp/data_information/outputs/phase_visualization"
COLORS = {
    "gait_start": "#c77d00", "straight_walking": "#3a86a8", "180_turn": "#8d5aaf",
    "gait_stop": "#d88900", "standing_before": "#8c9aa3", "right_turn": "#e16b49",
    "inter_turn_transition": "#c2a25c", "left_turn": "#6671cb", "standing_after": "#8c9aa3",
    "seated": "#8593a2", "rising": "#e39b37", "standing": "#4caa79",
    "lowering": "#b66bac", "chair_rise": "#e39b37", "outward_walk": "#3a86a8",
    "return_walk": "#31a790", "chair_turn_and_sit": "#b66bac",
    "standing_eyes_open": "#4caa79", "standing_eyes_closed": "#6671cb",
    "stance": "#4caa79", "swing": "#e39b37", "unclassified": "#c3c8cb",
}


def runs(mask):
    edge = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def close_gaps(mask, max_gap):
    out = mask.copy()
    gaps = runs(~mask)
    for start, end in gaps:
        if start and end < len(mask) and end - start <= max_gap:
            out[start:end] = True
    return out


def smooth(x, fs, seconds):
    return gaussian_filter1d(x.astype(float), max(1, fs * seconds))


def yaw_rate(yaw, t, fs):
    return np.gradient(smooth(yaw, fs, 0.12), t)


def intervals(labels, t, lane):
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    dt = np.median(np.diff(t))
    return [dict(lane=lane, phase=str(labels[a]), start_s=round(float(t[a]), 3),
                 end_s=round(float(t[b]) if b < len(t) else float(t[-1] + dt), 3))
            for a, b in zip(edges[:-1], edges[1:])]


def turn_bouts(yaw, t, fs, threshold=25, min_angle=90):
    rate = yaw_rate(yaw, t, fs)
    out = []
    for sign, direction in ((1, "left"), (-1, "right")):
        active = close_gaps(sign * rate > threshold, round(0.35 * fs))
        for a, b in runs(active):
            if b - a >= 0.45 * fs and sign * (yaw[b - 1] - yaw[a]) >= min_angle:
                out.append((a, b, direction))
    return sorted(out)


def gait_swings(gyro_y, fs, permitted):
    rate = smooth(np.abs(np.degrees(gyro_y)), fs, 0.035)
    scale = np.percentile(rate[permitted], 85) if np.any(permitted) else 0
    active = close_gaps((rate > max(38, 0.23 * scale)) & permitted, round(0.10 * fs))
    swings = np.zeros(len(rate), bool)
    for a, b in runs(active):
        if 0.16 * fs <= b - a <= 0.85 * fs and np.max(rate[a:b]) > max(90, 0.55 * scale):
            swings[a:b] = True
    return swings


def walk_phases(tr):
    t, fs, s = tr["t"], tr["fs"], tr["sensors"]
    yaw = s["6360"]["angles"][:, 2]
    turns = turn_bouts(yaw, t, fs)
    task = np.full(len(t), "straight_walking", dtype="U32")
    for a, b, _ in turns:
        task[a:b] = "180_turn"
    allowed = task == "straight_walking"
    legs = {}
    for side, sid in (("left", "7469"), ("right", "7452")):
        legs[side] = gait_swings(s[sid]["gyro"][:, 1], fs, allowed)
    movement = legs["left"] | legs["right"]
    if np.any(movement):
        first, last = np.flatnonzero(movement)[[0, -1]]
        task[:first] = "gait_start"
        task[last + 1:] = "gait_stop"
    events = []
    leg_labels = {}
    for side, swings in legs.items():
        labels = np.full(len(t), "unclassified", dtype="U16")
        labels[task == "straight_walking"] = "stance"
        labels[swings & (task == "straight_walking")] = "swing"
        leg_labels[side] = labels
        for a, b in runs(swings & (task == "straight_walking")):
            events.extend([dict(event="toe_off", side=side, time_s=round(float(t[a]), 3)),
                           dict(event="foot_contact", side=side,
                                time_s=round(float(t[min(b, len(t) - 1)]), 3))])
    return task, leg_labels, events


def turn_360_phases(tr):
    t, fs = tr["t"], tr["fs"]
    yaw = tr["sensors"]["6360"]["angles"][:, 2]
    bouts = turn_bouts(yaw, t, fs, threshold=20, min_angle=110)
    task = np.full(len(t), "unclassified", dtype="U32")
    if len(bouts) >= 2:
        (a, b, first), (c, d, second) = bouts[:2]
        task[:a] = "standing_before"
        task[a:b] = f"{first}_turn"
        task[b:c] = "inter_turn_transition"
        task[c:d] = f"{second}_turn"
        task[d:] = "standing_after"
    return task, {}, []


def sit_to_stand_phases(tr):
    t, fs, s = tr["t"], tr["fs"], tr["sensors"]
    thigh = smooth((s["6306"]["angles"][:, 3] + s["6307"]["angles"][:, 3]) / 2, fs, 0.09)
    peaks, _ = find_peaks(thigh, height=35, prominence=22, distance=round(1.25 * fs))
    lows, _ = find_peaks(-thigh, prominence=22, distance=round(1.0 * fs))
    lows = [i for i in lows if thigh[i] < 23]
    if len(peaks) and (not len(lows) or lows[-1] < peaks[-1]):
        tail = peaks[-1] + round(0.6 * fs)
        if tail < len(t):
            low = tail + np.argmin(thigh[tail:])
            if thigh[peaks[-1]] - thigh[low] > 22:
                lows.append(low)
    anchors = sorted([(0, "standing" if tr["posture"] == "standing" else "seated")]
                     + [(i, "seated") for i in peaks] + [(i, "standing") for i in lows])
    task = np.full(len(t), anchors[0][1], dtype="U16")
    for (a, state), (b, next_state) in zip(anchors[:-1], anchors[1:]):
        if state == next_state:
            continue
        delta = thigh[b] - thigh[a]
        start = a + np.flatnonzero((thigh[a:b + 1] - thigh[a]) * np.sign(delta) >= 8)[0]
        end = a + np.flatnonzero((thigh[a:b + 1] - thigh[b]) * np.sign(delta) >= -8)[0] + 1
        task[start:end] = "lowering" if next_state == "seated" else "rising"
        task[end:] = next_state
    return task, {}, []


def tug_phases(tr):
    t, fs, s = tr["t"], tr["fs"], tr["sensors"]
    yaw = s["6360"]["angles"][:, 2]
    bouts = turn_bouts(yaw, t, fs, threshold=20, min_angle=100)
    task = np.full(len(t), "unclassified", dtype="U32")
    if len(bouts) >= 2:
        (a, b, _), (c, _, _) = bouts[:2]
        thigh = smooth((s["6306"]["angles"][:, 3] + s["6307"]["angles"][:, 3]) / 2, fs, 0.12)
        rise_end = np.flatnonzero(thigh[:a] > 55)
        rise_end = rise_end[0] if len(rise_end) else round(2.0 * fs)
        task[:rise_end] = "chair_rise"
        task[rise_end:a] = "outward_walk"
        task[a:b] = "180_turn"
        task[b:c] = "return_walk"
        task[c:] = "chair_turn_and_sit"
    return task, {}, []


def read_trial(path):
    with h5py.File(path) as f:
        s = {}
        for sid in ("6360", "6306", "6307", "7469", "7452"):
            g = f["Sensors"][sid]
            s[sid] = {"gyro": g["Filtered/Gyroscope"][:], "angles": g["Filtered/Angles"][:],
                      "acc": g["Filtered/Accelerometer"][:]}
        return dict(path=path, t=f["t"][:], fs=float(f.attrs["fs_hz"]), sensors=s,
                    subject=f.attrs["subject"], task=f.attrs["task"], condition=f.attrs["condition"],
                    status=f.attrs["status"], posture=f.attrs["quiet_posture"])


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_trial(tr, task, legs, output):
    t, s, kind = tr["t"], tr["sensors"], tr["task"]
    nrows = 4 if kind == "walk" else 2
    fig, axes = plt.subplots(nrows, 1, figsize=(18, 8 if kind == "walk" else 6),
                             sharex=True, gridspec_kw={"height_ratios": [3, 2, 2, 1] if kind == "walk" else [4, 1]})
    lumbar = s["6360"]
    if kind in ("walk", "turn_360", "tug"):
        axes[0].plot(t, yaw_rate(lumbar["angles"][:, 2], t, tr["fs"]),
                     color="#243c55", lw=1, label="Lumbar yaw rate (°/s)")
        axes[0].set_ylabel("Yaw rate (°/s)")
    elif kind == "sit_to_stand":
        thigh = (s["6306"]["angles"][:, 3] + s["6307"]["angles"][:, 3]) / 2
        axes[0].plot(t, thigh, color="#243c55", lw=1, label="Mean thigh inclination (°)")
        axes[0].plot(t, lumbar["angles"][:, 0], color="#d07a28", lw=0.8, alpha=0.8,
                     label="Lumbar pitch (°)")
        axes[0].set_ylabel("Angle (°)")
    else:
        axes[0].plot(t, lumbar["acc"][:, 0], color="#243c55", lw=0.8,
                     label="Lumbar forward acceleration (m/s²)")
        axes[0].plot(t, lumbar["acc"][:, 1], color="#d07a28", lw=0.8,
                     label="Lumbar left acceleration (m/s²)")
        axes[0].set_ylabel("Acceleration (m/s²)")
    if kind == "tug":
        thigh = (s["6306"]["angles"][:, 3] + s["6307"]["angles"][:, 3]) / 2
        twin = axes[0].twinx()
        twin.plot(t, thigh, color="#d07a28", lw=0.8, alpha=0.8, label="Mean thigh inclination (°)")
        twin.set_ylabel("Thigh inclination (°)")
        twin.legend(loc="upper left", fontsize=8)
    for row, side, sid in ((1, "left", "7469"), (2, "right", "7452")) if kind == "walk" else ():
        axes[row].plot(t, np.degrees(s[sid]["gyro"][:, 1]), color="#34475a", lw=0.55,
                       label=f"{side.title()} foot sagittal rate")
        axes[row].set_ylabel(f"{side.title()} foot\ngyro Y (°/s)")
    lanes = [("task", task)] + [(side, legs[side]) for side in ("left", "right") if side in legs]
    band = axes[-1]
    for lane_no, (lane, labels) in enumerate(lanes):
        for item in intervals(labels, t, lane):
            band.broken_barh([(item["start_s"], item["end_s"] - item["start_s"])],
                             (lane_no + 0.08, 0.8), facecolors=COLORS[item["phase"]], edgecolors="none")
    band.set_yticks(np.arange(len(lanes)) + 0.5, ["Task"] + [x.title() + " foot" for x in legs])
    band.set_ylim(len(lanes), 0)
    band.set_xlabel("Time from task start (s)")
    band.set_xlim(float(t[0]), float(t[-1]))
    for ax in axes[:-1]:
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", fontsize=8)
    phases = list(dict.fromkeys(task))
    if legs:
        phases += ["stance", "swing", "unclassified"]
    fig.legend([Patch(facecolor=COLORS[p]) for p in phases], [p.replace("_", " ") for p in phases],
               loc="lower center", ncol=min(6, len(phases)), bbox_to_anchor=(0.5, 0.0), fontsize=8)
    fig.suptitle(f"{tr['subject']} · {kind.replace('_', ' ')} · {tr['condition']} · {tr['path'].stem}\n"
                 "Automatic IMU phase candidates", fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    fig.savefig(output / "phases.png", dpi=170)
    plt.close(fig)


def plot_gait_detail(tr, task, legs, output):
    t, s = tr["t"], tr["sensors"]
    straight = next((r for r in intervals(task, t, "task") if r["phase"] == "straight_walking"), None)
    if straight is None:
        return
    left = straight["start_s"]
    right = min(straight["end_s"], left + 8)
    keep = (t >= left) & (t <= right)
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    for ax, (side, sid) in zip(axes, (("left", "7469"), ("right", "7452"))):
        ax.plot(t[keep], np.degrees(s[sid]["gyro"][keep, 1]), color="#243c55", lw=1)
        for item in intervals(legs[side], t, side):
            if item["phase"] in ("stance", "swing") and item["end_s"] > left and item["start_s"] < right:
                ax.axvspan(max(item["start_s"], left), min(item["end_s"], right),
                           color=COLORS[item["phase"]], alpha=0.22, lw=0)
        ax.set_ylabel(f"{side.title()} foot gyro Y (°/s)")
        ax.grid(alpha=0.2)
    axes[-1].set_xlim(left, right)
    axes[-1].set_xlabel("Time from task start (s)")
    fig.legend([Patch(facecolor=COLORS[p], alpha=0.35) for p in ("stance", "swing")],
               ["Stance", "Swing"], loc="lower center", ncol=2)
    fig.suptitle(f"{tr['subject']} · first straight walking segment · left and right foot phase candidates")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(output / "gait_detail.png", dpi=170)
    plt.close(fig)


def plot_walking_stages(tr, task, legs, output):
    t, s = tr["t"], tr["sensors"]
    stages = intervals(task, t, "task")
    first_turn = next((item for item in stages if item["phase"] == "180_turn"), None)
    left = float(t[0])
    right = min(float(t[-1]), first_turn["end_s"] + 2 if first_turn else left + 14)
    keep = (t >= left) & (t <= right)
    fig, axes = plt.subplots(4, 1, figsize=(15, 8), sharex=True,
                             gridspec_kw={"height_ratios": [0.45, 1.2, 2, 2], "hspace": 0.15})
    names = {"gait_start": "Gait start", "straight_walking": "Walking", "180_turn": "180° turn"}
    for item in stages:
        start, end = max(item["start_s"], left), min(item["end_s"], right)
        if end <= start:
            continue
        phase = item["phase"]
        axes[0].broken_barh([(start, end - start)], (0, 1), facecolors=COLORS[phase])
        if end - start >= 0.7:
            axes[0].text((start + end) / 2, 0.5, names.get(phase, phase.replace("_", " ")),
                         ha="center", va="center", color="white", fontsize=9, weight="bold")
    axes[0].set_ylim(0, 1)
    axes[0].set_yticks([])
    axes[0].tick_params(axis="x", bottom=False, labelbottom=False)
    for spine in axes[0].spines.values():
        spine.set_visible(False)

    rate = yaw_rate(s["6360"]["angles"][:, 2], t, tr["fs"])
    axes[1].plot(t[keep], rate[keep], color="#243c55", lw=1.2)
    axes[1].set_ylabel("Lumbar yaw rate (°/s)")
    for ax, (side, sid) in zip(axes[2:], (("left", "7469"), ("right", "7452"))):
        for item in intervals(legs[side], t, side):
            start, end = max(item["start_s"], left), min(item["end_s"], right)
            if item["phase"] in ("stance", "swing") and end > start:
                ax.axvspan(start, end, color=COLORS[item["phase"]], alpha=0.22, lw=0)
        ax.plot(t[keep], np.degrees(s[sid]["gyro"][keep, 1]), color="#243c55", lw=0.9)
        ax.set_ylabel(f"{side.title()} foot gyro Y (°/s)")
    for ax in axes[1:]:
        ax.grid(alpha=0.2)
    axes[-1].set_xlim(left, right)
    axes[-1].set_xlabel("Time from task start (s)")
    fig.legend([Patch(facecolor=COLORS[p], alpha=0.35) for p in ("stance", "swing")],
               ["Stance", "Swing"], loc="lower center", ncol=2)
    fig.suptitle(f"{tr['subject']} · walking stages · first 180° turn\nAutomatic IMU phase candidates")
    fig.subplots_adjust(left=0.13, right=0.97, top=0.89, bottom=0.13, hspace=0.15)
    fig.savefig(output / "walking_stages.png", dpi=170)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subject", default="003", help="Subject number, default 003")
    ap.add_argument("--preprocessed", type=Path, default=DEFAULT_PREPROCESSED)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args()
    subject = f"Sub{int(args.subject):03d}"
    files = sorted((args.preprocessed / subject / "imu" / "cleanData").glob("*.h5"))
    if not files:
        ap.error(f"No clean IMU HDF5 trials for {subject}")
    root = args.output / subject
    root.mkdir(parents=True, exist_ok=True)
    summary = []
    for path in files:
        tr = read_trial(path)
        if tr["task"] == "walk":
            task, legs, events = walk_phases(tr)
        elif tr["task"] == "turn_360":
            task, legs, events = turn_360_phases(tr)
        elif tr["task"] == "sit_to_stand":
            task, legs, events = sit_to_stand_phases(tr)
        elif tr["task"] == "tug":
            task, legs, events = tug_phases(tr)
        else:
            label = "standing_eyes_closed" if tr["condition"] == "eyes_closed" else "standing_eyes_open"
            task, legs, events = np.full(len(tr["t"]), label, dtype="U32"), {}, []
        out = root / path.stem
        out.mkdir(parents=True, exist_ok=True)
        rows = intervals(task, tr["t"], "task")
        for side, labels in legs.items():
            rows.extend(intervals(labels, tr["t"], f"{side}_foot"))
        write_csv(out / "phase_intervals.csv", rows, ["lane", "phase", "start_s", "end_s"])
        events = [dict(event="trial_start", side="", time_s=round(float(tr["t"][0]), 3))] + events
        events.append(dict(event="trial_end", side="", time_s=round(float(tr["t"][-1]), 3)))
        write_csv(out / "events.csv", sorted(events, key=lambda x: x["time_s"]),
                  ["event", "side", "time_s"])
        if tr["task"] == "walk":
            plot_walking_stages(tr, task, legs, out)
            plot_gait_detail(tr, task, legs, out)
            (out / "phases.png").unlink(missing_ok=True)
        else:
            plot_trial(tr, task, legs, out)
        summary.append(dict(file=path.name, task=tr["task"], condition=tr["condition"],
                            status=tr["status"], duration_s=round(float(tr["t"][-1]), 3),
                            task_phases=len([r for r in rows if r["lane"] == "task"]),
                            turns=sum(r["phase"] in ("180_turn", "right_turn", "left_turn",
                                                       "chair_turn_and_sit")
                                      for r in rows if r["lane"] == "task"),
                            foot_contacts=sum(e["event"] == "foot_contact" for e in events),
                            unclassified_s=round(sum(r["end_s"] - r["start_s"] for r in rows
                                                     if r["lane"] == "task" and r["phase"] == "unclassified"), 3)))
        print(f"{path.name}: {summary[-1]['task_phases']} task intervals, {summary[-1]['turns']} turns, "
              f"{summary[-1]['foot_contacts']} foot contacts")
    write_csv(root / "summary.csv", summary, list(summary[0]))
    print(f"Wrote phase plots and CSVs to {root}")


if __name__ == "__main__":
    main()
