#!/usr/bin/env python3
"""Extract candidate phases for all five tasks from cleaned native IMU signals.

Example: python preprocessing/imu/movement_phase/extract_phases.py --subjects 001
Defaults to the latest alignedData run per subject. Missing subjects are logged.
"""

from study_paths import DATA_ROOT

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import h5py
import numpy as np

if __package__:
    from .algorithms import METHODS, PARAMETERS, extract
    from .data import discover_trials, json_value, read_trial, write_csv
else:
    from algorithms import METHODS, PARAMETERS, extract
    from data import discover_trials, json_value, read_trial, write_csv


DEFAULT_PREPROCESSED = (DATA_ROOT / 'preprocessed')
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results"
VERSION = "0.4.0"


def boundary_time(values, index, dt, endpoint=False):
    if index == len(values):
        return float(values[-1] + dt)
    if endpoint and index > 0:
        return float(min(values[index], values[index - 1] + dt))
    return float(values[index])


def phase_intervals(trial, result):
    t, fs = trial["t"], trial["fs"]
    video_dt = float(trial["attrs"].get("imu_rate", 1.0)) / fs
    gaps = np.flatnonzero(np.diff(t) > 1.5 / fs) + 1
    rows = []
    for lane, labels in result["lanes"].items():
        edges = sorted(set([0, len(t), *gaps, *(np.flatnonzero(labels[1:] != labels[:-1]) + 1)]))
        for a, b in zip(edges[:-1], edges[1:]):
            start, end = float(t[a]), boundary_time(t, b, 1 / fs, endpoint=True)
            video_start = float(trial["video_t"][a])
            video_end = boundary_time(trial["video_t"], b, video_dt, endpoint=True)
            rows.append(dict(lane=lane, phase=str(labels[a]), start_index=a, end_index=b, start_s=start, end_s=end, duration_s=end - start, video_start_s=video_start if np.isfinite(video_start) else None, video_end_s=video_end if np.isfinite(video_end) else None))
    return rows


def event_rows(trial, result):
    rows = []
    for item in sorted(result["events"], key=lambda event: event["index"]):
        index = item["index"]
        endpoint = item["event"].endswith("_end") or item["event"] == "gait_stop"
        time = boundary_time(trial["t"], index, 1 / trial["fs"], endpoint)
        video = boundary_time(trial["video_t"], index, float(trial["attrs"].get("imu_rate", 1.0)) / trial["fs"], endpoint)
        source = int(trial["source_index"][index]) if index < len(trial["t"]) and np.isclose(time, trial["t"][index], rtol=0, atol=1e-8) else None
        if "time_s" in item:
            time, video = item["time_s"], item["video_time_s"]
            source = int(trial["source_index"][index]) if np.isclose(time, trial["t"][index], rtol=0, atol=1e-8) else None
        rows.append(dict(event=item["event"], side=item["side"], index=index, source_sample_index=source, time_s=time, video_time_s=video if video is not None and np.isfinite(video) else None, flags=";".join(item["flags"])))
    return rows


def component_rows(trial, items):
    rows = []
    for item in items:
        row = item.copy()
        if "start" in item:
            row["start_s"] = float(trial["t"][item["start"]])
            row["end_s"] = boundary_time(trial["t"], item["end"], 1 / trial["fs"], endpoint=True)
        if "ic" in item:
            row.update({f"{key}_s": item.get(f"{key}_s", float(trial["t"][item[key]])) for key in ("ic", "tc", "next_ic")})
            row["stance_s"] = row["tc_s"] - row["ic_s"]
            row["swing_s"] = row["next_ic_s"] - row["tc_s"]
        rows.append(row)
    return rows


def write_samples(path, trial, result):
    with h5py.File(path, "x") as handle:
        handle.attrs.update(subject=trial["subject"], task=trial["task"], condition=trial["condition"], method=result["method"], version=VERSION, source=str(trial["path"]), label_status="automatic_candidates_require_validation", interval_convention="start inclusive, end exclusive; native t is seconds from clean task start")
        for key in ("t", "video_t", "time_us", "source_index"):
            handle.create_dataset(key, data=trial[key], compression="gzip")
        for lane, labels in result["lanes"].items():
            handle.create_dataset(f"labels/{lane}", data=labels.astype("S32"), compression="gzip")
        frames = trial["frames"]
        if "imu_query_u" in frames:
            query = frames["imu_query_u"] - float(trial["attrs"]["cut_elapsed_s"])
            indices = np.searchsorted(trial["t"], query, side="right") - 1
            clipped = np.clip(indices, 0, len(trial["t"]) - 1)
            stops = np.minimum(np.r_[trial["t"][1:], trial["t"][-1] + 1 / trial["fs"]], trial["t"] + 1 / trial["fs"])
            covered = (indices >= 0) & (query < stops[clipped]) & frames["valid"]
            for key in ("frame_index", "timestamps"):
                handle.create_dataset(f"Frames/{key}", data=frames[key], compression="gzip")
            for lane, labels in result["lanes"].items():
                projected = np.where(covered, labels[clipped], "unclassified")
                handle.create_dataset(f"Frames/labels/{lane}", data=projected.astype("S32"), compression="gzip")


def plot_trial(path, trial, result, intervals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = trial["t"]
    lanes = list(result["lanes"])
    phases = sorted({row["phase"] for row in intervals})
    colors = {phase: plt.get_cmap("tab20")(index % 20) for index, phase in enumerate(phases)}
    colors["unclassified"] = "#d4d4d4"
    fig, axes = plt.subplots(2, 1, figsize=(15, 6), sharex=True, gridspec_kw={"height_ratios": [2, max(1, 0.5 * len(lanes))]})
    lumbar = trial["sensors"].get("6360", {}).get("values", {})
    if "Angles" in lumbar:
        axes[0].plot(t, lumbar["Angles"][:, 0], label="Lumbar pitch (degrees)", linewidth=0.8)
        rate = np.gradient(lumbar["Angles"][:, 2], t)
        axes[0].plot(t, rate, label="Lumbar yaw rate (degrees/s)", linewidth=0.8)
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.2)
    for row in intervals:
        axes[1].broken_barh([(row["start_s"], row["duration_s"])], (lanes.index(row["lane"]), 0.8), facecolors=colors[row["phase"]])
    axes[1].set_yticks(np.arange(len(lanes)) + 0.4, lanes)
    axes[1].set_xlabel("Seconds from cleaned task start")
    axes[1].set_xlim(t[0], t[-1] + 1 / trial["fs"])
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[phase]) for phase in phases]
    fig.legend(handles, [phase.replace("_", " ") for phase in phases], loc="lower center", ncol=4, fontsize=8)
    fig.suptitle(f"{trial['subject']} · {trial['task']} · {trial['condition']} · automatic candidates")
    fig.tight_layout(rect=(0, min(0.35, 0.04 * np.ceil(len(phases) / 4)), 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_trial(output, trial, result, plots=False):
    output.mkdir(parents=True)
    intervals = phase_intervals(trial, result)
    events = event_rows(trial, result)
    write_csv(output / "phase_intervals.csv", intervals, ["lane", "phase", "start_index", "end_index", "start_s", "end_s", "duration_s", "video_start_s", "video_end_s"])
    write_csv(output / "events.csv", events, ["event", "side", "index", "source_sample_index", "time_s", "video_time_s", "flags"])
    components = {key: component_rows(trial, result[key]) for key in ("turns", "transitions", "cycles")}
    metadata = dict(version=VERSION, method=result["method"], label_status="automatic_candidates_require_validation", source=trial["path"], clean_source=trial["clean_path"], subject=trial["subject"], task=trial["task"], condition=trial["condition"], source_status=trial["status"], fs_hz=trial["fs"], parameters=result["parameters"], quality=result["quality"], alignment=trial["alignment"], **components)
    if trial.get('raw_prefix_recovery'):
        metadata['raw_prefix_recovery'] = trial['raw_prefix_recovery']
    if trial["task"] in ("walk", "tug"):
        metadata["gait_method"] = result["gait_method"]
    for key in ("provenance", "block_failures"):
        if key in result:
            metadata[key] = result[key]
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2, default=json_value, allow_nan=False) + "\n")
    write_samples(output / "phases.h5", trial, result)
    if plots:
        plot_trial(output / "phases.png", trial, result, intervals)
    classified = sum(row["duration_s"] for row in intervals if row["lane"] == "task" and row["phase"] != "unclassified")
    duration = float(trial["t"][-1] + 1 / trial["fs"] - trial["t"][0])
    complete_rises = sum(item["phase"] == "rising" and item["complete"] for item in result["transitions"])
    return dict(subject=trial["subject"], file=trial["clean_path"].name, task=trial["task"], condition=trial["condition"], status="processed", duration_s=duration, classified_fraction=classified / duration, turns=len(result["turns"]), complete_rises=complete_rises, eligible_gait_cycles=sum(item["eligible"] for item in result["cycles"]), quality=";".join(result["quality"]), output=str(output))


def write_run(output, args, parameters, rows, skipped, stamp):
    fields = ["subject", "file", "task", "condition", "status", "duration_s", "classified_fraction", "turns", "complete_rises", "eligible_gait_cycles", "quality", "output"]
    write_csv(output / "summary.csv", rows, fields)
    manifest = dict(version=VERSION, created_utc=stamp, arguments=vars(args), parameters=parameters, trials=rows, subjects_without_results=skipped, task_counts=dict(Counter(row.get("task") for row in rows if row["status"] == "processed")))
    (output / "run.json").write_text(json.dumps(manifest, indent=2, default=json_value, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessed", type=Path, default=DEFAULT_PREPROCESSED)
    parser.add_argument("--subjects", "--subject", nargs="+", help="Subject numbers or SubXXX names; default all existing subject directories")
    parser.add_argument("--tasks", nargs="+", choices=sorted(METHODS), default=sorted(METHODS))
    parser.add_argument("--input-stage", choices=("aligned", "clean"), default="aligned", help="Clean is an explicit option for subjects awaiting alignment")
    parser.add_argument("--alignment-run", default="latest", help="Latest run per subject, or an exact run directory name")
    parser.add_argument("--camera", help="For separate camera exports; default reference camera")
    parser.add_argument("--gait-method", choices=("shank_foot", "shank", "foot_baseline"), default="shank_foot")
    parser.add_argument("--config", type=Path, help="JSON overrides for the parameters recorded with each result")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--subject-output", action="store_true", help="Save each subject beside its input: imu/alignedData/phase_extracted/run_<timestamp>/ (cleanData for clean input)")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args(argv)
    parameters = PARAMETERS.copy()
    if args.config:
        overrides = json.loads(args.config.read_text())
        unknown = set(overrides) - set(parameters)
        if unknown:
            parser.error(f"Unknown parameters: {', '.join(sorted(unknown))}")
        parameters.update(overrides)
    if any(not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0 for value in parameters.values()):
        parser.error("Parameters must be finite positive numbers")
    if parameters["turn_low_deg_s"] >= parameters["turn_peak_deg_s"] or parameters["thigh_standing_deg"] >= parameters["thigh_seated_deg"] or parameters["min_stride_s"] >= parameters["max_stride_s"]:
        parser.error("Turn, posture, or stride thresholds are out of order")
    if args.subjects:
        subjects = [args.preprocessed / f"Sub{int(value.removeprefix('Sub')):03d}" for value in args.subjects]
        subjects = sorted(set(subjects))
    else:
        subjects = sorted(path for path in args.preprocessed.glob("Sub[0-9][0-9][0-9]") if path.is_dir())
    stamp = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%S_%fZ")
    output = None if args.subject_output else args.output / stamp
    if output:
        output.mkdir(parents=True)
    rows, skipped = [], []
    for subject in subjects:
        subject_rows, subject_skipped = [], []
        stage = "alignedData" if args.input_stage == "aligned" else "cleanData"
        subject_output = subject / "imu" / stage / "phase_extracted" / stamp if args.subject_output else output / subject.name
        if args.subject_output:
            subject_output.mkdir(parents=True)
        try:
            paths = discover_trials(subject, args.input_stage, args.alignment_run, args.camera)
        except (OSError, ValueError) as error:
            paths = []
            subject_skipped.append(dict(subject=subject.name, status="failed_discovery", reason=str(error)))
            print(f"{subject.name}: discovery failed: {error}", file=sys.stderr)
        if not paths and not subject_skipped:
            subject_skipped.append(dict(subject=subject.name, status="skipped_no_input", reason=f"No {args.input_stage} trials available"))
            print(f"{subject.name}: skipped, no {args.input_stage} trials")
        for path in paths:
            try:
                trial = read_trial(path)
                if trial["task"] not in METHODS:
                    raise ValueError(f"Unsupported or missing task metadata: {trial['task']}")
                if trial["task"] not in args.tasks:
                    continue
                # Diagram steps 2A-2D are implemented in algorithms.py.
                result = extract(trial, parameters, args.gait_method)
                target = subject_output / trial["clean_path"].stem
                row = write_trial(target, trial, result, args.plots)
                subject_rows.append(row)
                print(f"{subject.name} {row['file']}: {row['turns']} turns, {row['complete_rises']} rises, {row['eligible_gait_cycles']} usable gait cycles")
            except (OSError, KeyError, ValueError) as error:
                subject_rows.append(dict(subject=subject.name, file=str(path), status="failed", quality=str(error)))
                print(f"{subject.name} {path.name}: failed: {error}", file=sys.stderr)
        rows.extend(subject_rows)
        skipped.extend(subject_skipped)
        if args.subject_output:
            write_run(subject_output, args, parameters, subject_rows, subject_skipped, stamp)
            print(f"{subject.name} results: {subject_output}")
    if output:
        write_run(output, args, parameters, rows, skipped, stamp)
        print(f"Results: {output}")
    print(f"Processed: {sum(row['status'] == 'processed' for row in rows)}; failed: {sum(row['status'] == 'failed' for row in rows)}; skipped subjects: {len(skipped)}")
    return int(any(row["status"] == "failed" for row in rows) or any(row["status"] == "failed_discovery" for row in skipped))


if __name__ == "__main__":
    sys.exit(main())
