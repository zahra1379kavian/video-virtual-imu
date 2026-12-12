#!/usr/bin/env python3
"""Prepare independent annotations, run separate detectors, and compare on shared intervals."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import itertools
import json
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np

if __package__:
    from .algorithms import GAIT_METHODS, METHODS, extract
    from .annotations import load_annotations, validate_plan, write_templates
    from .data import discover_trials, json_value, read_trial, write_csv
    from .evaluation import clip_intervals, event_metrics, interval_duration, output_disagreement, participant_metrics, phase_metrics
    from .extract_phases import DEFAULT_PREPROCESSED, event_rows, phase_intervals, write_trial
    from .published import RomijndersTCN, VoisardMPDTW, romijnders, sha256, voisard
    from .rashid import extract_rashid
else:
    from algorithms import GAIT_METHODS, METHODS, extract
    from annotations import load_annotations, validate_plan, write_templates
    from data import discover_trials, json_value, read_trial, write_csv
    from evaluation import clip_intervals, event_metrics, interval_duration, output_disagreement, participant_metrics, phase_metrics
    from extract_phases import DEFAULT_PREPROCESSED, event_rows, phase_intervals, write_trial
    from published import RomijndersTCN, VoisardMPDTW, romijnders, sha256, voisard
    from rashid import extract_rashid


VERSION = "0.2.0"
REGISTRY = {"romijnders_2021_shank_adaptation": "walk", "shank_seeded_foot_gyro_contacts_v1": "walk", "custom_foot_threshold_baseline": "walk", "romijnders_2022_tcn": "walk", "voisard_2024_author_ipol": "walk", "lumbar_thigh_transition_adaptation": "sit_to_stand", "pham_2017_heading_adaptation": "turn_360", "declared_multisensor_composite": "tug", "rashid_2025_adaptive_adaptation": "tug", "recorded_condition_standing_window_qc": "sway"}


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=json_value, allow_nan=False) + "\n")


def canonical_lane(name):
    return name.split("_")[0] if name.startswith(("left_", "right_")) else name


def contracts(method, task):
    gait = dict(event_types=["IC", "TC"], phase_types=["stance", "swing"])
    if method == "romijnders_2022_tcn":
        return {side: gait.copy() for side in ("left", "right")}
    if method == "voisard_2024_author_ipol":
        return {side: dict(event_types=["HS", "TO"], phase_types=["hs_to_to", "to_to_hs"]) for side in ("left", "right")}
    posture = dict(event_types=["rising_start", "rising_end", "lowering_start", "lowering_end"], phase_types=["seated", "rising", "standing", "lowering"])
    turns = dict(event_types=["turn_start", "turn_end"], phase_types=["left_turn", "right_turn", "no_turn"])
    if task == "walk":
        task_types = ["standing_before", "standing_after", "standing", "gait_start", "gait_stop", "straight_walking", "180_turn", "other_turn", "pause"]
        return dict(left=gait.copy(), right=gait.copy(), turns=turns, task=dict(event_types=["gait_start", "gait_stop"], phase_types=task_types))
    if task == "sit_to_stand":
        return dict(task=dict(event_types=[], phase_types=posture["phase_types"]), posture=posture)
    if task == "turn_360":
        return dict(turns=turns, task=dict(event_types=[], phase_types=["standing", "standing_before", "standing_after", "inter_turn_transition", "right_turn", "left_turn"]))
    if task == "tug":
        if method == "rashid_2025_adaptive_adaptation":
            turns = dict(event_types=["turn_start", "turn_end"], phase_types=["turn", "no_turn"])
            posture = posture | dict(phase_types=["rising", "lowering"])
        return dict(posture=posture, turns=turns, task=dict(event_types=[], phase_types=["chair_rise", "outward_walk", "180_turn", "return_walk", "chair_turn_and_sit", "pause", "seated", "chair_turn", "walking_unassigned"]))
    return dict(task=dict(event_types=[], phase_types=["standing_eyes_open", "standing_eyes_closed", "standing_condition_unknown"]))


def normalise_output(trial, result, method):
    lanes = {name: contract | dict(events=[], phases=[], processed=[]) for name, contract in contracts(method, trial["task"]).items()}
    frames = result["provenance"].get("input_frames", {})
    for name, lane in lanes.items():
        lane["scoring_blocker"] = "input_frame_unverified" if name in frames and not frames[name]["verified"] else None
    for row in phase_intervals(trial, result):
        lane = canonical_lane(row["lane"])
        if lane in lanes and row["phase"] != "unclassified":
            lanes[lane]["phases"].append(row)
    for event in event_rows(trial, result):
        lane = event["side"] if event["event"] in ("IC", "TC", "HS", "TO") else "turns" if event["event"].startswith("turn_") else "posture" if event["event"].startswith(("rising_", "lowering_")) else "task"
        if lane in lanes and event["event"] in lanes[lane]["event_types"]:
            lanes[lane]["events"].append(event)
    processed = {name: np.where(mask, "processed", "unclassified") for name, mask in result["processed"].items()}
    for row in phase_intervals(trial, dict(lanes=processed)):
        lane = canonical_lane(row["lane"])
        if lane in lanes and row["phase"] == "processed":
            lanes[lane]["processed"].append(row)
    # Preserve model-grid boundaries in the comparison, rather than quantising to native rows.
    if method in ("romijnders_2022_tcn", "voisard_2024_author_ipol"):
        for side in ("left", "right"):
            lanes[side]["phases"] = []
        for cycle in result["cycles"]:
            if not cycle["eligible"]:
                continue
            side = cycle["side"]
            names = lanes[side]["phase_types"]
            for name, a, b in ((names[0], cycle["ic_s"], cycle["tc_s"]), (names[1], cycle["tc_s"], cycle["next_ic_s"])):
                video = np.interp([a, b], trial["t"], trial["video_t"])
                lanes[side]["phases"].append(dict(phase=name, start_s=a, end_s=b, video_start_s=float(video[0]) if np.isfinite(video[0]) else None, video_end_s=float(video[1]) if np.isfinite(video[1]) else None))
    return lanes


def prepare(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    subjects = [args.preprocessed / f"Sub{int(s.removeprefix('Sub')):03d}" for s in args.subjects] if args.subjects else sorted(args.preprocessed.glob("Sub[0-9][0-9][0-9]"))
    rows, failures = [], []
    for subject in subjects:
        try:
            paths = discover_trials(subject, args.input_stage, args.alignment_run, args.camera)
        except (OSError, ValueError) as error:
            failures.append(dict(subject=subject.name, error=str(error)))
            continue
        if not paths:
            failures.append(dict(subject=subject.name, error="no_input_trials"))
        for path in paths:
            try:
                trial = read_trial(path)
                if trial["task"] not in args.tasks:
                    continue
                trial_id = f"{trial['subject']}__{trial['clean_path'].stem}"
                video = trial["video_t"]
                video_dt = float(trial["attrs"].get("imu_rate", 1)) / trial["fs"]
                rows.append(dict(trial_id=trial_id, subject=trial["subject"], task=trial["task"], condition=trial["condition"], path=str(path.resolve()), source_sha256=sha256(path), start_s=float(trial["t"][0]), end_s=float(trial["t"][-1] + 1 / trial["fs"]), video_start_s=float(video[0]) if np.isfinite(video[0]) else None, video_end_s=float(video[-1] + video_dt) if np.isfinite(video[-1]) else None, alignment=trial["alignment"]))
            except (OSError, KeyError, ValueError) as error:
                failures.append(dict(subject=subject.name, path=str(path), error=str(error)))
    participants = sorted({row["subject"] for row in rows})
    if args.test_subjects is None:
        shuffled = np.random.default_rng(args.seed).permutation(participants)
        count = max(1, round(0.2 * len(participants))) if len(participants) > 1 else 0
        test = set(shuffled[:count])
    else:
        test = {f"Sub{int(s.removeprefix('Sub')):03d}" for s in args.test_subjects}
        if not test.issubset(participants):
            raise ValueError("Test participants must exist in the prepared trial inventory")
    splits = {subject: "test" if subject in test else "development" for subject in participants}
    for row in rows:
        row["split"] = splits[row["subject"]]
    plan = dict(version=VERSION, created_utc=datetime.now(timezone.utc).isoformat(), seed=args.seed, split_status="provisional_freeze_before_selection", participants=splits, trials=rows, discovery_failures=failures, annotation_status="blank_independent_reference_required")
    validate_plan(plan)
    dump(output / "plan.json", plan)
    write_csv(output / "participants.csv", [dict(subject=s, split=p) for s, p in splits.items()], ["subject", "split"])
    fields = ["trial_id", "subject", "split", "task", "condition", "path", "start_s", "end_s", "video_start_s", "video_end_s"]
    write_csv(output / "trial_inventory.csv", [{key: row[key] for key in fields} for row in rows], fields)
    write_templates(output)
    shutil.copyfile(Path(__file__).with_name("ANNOTATION_GUIDE.md"), output / "ANNOTATION_GUIDE.md")
    print(f"Prepared {len(rows)} trials / {len(participants)} participants; reference templates are empty: {output}")
    return int(bool(failures))


def run(args):
    plan = json.loads(args.plan.read_text())
    validate_plan(plan)
    args.methods = list(dict.fromkeys(args.methods))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.plan, output / "plan.json")
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "h5py")}
    sources = {path.name: sha256(path) for path in Path(__file__).parent.glob("*.py")}
    frames = json.loads(args.input_frames.read_text()) if args.input_frames else {}
    manifest = dict(version=VERSION, plan_sha256=sha256(args.plan), split=args.split, methods=args.methods, versions=versions, python=platform.python_version(), source_sha256=sources, trials=[], runtime_definition="read once per trial; method time includes preprocessing/inference, excludes output writes; one-time model loading reported separately", model_setup={})
    manifest["input_frames"] = frames
    manifest["environment"] = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions() if dist.metadata["Name"]}
    engines, setup_errors = {}, {}
    for name, path, cls in (("romijnders_2022_tcn", args.tcn_model, RomijndersTCN), ("voisard_2024_author_ipol", args.voisard_source, VoisardMPDTW)):
        if name not in args.methods:
            continue
        started = time.perf_counter()
        try:
            if path is None:
                raise ValueError("Required pinned model/source path was not supplied; see COMPARISON.md")
            engines[name] = cls(path)
        except Exception as error:
            setup_errors[name] = f"{type(error).__name__}: {error}"
        manifest["model_setup"][name] = dict(runtime_s=time.perf_counter() - started, error=setup_errors.get(name))
    selected = {f"Sub{int(s.removeprefix('Sub')):03d}" for s in args.subjects} if args.subjects else set(plan["participants"])
    if not selected.issubset(plan["participants"]):
        raise ValueError("Requested subject is absent from comparison plan")
    for entry in plan["trials"]:
        if entry["split"] != args.split or entry["subject"] not in selected:
            continue
        trial, read_error = None, None
        try:
            if sha256(entry["path"]) != entry["source_sha256"]:
                raise ValueError("Input changed after the shared plan was prepared")
            trial = read_trial(entry["path"])
        except Exception as error:
            read_error = f"{type(error).__name__}: {error}"
        for method in args.methods:
            if REGISTRY[method] != entry["task"]:
                continue
            row = dict(trial_id=entry["trial_id"], subject=entry["subject"], split=entry["split"], task=entry["task"], method=method, status="failed", runtime_s=0.0)
            started = time.perf_counter()
            try:
                if read_error or method in setup_errors:
                    raise ValueError(read_error or setup_errors[method])
                if method == "romijnders_2022_tcn":
                    result = romijnders(trial, engines[method], frames)
                elif method == "voisard_2024_author_ipol":
                    result = voisard(trial, engines[method], frames)
                elif method == "rashid_2025_adaptive_adaptation":
                    result = extract_rashid(trial)
                else:
                    gait_method = next((name for name, identifier in GAIT_METHODS.items() if identifier == method), "shank")
                    result = extract(trial, gait_method=gait_method)
                    result["provenance"] = dict(fidelity="existing_baseline_adaptation", documentation="README.md", source_sha256=sources["algorithms.py"], preprocessing="Corrected unfiltered native signals; method-specific filtering and rules in README.md", adaptations="Existing heuristic retained unchanged; not a faithful Van Lummel/Pham implementation")
                    if gait_method == "shank_foot":
                        result["provenance"].update(fidelity="local_contact_refinement_adaptation", adaptations="Shank mid-swing seeds with foot TC peaks and IC angular-acceleration maxima; requires independent contact validation")
                row["runtime_s"] = time.perf_counter() - started
                lanes = normalise_output(trial, result, method)
                row["status"] = "processed" if any(lane["processed"] for lane in lanes.values()) else "no_coverage"
                if result.get("block_failures") and row["status"] == "processed":
                    row["status"] = "partial_failure"
                target = output / entry["trial_id"] / method
                write_trial(target, trial, result)
                for i, block in enumerate(result.get("model_outputs", [])):
                    np.savez_compressed(target / f"probabilities_{i:03d}.npz", **block)
                bundle = dict(lanes=lanes, quality=result["quality"], block_failures=result.get("block_failures", []), provenance=result["provenance"], parameters=result["parameters"])
                dump(target / "comparison.json", bundle)
                row["output"] = str(target.relative_to(output))
                row["block_failures"] = result.get("block_failures", [])
            except Exception as error:
                row.update(status="failed", runtime_s=time.perf_counter() - started, error=f"{type(error).__name__}: {error}")
            manifest["trials"].append(row)
            print(f"{entry['subject']} {entry['task']} {method}: {row['status']} ({row['runtime_s']:.3f}s)")
    if not manifest["trials"]:
        raise ValueError("No trials match the requested split, subjects, and methods")
    dump(output / "run.json", manifest)
    return int(any(row["status"] != "processed" for row in manifest["trials"]))


def in_clock(lane, clock):
    if clock == "clean":
        return lane
    events = [item | dict(time_s=item["video_time_s"]) for item in lane["events"] if item["video_time_s"] is not None]
    output = lane | dict(events=events)
    for key in ("phases", "processed"):
        output[key] = [item | dict(start_s=item["video_start_s"], end_s=item["video_end_s"]) for item in lane[key] if item["video_start_s"] is not None and item["video_end_s"] is not None]
    return output


def evaluate(args):
    plan = json.loads((args.run / "plan.json").read_text())
    manifest = json.loads((args.run / "run.json").read_text())
    validate_plan(plan)
    if sha256(args.run / "plan.json") != manifest["plan_sha256"]:
        raise ValueError("Comparison plan was changed after detector execution")
    reviews = load_annotations(args.annotations, plan) if args.annotations else []
    executed = {row["trial_id"] for row in manifest["trials"]}
    unrun_reviews = [row["review_id"] for row in reviews if row["trial_id"] not in executed]
    if reviews and all(row["trial_id"] not in executed for row in reviews):
        raise ValueError("No reviewed intervals belong to trials in this run; no whole-recording fallback is allowed")
    reviews = [row for row in reviews if row["trial_id"] in executed]
    has_reviews = bool(reviews)
    annotated = any(row["events_complete"] == "yes" or row["phases_complete"] == "yes" for row in reviews)
    if annotated and args.event_tolerance_s is None:
        raise ValueError("Prespecify --event-tolerance-s before reference scoring")
    tolerance = args.event_tolerance_s if args.event_tolerance_s is not None else 0.1
    if not np.isfinite(tolerance) or tolerance <= 0 or not 0 < args.phase_match_iou <= 1:
        raise ValueError("Tolerance must be positive and phase matching IoU in (0,1]")
    trials = {row["trial_id"]: row for row in plan["trials"]}
    if not reviews:
        for trial_id in sorted({row["trial_id"] for row in manifest["trials"]}):
            entry = trials[trial_id]
            names = set().union(*(contracts(row["method"], row["task"]) for row in manifest["trials"] if row["trial_id"] == trial_id))
            for lane in sorted(names):
                reviews.append(dict(review_id=f"exploratory:{trial_id}:{lane}", trial_id=trial_id, lane=lane, start_s=entry["start_s"], end_s=entry["end_s"], clock="clean", events_complete="no", phases_complete="no", events=[], phases=[]))
    report = dict(version=VERSION, mode="independent_video_reference" if annotated else "unannotated_disagreement_only", review_scope="reviewed_intervals" if has_reviews else "unreviewed_whole_recording_exploration", plan_sha256=manifest["plan_sha256"], run_sha256=sha256(args.run / "run.json"), split=manifest["split"], event_tolerance_s=tolerance, phase_match_iou=args.phase_match_iou, runtime=manifest["trials"], model_setup=manifest["model_setup"], coverage=[], disagreement=[])
    if args.annotations:
        report["annotation_sha256"] = {path.name: sha256(path) for path in args.annotations.glob("*.csv")}
    report["reviews_not_in_this_run"] = unrun_reviews
    if annotated:
        report["event_metrics"], report["phase_metrics"] = [], []
    bundles = {}
    for row in manifest["trials"]:
        empty = {name: contract | dict(events=[], phases=[], processed=[]) for name, contract in contracts(row["method"], row["task"]).items()}
        bundles[(row["trial_id"], row["method"])] = json.loads((args.run / row["output"] / "comparison.json").read_text())["lanes"] if "output" in row else empty
    for review in reviews:
        entry = trials[review["trial_id"]]
        if entry["split"] != manifest["split"]:
            continue
        a, b = review["start_s"], review["end_s"]
        candidates = []
        for row in manifest["trials"]:
            if row["trial_id"] != review["trial_id"]:
                continue
            lanes = bundles[(row["trial_id"], row["method"])]
            if review["lane"] not in lanes:
                continue
            lane = in_clock(lanes[review["lane"]], review["clock"])
            identity = dict(review_id=review["review_id"], trial_id=entry["trial_id"], subject=entry["subject"], split=entry["split"], method=row["method"], lane=review["lane"])
            processed = interval_duration(clip_intervals([(p["start_s"], p["end_s"]) for p in lane["processed"]], a, b))
            classified = interval_duration(clip_intervals([(p["start_s"], p["end_s"]) for p in lane["phases"]], a, b))
            report["coverage"].append(identity | dict(status=row["status"], reviewed_s=b - a, processed_s=processed, classified_s=classified, processed_fraction=processed / (b - a), classified_fraction=classified / (b - a)))
            candidates.append((row["method"], lane))
            for kind in ("event", "phase"):
                if review[kind + "s_complete"] != "yes":
                    continue
                for label in review[kind + "_types"]:
                    score = identity | dict(label=label)
                    if lane.get("scoring_blocker"):
                        score["status"] = lane["scoring_blocker"]
                    elif label not in lane[kind + "_types"]:
                        score["status"] = "incompatible_label_definition"
                    else:
                        reference = [item for item in review[kind + "s"] if item[kind] == label]
                        uncertainty = review["alignment_uncertainty_s"] + max([item["uncertainty_s"] for item in reference], default=0)
                        if uncertainty > tolerance:
                            score.update(status="reference_timing_uncertainty_exceeds_tolerance", uncertainty_s=uncertainty)
                        elif kind == "event":
                            predicted = [item["time_s"] for item in lane["events"] if item["event"] == label and a <= item["time_s"] < b]
                            score.update(status="scored", **event_metrics([item["time_s"] for item in reference], predicted, tolerance))
                        else:
                            ref = [(item["start_s"], item["end_s"]) for item in reference]
                            pred = [(item["start_s"], item["end_s"]) for item in lane["phases"] if item["phase"] == label]
                            score.update(status="scored", **phase_metrics(ref, pred, a, b, args.phase_match_iou))
                    report[kind + "_metrics"].append(score)
        for (first, left), (second, right) in itertools.combinations(candidates, 2):
            comparison = output_disagreement(left, right, a, b, tolerance)
            report["disagreement"].append(dict(review_id=review["review_id"], trial_id=entry["trial_id"], subject=entry["subject"], lane=review["lane"], first=first, second=second, **comparison))
    if annotated:
        report["participant_event_metrics"] = participant_metrics(report["event_metrics"], "event")
        report["participant_phase_metrics"] = participant_metrics(report["phase_metrics"], "phase")
    report["failures"] = [row for row in manifest["trials"] if row["status"] != "processed"]
    if args.output.exists():
        raise FileExistsError("Use a new report filename to preserve earlier comparisons")
    dump(args.output, report)
    print(f"{report['mode']}: {args.output}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Inventory signals and create blank reference files; never reads predictions")
    prep.add_argument("--preprocessed", type=Path, default=DEFAULT_PREPROCESSED)
    prep.add_argument("--subjects", nargs="+")
    prep.add_argument("--tasks", nargs="+", choices=sorted(METHODS), default=sorted(METHODS))
    prep.add_argument("--input-stage", choices=("aligned", "clean"), default="aligned")
    prep.add_argument("--alignment-run", default="latest")
    prep.add_argument("--camera")
    prep.add_argument("--test-subjects", nargs="*", help="Explicit reserved participants; default seeded 20 percent if cohort has at least two participants")
    prep.add_argument("--seed", type=int, default=20261009)
    prep.add_argument("--output", type=Path, required=True)
    execute = commands.add_parser("run")
    execute.add_argument("--plan", type=Path, required=True)
    execute.add_argument("--output", type=Path, required=True)
    execute.add_argument("--methods", nargs="+", choices=sorted(REGISTRY), default=list(REGISTRY))
    execute.add_argument("--split", choices=("development", "test"), default="development")
    execute.add_argument("--subjects", nargs="+")
    execute.add_argument("--tcn-model", type=Path)
    execute.add_argument("--voisard-source", type=Path)
    execute.add_argument("--input-frames", type=Path, help="Reviewed per-method sensor rotations; missing entries allow exploration but block reference scoring")
    score = commands.add_parser("evaluate")
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--annotations", type=Path)
    score.add_argument("--event-tolerance-s", type=float)
    score.add_argument("--phase-match-iou", type=float, default=0.1)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    return {"prepare": prepare, "run": run, "evaluate": evaluate}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
