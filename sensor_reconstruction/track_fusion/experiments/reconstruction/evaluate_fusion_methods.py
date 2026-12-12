"""Stage 1: worn-IMU bandwidth, standing-chain, and pooled-stride checks.

Corrected 8 December 2026 (see ../method1 for the first run):
1a filters every sensor and channel the standing features read, not only the lumbar sensor;
1b puts each sensor's mean gravity on +Z before its first two axes are called horizontal;
1c adds a pool over both sides and an interval for every ICC, so the decision does not rest on a count.
"""

from study_paths import TRACKING_CACHE

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

EXTENSION = Path(__file__).resolve().parents[2] / "tracking"
sys.path.insert(0, str(EXTENSION))
from shared.evaluation import (
    CLIP_KEYS,
    FEATURE_KEYS,
    band,
    extract_features,
    feature_rows,
    held_half_share,
    icc,
    load_paired_clip,
    longest,
    rms,
)
from shared.inputs import FROZEN, PARTS, ROOTS, RUN, catalog

HERE = Path(__file__).resolve().parent
STAGE9 = TRACKING_CACHE / "stage_9/results/feature_agreement.csv"
SITES = {
    "6360": ("trunk", 0.56),
    "7490": ("trunk", 0.73),
    "7507": ("trunk", 0.94),
    "6306": ("thigh_l", 0.39),
    "6307": ("thigh_r", 0.39),
    "7450": ("shank_l", 0.16),
    "7464": ("shank_r", 0.16),
    "7469": ("foot", 0.04),
    "7452": ("foot", 0.04),
    "7457": ("arm", 0.70),
    "7461": ("arm", 0.70),
    "7468": ("arm", 0.52),
    "7467": ("arm", 0.52),
    "7449": ("arm", 0.40),
    "7445": ("arm", 0.40),
}
SOURCE = {
    "shank_l": "7450",
    "shank_r": "7464",
    "thigh_l": "6306",
    "thigh_r": "6307",
    "arm_l": "7457",
    "arm_r": "7461",
    "trunk": "6360",
}
LIMB = {
    "shank_l": ("shank_l", "thigh_l"),
    "shank_r": ("shank_r", "thigh_r"),
    "thigh_l": ("shank_l", "thigh_l"),
    "thigh_r": ("shank_r", "thigh_r"),
}
FEATURE_ID = ["condition", *FEATURE_KEYS]


def lowpass(values, fs, cutoff=2.0):
    # Filter each finite run on its own, so one missing sample cannot erase a channel.
    output = np.array(values, dtype=float)
    sos = butter(4, cutoff, fs=fs, output="sos")
    finite = np.isfinite(output).all(1)
    edges = np.flatnonzero(np.diff(np.r_[False, finite, False]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a > 60:
            output[a:b] = sosfiltfilt(sos, output[a:b], axis=0)
    return output


def level(acc, gyro):
    """Rotate one sensor by the smallest angle that puts its mean specific force on +Z."""
    down = np.nanmean(acc, axis=0)
    down = down / np.linalg.norm(down)
    axis = np.cross(down, [0.0, 0.0, 1.0])
    size = np.linalg.norm(axis)
    angle = np.arctan2(size, down[2])
    axis = axis / size if size > 1e-8 else np.array([1.0, 0.0, 0.0])
    turn = Rotation.from_rotvec(axis * angle)
    return turn.apply(acc), turn.apply(gyro), float(np.degrees(angle))


def valid_span(trial, sensors):
    good = trial["valid"].copy()
    for sid in sensors:
        sensor = trial["sensors"][sid]
        good &= sensor["valid"]
        good &= np.isfinite(sensor["values"]["Accelerometer"]).all(1)
        good &= np.isfinite(sensor["values"]["Gyroscope"]).all(1)
    return longest(good)


def bandwidth_clip(row):
    meta = {key: row[key] for key in CLIP_KEYS}
    real = load_paired_clip(row, row["real_aligned_imu"])
    filtered = real.copy()
    filtered["sensors"] = real["sensors"].copy()
    for sid, sensor in real["sensors"].items():
        values = dict(sensor["values"])
        for signal in ["Accelerometer", "Gyroscope", "Angles"]:
            if signal in values:
                values[signal] = lowpass(values[signal], real["fs"])
        if "Orientation" in values:
            q = np.array(values["Orientation"], dtype=float)
            usable = np.isfinite(q).all(1) & (np.linalg.norm(q, axis=1) > 0.1)
            flips = np.zeros(len(q), bool)
            flips[usable] = (
                np.cumsum(
                    np.r_[False, np.sum(q[usable][1:] * q[usable][:-1], axis=1) < 0]
                )
                % 2
                == 1
            )
            q[flips] *= -1
            q[~usable] = np.nan
            q = lowpass(q, real["fs"])
            q[usable] /= np.linalg.norm(q[usable], axis=1, keepdims=True)
            q[~usable] = values["Orientation"][~usable]
            values["Orientation"] = q
        filtered["sensors"][sid] = sensor | dict(values=values)
    with TemporaryDirectory() as scratch:
        full, _ = extract_features(real, Path(scratch) / "full")
        limited, _ = extract_features(filtered, Path(scratch) / "limited")
    return pd.concat(
        [feature_rows(full, meta, "full"), feature_rows(limited, meta, "limited")],
        ignore_index=True,
    )


def bandwidth_results(clips, workers):
    with ProcessPoolExecutor(workers) as pool:
        tables = list(pool.map(bandwidth_clip, clips.to_dict("records")))
    values = pd.concat(tables, ignore_index=True)
    values.to_csv(HERE / "bandwidth_features.csv", index=False)
    keys = FEATURE_ID + ["cohort", "subject", "method"]
    person = values.groupby(keys, as_index=False).value.mean()
    wide = person.pivot(
        index=FEATURE_ID + ["cohort", "subject"], columns="method", values="value"
    ).reset_index()
    results = []
    for cohort in ["development", "evaluation", "all"]:
        frame = wide if cohort == "all" else wide[wide.cohort.eq(cohort)]
        for key, group in frame.groupby(FEATURE_ID, dropna=False):
            paired = group[["full", "limited"]].dropna()
            a, b = paired.to_numpy().T
            name = key[1]
            family = (
                "frequency"
                if any(
                    word in name
                    for word in ["frequency", "spectral_centroid", "dominant_freq"]
                )
                else "complexity"
                if any(
                    word in name
                    for word in ["entropy", "complexity", "fractal", "regularity"]
                )
                else "other"
            )
            results.append(
                dict(zip(FEATURE_ID, key))
                | dict(
                    cohort=cohort,
                    family=family,
                    n=len(paired),
                    icc=icc(a, b),
                    median_size_ratio=np.median(b / a)
                    if len(a) and np.all(np.abs(a) > 1e-12)
                    else np.nan,
                )
            )
    result = pd.DataFrame(results)
    result["reachable"] = result.icc.ge(0.75)
    result.to_csv(HERE / "bandwidth_agreement.csv", index=False)
    targets = pd.read_csv(
        STAGE9, dtype={"sensors": str, "sway_feature_id": str}, low_memory=False
    )
    targets = targets.query(
        "task == 'sway' and cohort == 'all' and support == 'common' and atlas_eligible and n >= 3"
    ).copy()
    for key in FEATURE_KEYS:
        targets[key] = targets[key].fillna("").astype(str)
    targets = targets[FEATURE_ID + ["feature_type"]].drop_duplicates()
    scoreboard = result.merge(
        targets, on=FEATURE_ID, how="inner", validate="many_to_one"
    )
    scoreboard.to_csv(HERE / "bandwidth_stage9_features.csv", index=False)
    return scoreboard


def standing_clip(row):
    trial = load_paired_clip(row, row["real_aligned_imu"])
    for sid, expected in {
        "6306": "Left Upper Leg",
        "6307": "Right Upper Leg",
        "7457": "Left Upper Arm",
        "7461": "Right Upper Arm",
    }.items():
        assert trial["sensors"][sid]["attrs"]["position"] == expected
    sl = valid_span(trial, PARTS)
    if sl.stop - sl.start < 2.5 * trial["fs"]:
        return None
    fs = trial["fs"]
    gyros, acc, tilt = {}, {}, {}
    for sid in PARTS:
        values = trial["sensors"][sid]["values"]
        a, g, tilt[sid] = level(values["Accelerometer"][sl], values["Gyroscope"][sl])
        gyros[sid] = band(g[:, :2], fs, 0.1, 2.0)
        acc[sid] = band(a[:, :2], fs, 0.1, 2.0)
    height = row["height_m"] if np.isfinite(row["height_m"]) else 1.7
    return dict(
        meta={key: row[key] for key in CLIP_KEYS},
        height=height,
        gyro=gyros,
        acc=acc,
        tilt=tilt,
        seconds=(sl.stop - sl.start) / fs,
        fs=fs,
    )


def ratio_settings(clips):
    dev = [clip for clip in clips if clip["meta"]["cohort"] == "development"]
    rows = []
    for sid in ["7490", "7507"]:
        people = []
        for subject in sorted({clip["meta"]["subject"] for clip in dev}):
            own = [clip for clip in dev if clip["meta"]["subject"] == subject]
            source_power = sum(np.sum(clip["gyro"]["6360"] ** 2) for clip in own)
            target_power = sum(np.sum(clip["gyro"][sid] ** 2) for clip in own)
            direction = sum(
                np.sum(clip["gyro"]["6360"] * clip["gyro"][sid]) for clip in own
            )
            if source_power > 1e-10:
                people.append(np.sign(direction) * np.sqrt(target_power / source_power))
        rows.append(
            dict(
                sensor=sid,
                ratio=float(np.median(people)),
                development_people=len(people),
            )
        )
    settings = pd.DataFrame(rows)
    settings.to_csv(HERE / "trunk_ratios.csv", index=False)
    return settings.set_index("sensor").ratio.to_dict()


def angular_state(rate, fs):
    angle = cumulative_trapezoid(rate, dx=1 / fs, axis=0, initial=0.0)
    angle = sosfiltfilt(
        butter(2, 0.1, btype="highpass", fs=fs, output="sos"), angle, axis=0
    )
    return angle, np.gradient(rate, 1 / fs, axis=0)


def chain_prediction(clip, ratios, two_parts=False):
    height, fs = clip["height"], clip["fs"]
    rate = {name: clip["gyro"][sid] for name, sid in SOURCE.items()}
    rate["shank"] = (rate["shank_l"] + rate["shank_r"]) / 2
    rate["thigh"] = (rate["thigh_l"] + rate["thigh_r"]) / 2
    if two_parts:
        rate["thigh"] = rate["shank"]
        rate["thigh_l"] = rate["shank_l"]
        rate["thigh_r"] = rate["shank_r"]
    state = {key: angular_state(value, fs) for key, value in rate.items()}
    rows = []
    knee, hip, shoulder = 0.285 * height, 0.53 * height, 0.82 * height
    for sid, (part, fraction) in SITES.items():
        h = fraction * height
        if part == "foot":
            angular = np.zeros_like(rate["trunk"])
            angle = angular.copy()
            displacement = angular.copy()
        else:
            shin, thigh = LIMB.get(part, ("shank", "thigh"))
            base = (
                (knee * state[shin][1] + (hip - knee) * state[thigh][1])
                if part in ["trunk", "arm"]
                else np.zeros_like(rate["trunk"])
            )
            if part.startswith("shank"):
                displacement = h * state[shin][1]
                angular, angle = rate[shin], state[shin][0]
            elif part.startswith("thigh"):
                displacement = knee * state[shin][1] + (h - knee) * state[thigh][1]
                angular, angle = rate[thigh], state[thigh][0]
            elif part == "trunk":
                multiplier = ratios.get(sid, np.ones(2))
                displacement = base + (h - hip) * state["trunk"][1] * multiplier
                angular, angle = (
                    rate["trunk"] * multiplier,
                    state["trunk"][0] * multiplier,
                )
            else:
                displacement = base + (shoulder - hip) * state["trunk"][1]
                arm = "arm_l" if sid in ["7457", "7468", "7449"] else "arm_r"
                displacement -= (shoulder - h) * state[arm][1]
                angular, angle = rate[arm], state[arm][0]
        # Gyro X is roll and gyro Y is pitch. A horizontal acceleration is
        # position acceleration in body axes plus the small-angle gravity term.
        estimate = np.column_stack(
            [
                displacement[:, 1] - 9.80665 * angle[:, 1],
                -displacement[:, 0] + 9.80665 * angle[:, 0],
            ]
        )
        truth_acc = clip["acc"][sid]
        truth_gyro = clip["gyro"][sid]
        for signal, predicted, truth in [
            ("Accelerometer", estimate, truth_acc),
            ("Gyroscope", angular, truth_gyro),
        ]:
            ratio = rms(predicted) / rms(truth) if rms(truth) > 1e-10 else np.nan
            score = (
                held_half_share(predicted, truth) if rms(predicted) > 1e-10 else np.nan
            )
            self_reference = (
                sid in SOURCE.values()
                and signal == "Gyroscope"
                and not (two_parts and sid in ["6306", "6307"])
            )
            rows.append(
                clip["meta"]
                | dict(
                    sensor=sid,
                    part=part,
                    signal=signal,
                    model="two_parts" if two_parts else "three_parts",
                    score=score,
                    size_ratio=ratio,
                    seconds=clip["seconds"],
                    source_is_target=self_reference,
                    frame_tilt_deg=clip["tilt"][sid],
                )
            )
    return rows


def pattern_rows(clip):
    matrix = np.column_stack([clip["gyro"][sid] for sid in PARTS])
    matrix -= matrix.mean(0)
    raw_singular = np.linalg.svd(matrix, compute_uv=False)
    raw_share = np.cumsum(raw_singular**2) / np.sum(raw_singular**2)
    spread = matrix.std(0)
    matrix /= np.where(spread > 1e-10, spread, 1.0)
    _, singular, vectors = np.linalg.svd(matrix, full_matrices=False)
    power = singular**2
    share = np.cumsum(power) / power.sum()
    counts = dict(
        raw_k80=int(np.searchsorted(raw_share, 0.8) + 1),
        raw_k90=int(np.searchsorted(raw_share, 0.9) + 1),
        raw_pc3=float(raw_share[2]),
    )
    counts.update(
        k80=int(np.searchsorted(share, 0.8) + 1),
        k90=int(np.searchsorted(share, 0.9) + 1),
        pc1=float(share[0]),
        pc3=float(share[2]),
    )
    return dict(clip["meta"] | counts), vectors[:3]


def standing_results(clips):
    ratios = ratio_settings(clips)
    signals = pd.DataFrame(
        [
            row
            for clip in clips
            for model in [False, True]
            for row in chain_prediction(clip, ratios, model)
        ]
    )
    signals.to_csv(HERE / "chain_signals.csv", index=False)
    summary = []
    for cohort in ["development", "evaluation", "all"]:
        frame = signals if cohort == "all" else signals[signals.cohort.eq(cohort)]
        per_person = frame.groupby(
            [
                "subject",
                "condition",
                "sensor",
                "part",
                "signal",
                "model",
                "source_is_target",
            ],
            as_index=False,
        )[["score", "size_ratio"]].median()
        for key, group in per_person.groupby(
            ["condition", "sensor", "part", "signal", "model", "source_is_target"]
        ):
            score = group.score.dropna().median()
            summary.append(
                dict(
                    zip(
                        [
                            "condition",
                            "sensor",
                            "part",
                            "signal",
                            "model",
                            "source_is_target",
                        ],
                        key,
                    )
                )
                | dict(
                    cohort=cohort,
                    n=group.subject.nunique(),
                    median_score=score,
                    median_size_ratio=group.size_ratio.median(),
                    passing_people=(
                        (group.score >= 0.6) & group.size_ratio.between(0.8, 1.25)
                    ).sum(),
                )
            )
    summary = pd.DataFrame(summary)
    summary["pass_median"] = summary.median_score.ge(
        0.6
    ) & summary.median_size_ratio.between(0.8, 1.25)
    summary.to_csv(HERE / "chain_summary.csv", index=False)
    patterns, vectors = zip(*(pattern_rows(clip) for clip in clips))
    patterns = pd.DataFrame(patterns)
    reference = np.mean(
        [
            vector.T @ vector
            for clip, vector in zip(clips, vectors)
            if clip["meta"]["cohort"] == "development"
        ],
        axis=0,
    )
    _, directions = np.linalg.eigh(reference)
    reference = directions[:, -3:]
    patterns["subspace_similarity"] = [
        np.linalg.norm(vector @ reference, "fro") ** 2 / 3 for vector in vectors
    ]
    patterns.to_csv(HERE / "movement_patterns.csv", index=False)
    comparisons = []
    for i, a in enumerate(clips):
        for j in range(i + 1, len(clips)):
            b = clips[j]
            if a["meta"]["cohort"] != b["meta"]["cohort"]:
                continue
            similarity = np.linalg.norm(vectors[i] @ vectors[j].T, "fro") ** 2 / 3
            comparisons.append(
                dict(
                    cohort=a["meta"]["cohort"],
                    subject_a=a["meta"]["subject"],
                    subject_b=b["meta"]["subject"],
                    condition_a=a["meta"]["condition"],
                    condition_b=b["meta"]["condition"],
                    same_person=a["meta"]["subject"] == b["meta"]["subject"],
                    similarity=similarity,
                )
            )
    pd.DataFrame(comparisons).to_csv(HERE / "pattern_comparisons.csv", index=False)
    return summary, patterns


def stride_results(clips):
    rows = []
    reference = pd.read_csv(
        RUN / "real_full_features.csv", dtype={"sensors": str, "sway_feature_id": str}
    )
    for (cohort, subject), group in clips.groupby(["cohort", "subject"]):
        observed = {"left": [], "right": []}
        for row in group.to_dict("records"):
            path = Path(row["clip"]) / "comparison/real_temporal.csv"
            temporal = pd.read_csv(path)
            if "feature" not in temporal:
                continue
            for side in observed:
                observed[side].extend(
                    temporal.loc[
                        temporal.feature.eq("stride_time") & temporal.side.eq(side),
                        "value",
                    ]
                    .dropna()
                    .tolist()
                )
        whole = {}
        for side, times in [
            *observed.items(),
            ("both_pooled", observed["left"] + observed["right"]),
        ]:
            times = np.array(times, float)
            times = times[np.isfinite(times) & (times > 0)]
            for feature in ["stride_time_cv", "stride_time_sd"]:
                if side == "both_pooled":
                    # Reference: the equal-weight mean of the two full-walk sides, as for the bilateral row.
                    full = np.mean([whole[feature, "left"], whole[feature, "right"]])
                else:
                    target = (
                        reference.loc[
                            reference.task.eq("walk")
                            & reference.subject.eq(subject)
                            & reference.feature.eq(feature)
                            & reference.side.eq(side),
                            "value",
                        ]
                        .dropna()
                        .unique()
                    )
                    full = whole[feature, side] = (
                        target[0] if len(target) == 1 else np.nan
                    )
                short = np.std(times, ddof=1) if len(times) >= 5 else np.nan
                if feature.endswith("_cv") and np.isfinite(short):
                    short *= 100 / np.mean(times)
                rows.append(
                    dict(
                        cohort=cohort,
                        subject=subject,
                        side=side,
                        feature=feature,
                        visible_clips=len(group),
                        visible_seconds=group.paired_duration_s.sum(),
                        strides=len(times),
                        pooled=short,
                        full=full,
                    )
                )
    values = pd.DataFrame(rows)
    bilateral = []
    for (cohort, subject, feature), group in values[
        values.side.isin(["left", "right"])
    ].groupby(["cohort", "subject", "feature"]):
        if set(group.side) != {"left", "right"}:
            continue
        pair = group.set_index("side")
        both = pair.loc[["left", "right"]]
        pooled = both.pooled.mean() if both.pooled.notna().all() else np.nan
        full = both.full.mean() if both.full.notna().all() else np.nan
        bilateral.append(
            dict(
                cohort=cohort,
                subject=subject,
                side="bilateral",
                feature=feature,
                visible_clips=both.visible_clips.min(),
                visible_seconds=both.visible_seconds.min(),
                strides=both.strides.min(),
                pooled=pooled,
                full=full,
            )
        )
    values = pd.concat([values, pd.DataFrame(bilateral)], ignore_index=True)
    values.to_csv(HERE / "pooled_strides.csv", index=False)
    summary = []
    rng = np.random.default_rng(1208)
    for cohort in ["development", "evaluation", "all"]:
        frame = values if cohort == "all" else values[values.cohort.eq(cohort)]
        for (feature, side), group in frame.groupby(["feature", "side"]):
            pair = group[["full", "pooled"]].dropna()
            a, b = pair.to_numpy().T
            lower, upper = np.nan, np.nan
            if len(pair) >= 3:
                draws = np.array(
                    [
                        icc(a[i], b[i])
                        for i in rng.integers(len(pair), size=(2000, len(pair)))
                    ]
                )
                if np.isfinite(draws).any():
                    lower, upper = np.nanquantile(draws, [0.025, 0.975])
            summary.append(
                dict(
                    cohort=cohort,
                    feature=feature,
                    side=side,
                    people=group.subject.nunique(),
                    n=len(pair),
                    icc=icc(a, b),
                    icc_lower=lower,
                    icc_upper=upper,
                    median_visible_seconds=group.visible_seconds.median(),
                    median_strides=group.strides.median(),
                    median_pooled=np.median(b) if len(b) else np.nan,
                    median_full=np.median(a) if len(a) else np.nan,
                )
            )
    summary = pd.DataFrame(summary)
    summary["reachable"] = summary.icc.ge(0.75)
    # "stop" needs the whole interval below the target, not only the point value.
    summary["decision"] = np.where(
        summary.reachable,
        "target",
        np.where(summary.icc_upper.lt(0.75), "stop", "undecided"),
    )
    summary.to_csv(HERE / "pooled_stride_agreement.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    HERE.mkdir(exist_ok=True)
    clips = catalog()
    sway = clips[clips.task.eq("sway")]
    walk = clips[clips.task.eq("walk")]
    print(f"1a: {len(sway)} standing clips", flush=True)
    bandwidth_results(sway, args.workers)
    print("1b: standing chain and movement patterns", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        standing = [
            clip
            for clip in pool.map(standing_clip, sway.to_dict("records"))
            if clip is not None
        ]
    standing_results(standing)
    sway[["clip_id", "subject", "cohort", "condition"]].assign(
        status=lambda x: np.where(
            x.clip_id.isin({clip["meta"]["clip_id"] for clip in standing}),
            "scored",
            "insufficient_common_valid_data",
        )
    ).to_csv(HERE / "standing_coverage.csv", index=False)
    print(f"1c: {len(walk)} walking clips", flush=True)
    stride_results(walk)
    sources = [
        Path(__file__),
        HERE.parent / "PLAN.md",
        EXTENSION / "stage_0/evaluation.py",
        EXTENSION / "stage_0/inputs.py",
        FROZEN / "reconstruct_sensors_by_camera/compare_pilot.py",
        FROZEN / "movement_features/main_code/extract_imu_features.py",
        STAGE9,
        RUN / "real_full_features.csv",
        *[root / "dataset_catalog.csv" for root in ROOTS.values()],
    ]
    hashes = {str(path): sha256(path.read_bytes()).hexdigest() for path in sources}
    receipt = dict(
        command=f"python run.py --workers {args.workers}",
        host=platform.node(),
        python=sys.version.split()[0],
        device="Linux CPU",
        standing_clips=len(sway),
        standing_scored=len(standing),
        walking_clips=len(walk),
        walking_people=walk.subject.nunique(),
        inputs_sha256=hashes,
    )
    (HERE / "run_metadata.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        f"Complete: {len(standing)} standing signals, {walk.subject.nunique()} walking participants",
        flush=True,
    )


if __name__ == "__main__":
    main()
