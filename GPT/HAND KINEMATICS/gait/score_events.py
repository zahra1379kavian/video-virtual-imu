"""Event agreement with the worn detector and effects on gait timing measures."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from preprocessing.imu.movement_phase.algorithms import PARAMETERS, gait_labels
from preprocessing.imu.movement_phase.evaluation import match_events

from compare_gait import OUT, folds, paired_stats, ratios, strata, walks
from prepare import SIDES, imu

MAIN = ("current", "offset", "frame", "gru", "fill")


def fill_gaps(current, proposed, t):
    """Keep existing events and add disjoint swings with sufficiently spaced ICs."""
    selected = list(map(tuple, current))
    for a, b in proposed:
        if all(
            (b < start or end < a) and abs(t[end] - t[b]) >= PARAMETERS["min_stride_s"]
            for start, end in selected
        ):
            selected.append((a, b))
    return np.asarray(sorted(selected), dtype=int).reshape(-1, 2)


def attach(data, directory):
    seen = set()
    for k, _, test_ids in folds(data):
        row, pred = pickle.loads((directory / f"events{k}.pkl").read_bytes())
        assert row["fold"] == k and set(pred) == {
            i for i, w in enumerate(data) if w["person"] in test_ids
        }
        assert not seen.intersection(pred)
        for i, outputs in pred.items():
            data[i].update(outputs)
            w = data[i]
            w["fill"] = {
                s: fill_gaps(w["current"][s], w["gru"][s], w["t"]) for s in SIDES
            }
        seen.update(pred)
    assert len(seen) == len(data)


def event_counts(data):
    rows = []
    models = [*MAIN, *[name + str(i) for name in ("frame", "gru") for i in range(1, 4)]]
    for w in data:
        for side in SIDES:
            for col, event in enumerate(("TC", "IC")):
                for straight in (False, True):
                    ref = w["ref"][side][:, col]
                    if straight:
                        ref = ref[w["ref_lane"][ref]]
                    a = w["t"][ref]
                    for method in models:
                        if straight and method not in MAIN:
                            continue
                        idx = w[method][side][:, col]
                        if straight:
                            idx = idx[w["lane"][idx]]
                        b = w["t"][idx]
                        tolerances = (
                            (50, 100, 150)
                            if method in MAIN and not straight
                            else (100,)
                        )
                        for ms in tolerances:
                            pairs = match_events(a, b, ms / 1000)
                            delta = [1000 * (b[j] - a[i]) for i, j in pairs]
                            rows.append(
                                (
                                    w["person"],
                                    w["clock"],
                                    side,
                                    event,
                                    straight,
                                    method,
                                    ms,
                                    len(a),
                                    len(b),
                                    len(pairs),
                                    sum(map(abs, delta)),
                                    sum(delta),
                                )
                            )
    return pd.DataFrame(
        rows,
        columns=[
            "person",
            "clock",
            "side",
            "event",
            "straight",
            "method",
            "ms",
            "ref",
            "pred",
            "tp",
            "absolute",
            "signed",
        ],
    )


def event_tables(df):
    primary = df[(~df.straight) & (df.ms == 100)]
    main = primary[primary.method.isin(MAIN)]
    scopes = {
        "all": primary,
        "straight": df[df.straight],
        "clock_le_100ms": main[main.clock <= 0.100001],
        "clock_le_75ms": main[main.clock <= 0.075001],
    }
    reports = []
    paired = []
    for scope, frame in [
        *scopes.items(),
        ("all_50", df[df.ms == 50]),
        ("all_150", df[df.ms == 150]),
    ]:
        for side, table in strata(frame):
            if side != "both" and scope != "all":
                continue
            for event, part in table.groupby("event"):
                scores = {}
                for method, d in part.groupby("method"):
                    s = ratios(d)
                    total = d.groupby("person").sum(numeric_only=True)
                    s["mae_ms"] = total.absolute / total.tp.replace(0, np.nan)
                    s["bias_ms"] = total.signed / total.tp.replace(0, np.nan)
                    reports.append(
                        dict(
                            scope=scope,
                            side=side,
                            event=event,
                            method=method,
                            tolerance_ms=d.ms.iloc[0],
                            people=s.f1.count(),
                            reference=d.ref.sum(),
                            detected=d.pred.sum(),
                            matches=d.tp.sum(),
                            **s.mean(),
                        )
                    )
                    scores[method] = s.f1
                wide = pd.DataFrame(scores)
                for method, base in [
                    ("gru", "current"),
                    ("gru", "offset"),
                    ("gru", "frame"),
                    ("offset", "current"),
                    ("fill", "current"),
                ]:
                    paired.append(
                        dict(
                            scope=scope,
                            side=side,
                            event=event,
                            method=method,
                            comparator=base,
                            **paired_stats(wide, method, base),
                        )
                    )
    result = pd.DataFrame(reports)
    result.to_csv(OUT / "events.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "event_differences.csv", index=False)
    print(result.query("scope=='all' and side=='both'").round(4).to_string(index=False))


def gait_features(w, method):
    """Preserve the existing task labels and rules for complete straight cycles."""
    lane = w["ref_lane" if method == "ref" else "lane"]
    task = np.where(lane, "straight_walking", "excluded")
    trial = {"t": w["t"], "fs": w["fs"]}
    # gait_labels requires a mid-swing index. No measure below uses that event.
    contacts = {
        s: [{"tc": a, "mid": (a + b) // 2, "ic": b} for a, b in w[method][s]]
        for s in SIDES
    }
    legs, events, cycles = gait_labels(trial, contacts, task, PARAMETERS)
    phase = {
        "lanes": {"task": task, **{s + "_shank_foot": legs[s] for s in SIDES}},
        "gait_method": "shank_foot",
        "events": events,
        "cycles": cycles,
    }
    obs = imu.temporal_features(trial, phase)
    features = {}
    steps = [x["value"] for x in obs if x["feature"] == "step_time"]
    if steps:
        features["cadence", "both"] = 60 / np.mean(steps)
    for name in (
        "step_time",
        "stride_time",
        "stance_time",
        "swing_time",
        "double_support_time",
    ):
        for s in SIDES:
            vals = [x["value"] for x in obs if x["side"] == s and x["feature"] == name]
            if vals:
                features[name, s] = np.mean(vals)
            if name == "step_time" and len(vals) > 1:
                features["step_time_sd", s] = np.std(vals, ddof=1)
    if all(("swing_time", s) in features for s in SIDES):
        features["swing_ratio", "both"] = (
            features["swing_time", "right"] / features["swing_time", "left"]
        )
    return features


def timing_tables(data):
    observations = []
    for i, w in enumerate(data):
        for method in ("ref", *MAIN):
            for (metric, side), value in gait_features(w, method).items():
                observations.append((i, w["person"], metric, side, method, value))
    raw = pd.DataFrame(
        observations, columns=["walk", "person", "metric", "side", "method", "value"]
    )
    df = raw.pivot(
        index=["walk", "person", "metric", "side"], columns="method", values="value"
    ).reset_index()
    shared = []
    metrics = []
    for metric, table in df.dropna(subset=["ref"]).groupby("metric"):
        scale = 1 if metric in ("cadence", "swing_ratio") else 1000
        common = table.dropna(subset=list(MAIN))
        for method in MAIN:
            e = (common[method] - common.ref).abs() * scale
            by_person = e.groupby(common.person).mean()
            shared.append(
                {
                    "metric": metric,
                    "method": method,
                    "available": table[method].count(),
                    "worn": len(table),
                    "common": len(common),
                    "people": len(by_person),
                    "mae": by_person.mean(),
                }
            )
        for m, ref in [
            ("gru", "current"),
            ("gru", "offset"),
            ("gru", "frame"),
            ("offset", "current"),
            ("fill", "current"),
        ]:
            paired = table.dropna(subset=[m, ref])
            errors = paired[[m, ref]].sub(paired.ref, axis=0).abs() * scale
            person = errors.groupby(paired.person).mean()
            metrics.append(
                dict(
                    metric=metric,
                    method=m,
                    comparator=ref,
                    shared=len(paired),
                    **paired_stats(person, m, ref),
                )
            )
    pd.DataFrame(shared).to_csv(OUT / "gait_timing.csv", index=False)
    out = pd.DataFrame(metrics)
    out.to_csv(OUT / "timing_differences.csv", index=False)
    print(
        out.query("method=='gru' and comparator=='current'")
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    data = walks(folder)
    attach(data, folder)
    event_tables(event_counts(data))
    timing_tables(data)
