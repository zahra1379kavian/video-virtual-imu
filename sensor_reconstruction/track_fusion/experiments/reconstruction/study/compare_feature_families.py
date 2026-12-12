"""Measure-family agreement on the corrected AllTracker and baseline clips."""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figures"))
sys.path.insert(0, str(HERE.parents[3] / "evaluation/supplement_results"))
from common_supp import is_feature
from s4_atlas import feature_type
from feature_families import GROUP_LABELS, icc_columns, plot_family_agreement

METHODS = ["worn", "body", "routed"]
LABELS = {"body": "GVHMR + WIMUSim", "routed": "Expected-loss routing (AllTracker)"}
MIN_PEOPLE = 10


def family_results(raw, people, keys):
    subjects = sorted(people.subject.unique())
    coverage = (
        people.groupby(keys)[["worn_full", *METHODS]].count().add_suffix("_people")
    )
    coverage["evaluation_people"] = len(subjects)
    coverage["people_with_video"] = (
        people.assign(video=people.clips.gt(0)).groupby(keys).video.sum()
    )

    # Take means on the same clips for worn, baseline, and routed values, then resample participants.
    paired = raw[METHODS].dropna().groupby(level=["subject", *keys])[METHODS].mean()
    values = {
        method: paired[method]
        .unstack("subject")
        .reindex(index=coverage.index, columns=subjects)
        .to_numpy(float)
        .T
        for method in METHODS
    }
    coverage["paired_people"] = np.isfinite(values["worn"]).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for method in LABELS:
            coverage["icc_" + method] = icc_columns(values["worn"], values[method])
    coverage = coverage.reset_index()
    coverage["family"] = [
        feature_type(task, feature, measure, unit)
        for task, feature, measure, unit in coverage[
            ["task", "feature", "measure", "unit"]
        ].itertuples(index=False, name=None)
    ]
    coverage.loc[coverage.signal_source.eq("sensor_coordination"), "family"] = (
        "Sensor coordination"
    )
    sway_rms = (
        coverage.task.eq("sway")
        & coverage.signal_source.eq("stage4")
        & coverage.measure.eq("horizontal_rms_0.1_2Hz")
    )
    coverage.loc[sway_rms, "family"] = "Sway magnitude"
    moving, opened, closed = GROUP_LABELS
    coverage["group"] = np.select(
        [coverage.task.ne("sway"), coverage.condition.eq("eyes_open")],
        [moving, opened],
        default=closed,
    )
    eligible = coverage.feature.map(is_feature) & ~coverage.feature.str.contains(
        "observed_continuous_standing_duration"
    )
    finite = coverage[["icc_body", "icc_routed"]].notna().all(axis=1)
    coverage["figure3_status"] = np.select(
        [~eligible, coverage.paired_people.lt(MIN_PEOPLE), ~finite],
        [
            "recording or diagnostic row",
            "fewer than 10 paired participants",
            "ICC undefined",
        ],
        default="included",
    )
    included = coverage.figure3_status.eq("included")
    if not included.any():
        raise ValueError(
            "No measure families have estimable ICCs on the corrected shared clips"
        )

    matched = {method: val[:, included] for method, val in values.items()}
    samples = np.random.default_rng(20261210).integers(
        0, len(subjects), (2000, len(subjects))
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        draws = np.array(
            [
                [
                    icc_columns(matched["worn"][idx], matched[method][idx])
                    for method in LABELS
                ]
                for idx in samples
            ]
        )
    rows = []
    kept = coverage[included].reset_index(drop=True)
    for (group, family), features in kept.groupby(["group", "family"]):
        medians = np.nanmedian(draws[:, :, features.index], axis=2)
        for j, (method, label) in enumerate(LABELS.items()):
            lower, upper = np.nanquantile(medians[:, j], [0.025, 0.975])
            rows.append(
                dict(
                    group=group,
                    family=family,
                    features=len(features),
                    method=label,
                    median_icc=features["icc_" + method].median(),
                    lower=lower,
                    upper=upper,
                    min_paired_people=features.paired_people.min(),
                    max_paired_people=features.paired_people.max(),
                )
            )
    return coverage, pd.DataFrame(rows)


def publish_families(raw, people, keys, out):
    coverage, table = family_results(raw, people, keys)
    coverage.to_csv(out / "fig3_feature_coverage.csv", index=False)
    table.to_csv(out / "table_agreement_by_family.csv", index=False)
    path = out / "fig3_agreement_by_measure_family.png"
    plot_family_agreement(table, path, LABELS["body"], LABELS["routed"], "AllTracker")
    print(f"Saved {path}", flush=True)
