"""Check reconstructed outputs against the archive and initial stationary experiment."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from compare_gait import OUT, walks
from prepare import study
from score_events import gait_features


def timing_means(data):
    catalog = study.catalog().query("task=='walk' and cohort=='evaluation'")
    events = study.m.p.read(study.m.OUT / "walking_events.pkl")
    rows = events.query(
        "cohort=='evaluation' and event_table=='temporal' and method in ['routed','worn']"
    )
    reference = rows.groupby(["clip_id", "method", "feature", "side"]).value.mean()
    n = 0
    for clip, w in zip(catalog.clip_id, data, strict=True):
        for name, source in [("ref", "worn"), ("current", "routed")]:
            for (feature, side), value in gait_features(w, name).items():
                if feature in {
                    "step_time",
                    "stride_time",
                    "stance_time",
                    "swing_time",
                    "double_support_time",
                }:
                    if not np.isclose(
                        value,
                        reference[clip, source, feature, side],
                        rtol=0,
                        atol=1e-10,
                    ):
                        raise ValueError(
                            "Timing extraction does not reproduce the archive"
                        )
                    n += 1
    expected = reference.index.get_level_values("feature").str.endswith("_time").sum()
    assert expected == n
    print("Temporal means recovered from the archived project", n)


def check_results():
    old = OUT.parents[1] / "results"
    detection = pd.read_csv(old / "detection.csv").set_index("method")
    threshold = (
        pd.read_csv(OUT / "thresholds.csv").query("side=='both'").set_index("method")
    )
    for a, b in [("current", "routed"), ("adjusted", "tuned")]:
        np.testing.assert_allclose(
            threshold.loc[a, "still_f1"], detection.loc[b, "f1"], atol=1e-12
        )
    previous = pd.read_csv(old / "spatial.csv").query(
        "method=='tuned' and comparator=='routed'"
    )
    new = pd.read_csv(OUT / "threshold_errors.csv").query(
        "method=='adjusted' and comparator=='current' and side=='both' and unit=='clip'"
    )
    for field in ["people", "value", "reference", "delta", "low", "high"]:
        np.testing.assert_allclose(
            previous.set_index("metric").sort_index()[field],
            new.set_index("metric").sort_index()[field],
            rtol=0,
            atol=1e-10,
        )
    assert (threshold.ref_strides == threshold.matched + threshold.missed).all()
    assert (threshold.pred_strides == threshold.matched + threshold.extra).all()
    events = pd.read_csv(OUT / "events.csv")
    assert (events.matches <= events[["reference", "detected"]].min(axis=1)).all()
    assert events.groupby(["scope", "side", "event"]).reference.nunique().eq(1).all()
    for path in OUT.glob("*.csv"):
        assert not {"subject", "person", "clip_id", "walk"} & set(
            pd.read_csv(path).columns
        )
    print("Agreement, counts and aggregate output checks passed")


if __name__ == "__main__":
    timing_means(walks(Path(sys.argv[1])))
    check_results()
