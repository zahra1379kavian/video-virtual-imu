"""Main features, like for like: worn and virtual values taken from the same video clips.

feature_status.csv compares virtual features (computed on the video clips, about 22 passes of 6 s per person in
walking) with worn features computed on the whole recording (the full 6-minute walk). That mixes two things: the
reconstruction error and the different time coverage. This script removes the second one. It uses the study's stored
clip-level values (the pairing of lib/features.py): a clip counts only if the worn sensors, the body model and the
report's pipeline all have a value for it, clips are averaged within person, and a feature needs ten people.

For every main feature it reports, for the body model and the report's pipeline:
  agreement with the worn sensors on the same clips (Spearman and ICC(A,1) over people, mean over sides and axes)
  relation to the Clinical Frailty Scale of the worn value on those clips and of the virtual value
Exploratory: every participant has been used before. Only aggregates are written.

Run: source Claude_try/env.sh; $py Claude_try/literature_features/feature_status_same_clips.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features  # noqa: E402  (Claude_try/lib, on the path through env.sh)
import feature_status as fs  # noqa: E402

TASK = {"walking": ["walk"], "tug": ["tug"], "sit_to_stand": ["sit_to_stand"], "turn_360": ["turn_360"],
        "sway_eyes_open": ["sway"], "sway_eyes_closed": ["sway"]}


def rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return features.rank_r(a[ok], b[ok]) if ok.sum() >= 10 else np.nan


if __name__ == "__main__":
    table, person = features.agreement(["body", "rout"], roles=("development", "explore", "confirm"), return_people=True)
    clinical = pd.read_csv(fs.CLINICAL, low_memory=False)
    clinical["value"] = pd.to_numeric(clinical.value, errors="coerce")
    cfs = clinical.pivot_table(index="subject", columns="feature", values="value")["Clinical Frailty Scale score"]
    cfs.index = cfs.index.astype(str)
    person["cfs"] = person.subject.astype(str).map(cfs)
    print("tasks:", sorted(table.task.unique()), "| conditions:", sorted(table.condition.unique())[:12])
    whole = pd.read_csv(HERE / "feature_status.csv").set_index(["task", "feature"])
    rows = []
    for task, entries in fs.MAIN.items():
        for feature, _ in entries:
            t = table[table.feature.eq(feature) & table.task.isin(TASK[task])]
            p = person[person.feature.eq(feature) & person.task.isin(TASK[task])]
            if task.startswith("sway"):
                key = "close" if task.endswith("closed") else "open"
                t, p = t[t.condition.str.contains(key)], p[p.condition.str.contains(key)]
            row = dict(task=task, feature=feature, agreement_whole_recording=whole.agreement_body_model.get((task, feature), np.nan),
                       agreement_whole_recording_report=whole.agreement_report_pipeline.get((task, feature), np.nan),
                       frailty_worn_whole_recording=whole.frailty_worn.get((task, feature), np.nan))
            if len(t):
                for name, label in (("body", "body_model"), ("rout", "report_pipeline")):
                    m = t[t.method.eq(name)]
                    row["agreement_same_clips_" + label] = float(m.spearman.mean())
                    row["icc_same_clips_" + label] = float(m.icc.mean())
                row["people"] = int(t.people.median())
                keys = [k for k in features.KEYS if k in p.columns]
                groups = [g for _, g in p.groupby(keys, sort=False)]
                for column, label in (("worn", "frailty_worn_same_clips"), ("body", "frailty_body_model_same_clips"), ("rout", "frailty_report_pipeline_same_clips")):
                    row[label] = float(np.nanmean([rho(g[column].to_numpy(float), g.cfs.to_numpy(float)) for g in groups]))
            rows.append(row)
    out = pd.DataFrame(rows)
    out.round(3).to_csv(HERE / "feature_status_same_clips.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 200)
    show = out.rename(columns=lambda c: c.replace("agreement_", "agr_").replace("_same_clips", "_clips").replace("_whole_recording", "_whole")
                      .replace("body_model", "body").replace("report_pipeline", "report"))
    show["feature"] = show.feature.str.replace("sway_extended_lumbar_acceleration_", "ext_").str.replace("sway_acceleration_", "sway_")
    print(show.round(2).to_string(index=False))
    a = out.agreement_same_clips_report_pipeline.dropna()
    print(f"\nsame clips, report's pipeline: {len(a)} entries; agreement >= 0.75: {(a >= .75).sum()}, 0.5-0.75: {((a >= .5) & (a < .75)).sum()}, < 0.5: {(a < .5).sum()}")
    b = out.agreement_same_clips_body_model.dropna()
    print(f"same clips, body model:        {len(b)} entries; agreement >= 0.75: {(b >= .75).sum()}, 0.5-0.75: {((b >= .5) & (b < .75)).sum()}, < 0.5: {(b < .5).sum()}")
