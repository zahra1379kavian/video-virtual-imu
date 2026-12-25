"""Experiment 11, step 5. Do the virtual movement measures rank people as the worn measures do?

The fall models can only use differences between people. For each of the 1,612 measures that exist for both worn and
virtual sensors in the fall analysis, this computes the Spearman correlation across people between the worn value and
the virtual value, for every signal set. No fall label is read.

Two groups of measures are summarised per test:
  all       every matched measure of the test
  picked    measures the existing worn-sensor fall model chose in at least half of its training sets (previous-year
            outcome). Which measures these are was decided by the existing worn run; their agreement is label-free.

Run with a clean PYTHONPATH:  python agreement.py --sets a40_hyb5,a40_r_mount_eq2,a40_tr_v2,delivered_hyb5
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
CLAUDE_TRY = HERE.parents[2]
PRIVATE = Path(os.environ.get("CLAUDE_TRY_PRIVATE", CLAUDE_TRY / "private"))
TASK_ROOT = Path(os.environ.get("FALL_PROJECT", Path.home() / "fall_project")) / "classification_predictio_task"
WORN = TASK_ROOT / "algorithms/tabpfn_3_5/data"
LOCAL = TASK_ROOT / "algorithms/Claude_suggestion_FPF/virtual_IMU/local"
PICKED = TASK_ROOT / "results/Claude_suggestion_FPF/main_run/selected_features.csv"
OUT = CLAUDE_TRY / os.environ.get("CLAUDE_TRY_FALL_TABLES", "tables/11_fall")     # later rounds write elsewhere
KEYS = ["feature", "measure", "task", "condition", "side", "axis", "unit", "signal_source"]
TASKS = ["walking", "turn_360", "sit_to_stand", "tug", "sway_eyes_open", "sway_eyes_closed"]
MIN_PEOPLE = 20


def local(name):
    return {"rout": LOCAL, "body": LOCAL / "gvhmr_wimusim"}.get(name, PRIVATE / "fall" / name / "local")


def measures(folder, modality):
    catalog = pd.read_csv(folder / "feature_catalog.csv")
    catalog = catalog[catalog.modality.eq(modality)].fillna("")
    values = pd.read_csv(folder / "subject_features.csv", usecols=["subject", *catalog.feature_id]).set_index("subject")
    return catalog, values.replace([np.inf, -np.inf], np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", required=True)
    args = parser.parse_args()
    names = ["rout", "body"] + args.sets.split(",")
    worn_catalog, worn = measures(WORN, "imu")
    picked = pd.read_csv(PICKED)
    picked = picked[picked.label.eq("prior2") & picked.analysis.eq("paired") & picked.modality.eq("imu") & picked.share.ge(0.5)]
    rows = []
    for name in names:
        catalog, virtual = measures(local(name), "virtual_imu")
        match = worn_catalog.merge(catalog, on=KEYS, suffixes=("_worn", "_virtual"), validate="one_to_one")
        people = worn.index.intersection(virtual.index)
        for m in match.itertuples():
            pair = pd.concat([worn.loc[people, m.feature_id_worn], virtual.loc[people, m.feature_id_virtual]], axis=1).dropna()
            if len(pair) < MIN_PEOPLE or pair.iloc[:, 0].nunique() < 3 or pair.iloc[:, 1].nunique() < 3:
                continue
            rows.append(dict(set=name, task=m.movement_group_worn, feature_id=m.feature_id_worn, people=len(pair),
                             spearman=pair.corr(method="spearman").iloc[0, 1], picked=m.feature_id_worn in set(picked.feature_id)))
    table = pd.DataFrame(rows)
    # Same measures for every set: keep those every set could score.
    complete = table.groupby("feature_id").set.nunique().eq(len(names))
    table = table[table.feature_id.map(complete)]
    out = []
    for group, frame in [("all", table), ("picked", table[table.picked])]:
        by_task = frame.groupby(["task", "set"]).spearman.agg(["median", "size"]).reset_index()
        overall = frame.groupby(["set"]).spearman.agg(["median", "size"]).reset_index().assign(task="all tests")
        out.append(pd.concat([by_task, overall]).assign(measures=group))
    summary = pd.concat(out).rename(columns={"median": "median_spearman", "size": "n_measures"})
    OUT.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(OUT / "feature_ranking_agreement.csv", index=False)
    pd.set_option("display.width", 250)
    for group in ["all", "picked"]:
        wide = summary[summary.measures.eq(group)].pivot(index="task", columns="set", values="median_spearman").reindex(TASKS + ["all tests"])[names]
        count = summary[summary.measures.eq(group) & summary.set.eq(names[0])].set_index("task").n_measures.reindex(TASKS + ["all tests"])
        print(f"\nMedian Spearman across people, worn against virtual measure ({group} measures)\n", wide.round(3).assign(n=count).to_string())


if __name__ == "__main__":
    main()
