"""Experiment 11, step 4. Compare the fall-classification results of the signal sets (PLAN.md).

Reads the finished runs (summary, held-out pairs, 500 shuffles) of
  worn, rout, body        the project's existing results, unchanged
  <set>                   Claude_try/private/fall/<set>/results/main_run
and writes aggregate tables to Claude_try/tables/11_fall/. Participant identifiers are used only to resample people.

Run with a clean PYTHONPATH:  python compare.py --sets a40_hyb5,a40_r_mount_eq2,a40_tr_v2,delivered_hyb5,rout_check
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
CLAUDE_TRY = HERE.parents[2]
PRIVATE = Path(os.environ.get("CLAUDE_TRY_PRIVATE", CLAUDE_TRY / "private"))
EXISTING = Path(os.environ.get("FALL_PROJECT", Path.home() / "fall_project")) / "classification_predictio_task/results/Claude_suggestion_FPF"
REFERENCE = dict(worn=EXISTING / "main_run", rout=EXISTING / "virtual_IMU/main_run", body=EXISTING / "virtual_IMU/gvhmr_wimusim/main_run")
OUT = CLAUDE_TRY / os.environ.get("CLAUDE_TRY_FALL_TABLES", "tables/11_fall")     # later rounds write elsewhere
TASKS = ["walking", "turn_360", "sit_to_stand", "tug", "sway_eyes_open", "sway_eyes_closed"]
ARMS = {"embedding+features": "fpf", "features": "features", "embedding": "encoder"}
KEYS = ["label", "task", "arm"]
DRAWS, SEED = 2000, 20261224


def folder(name):
    return REFERENCE.get(name, PRIVATE / "fall" / name / "results/main_run")


def load(name, table):
    frame = pd.read_csv(folder(name) / f"{table}.csv")
    return frame[frame.analysis.eq("paired") & frame.modality.eq("imu")]


def auc_table(names):
    columns = [load(n, "summary").set_index(KEYS).auc.rename(n) for n in names]
    table = pd.concat(columns, axis=1).reset_index()
    table["task"] = pd.Categorical(table.task, TASKS)
    mean = table.groupby(["label", "arm"], observed=True)[names].mean().reset_index().assign(task="mean")
    return pd.concat([table.astype({"task": str}).sort_values(KEYS), mean], ignore_index=True)


def wins(name, label, arm):
    """Per test: cases x controls matrix of held-out pair outcomes, with the people's identifiers."""
    pairs = load(name, "pairs")
    pairs = pairs[pairs.label.eq(label) & pairs.arm.eq(arm)]
    return {task: g.pivot(index="case", columns="control", values="correct") for task, g in pairs.groupby("task")}


def resampled_mean(tables, people, counts):
    """Mean over tests of the AUC when person p counts counts[p] times. counts: (draws, people)."""
    total = np.zeros(len(counts))
    for task in TASKS:
        m = tables[task]
        wc = counts[:, people.get_indexer(m.index)]
        wk = counts[:, people.get_indexer(m.columns)]
        den = wc.sum(1) * wk.sum(1)
        num = np.einsum("dc,ck,dk->d", wc, m.to_numpy(float), wk)
        total += np.where(den > 0, num / np.maximum(den, 1), np.nan)
    return total / len(TASKS)


def differences(names, base, label, arm):
    a = wins(base, label, arm)
    people = pd.Index(sorted(set().union(*[set(m.index) | set(m.columns) for m in a.values()])))
    rng = np.random.default_rng(SEED)
    counts = np.stack([np.bincount(rng.integers(len(people), size=len(people)), minlength=len(people)) for _ in range(DRAWS)])
    base_draws = resampled_mean(a, people, counts)
    null = {n: load(n, "permutation") for n in set(names) | {base}}
    null = {n: f[f.label.eq(label) & f.arm.eq(arm)].pivot(index="permutation", columns="task", values="auc")[TASKS].mean(1) for n, f in null.items()}
    observed = {n: np.mean([wins(n, label, arm)[t].to_numpy(float).mean() for t in TASKS]) for n in set(names) | {base}}
    rows = []
    for n in names:
        b = wins(n, label, arm)
        for task in TASKS:
            assert b[task].index.equals(a[task].index) and b[task].columns.equals(a[task].columns), "different people"
        draws = resampled_mean(b, people, counts) - base_draws
        draws = draws[np.isfinite(draws)]
        shuffled = (null[n] - null[base]).to_numpy()
        diff = observed[n] - observed[base]
        changed = int(sum(np.abs(b[t].to_numpy(float) - a[t].to_numpy(float)).sum() for t in TASKS))
        rows.append(dict(label=label, model=ARMS[arm], set=n, against=base, mean_auc=observed[n], mean_auc_against=observed[base], difference=diff,
                         ci_low=np.percentile(draws, 2.5), ci_high=np.percentile(draws, 97.5),
                         shuffled_low=np.percentile(shuffled, 2.5), shuffled_high=np.percentile(shuffled, 97.5),
                         p_shuffled=(1 + int((np.abs(shuffled) >= abs(diff) - 1e-12).sum())) / (1 + len(shuffled)),
                         pairs=int(sum(a[t].size for t in TASKS)), pairs_changed=changed))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", required=True)
    args = parser.parse_args()
    sets = args.sets.split(",")
    names = ["worn", "rout", "body"] + sets
    OUT.mkdir(parents=True, exist_ok=True)
    table = auc_table(names)
    table.round(4).to_csv(OUT / "auc_by_test.csv", index=False)
    pvalues = pd.concat([load(n, "summary").assign(set=n)[["set"] + KEYS + ["n", "cases", "pairs", "pairs_correct", "auc", "auc_ci_low", "auc_ci_high",
                                                                 "shuffled_labels_auc", "permutation_p", "permutation_p_best_of_36"]] for n in names])
    pvalues.round(4).to_csv(OUT / "results_by_set.csv", index=False)
    rows = []
    for label in ["prior2", "recurrent"]:
        for arm in ARMS:
            rows += differences([n for n in names if n != "rout"], "rout", label, arm)
            rows += differences([n for n in names if n != "worn"], "worn", label, arm)
    diff = pd.DataFrame(rows)
    diff.round(4).to_csv(OUT / "differences.csv", index=False)
    pd.set_option("display.width", 250)
    main_rows = table[table.label.eq("prior2") & table.arm.eq("embedding+features")].drop(columns=["label", "arm"]).set_index("task")
    print("Two or more falls in the previous year, FPF, virtual IMU only, held-out AUC\n", main_rows.round(3).to_string())
    show = diff[diff.label.eq("prior2") & diff.model.eq("fpf")].drop(columns=["label", "model"])
    print("\nMean over six tests, differences\n", show.round(3).to_string(index=False))
    print("\nOther models and outcome (mean over six tests)\n",
          table[table.task.eq("mean")].drop(columns="task").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
