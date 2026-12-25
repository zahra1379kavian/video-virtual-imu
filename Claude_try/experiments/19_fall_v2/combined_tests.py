"""Experiment 19, extra row: one fall model per modality that reads all six tests together.

The project's analysis fits one model per test. Here, for each source (virtual IMU, video), the six tests' encoder
values are placed side by side (6 x 512 columns) and so are their movement features; everything after that is the
project's own procedure, called from its modules and not re-implemented:
  encoder model         ridge on the standardised, rotated encoder values                     (evaluate.rotate, resample.fit)
  features model        one feature per construct, 75% presence, median fill, standardise;
                        the 20 best by a training-set F test; ridge                           (resample.transform, rankings)
  encoder + features    mean of the two models' held-out differences
  IMU + video           mean of the two sources' held-out differences
  validation            leave one case and one control out; 500 label shuffles (the project's own shuffles, cut to
                        the people used here); range of the AUC when one case is omitted
The 20-feature limit is unchanged, so the features model picks 20 from all tests' features.
People: those in the paired cohort of every test (a person missing one test has no encoder values for it).

Nothing in the project is edited. The six per-test rows are read from the set's finished run; the new row is written to
Claude_try/tables/19_fall_v2/combined_tests_<set>.csv and the figures to Claude_try/figures/fall_combined/<set>/.

Run with a clean PYTHONPATH (not Claude_try/env.sh):
    ~/fall_project/.venv/bin/python combined_tests.py --set gvhmr_wimusim      (the project's body-model run)
    ~/fall_project/.venv/bin/python combined_tests.py --set a40v2_oe           (round two; any set of experiment 11/19)
    ~/fall_project/.venv/bin/python combined_tests.py --set rout               (the report's routed export)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import os
from pathlib import Path
import sys

for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
CLAUDE_TRY = HERE.parents[2]
PROJECT = Path(os.environ.get("FALL_PROJECT", Path.home() / "fall_project"))
ROW, ROW_NAME = "all_tests", "All six tests"
SHUFFLES = 500
BLOCKS = DRAWS = None            # set in the parent, inherited by forked workers


def setup(name):
    """Point the project's package at one signal set, read-only, before it is imported."""
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.chdir(PROJECT)
    sys.path.insert(0, str(PROJECT))
    if name == "gvhmr_wimusim":
        os.environ["FPF_VIRTUAL_SOURCE"] = "gvhmr_wimusim"            # the package's own folders for that run
    elif name != "rout":
        sys.path.insert(0, str(CLAUDE_TRY / "experiments/11_fall_classification"))
        import run_fall
        run_fall.redirect(name)


def pooled(ev, resample, cohort, source, tasks):
    """The tests' blocks side by side: encoder values, features, construct ids (kept distinct by test), camera rank."""
    blocks = [resample.data(task, cohort, source) for task in tasks]
    construct, start = [], 0
    for b in blocks:
        construct.append(b[2] + start)
        start += int(b[2].max()) + 1 if len(b[2]) else 0
    return (np.concatenate([b[0] for b in blocks], axis=1), np.concatenate([b[1] for b in blocks], axis=1),
            np.concatenate(construct), np.concatenate([b[3] for b in blocks]))


def pairs(job):
    """One worker's share of the held-out pairs: wins by draw, source and model; and each true case-control pair."""
    first, step = job
    from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev
    from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU import resample
    labels, counts = DRAWS, [ev.FEATURE_COUNT]
    indices = np.arange(labels.shape[1])
    result, total, observed = np.zeros((len(labels), 3, 3)), np.zeros(len(labels), dtype=int), []
    for pair, (a, b) in enumerate(combinations(indices, 2)):
        if pair % step != first:
            continue
        draws = np.flatnonzero(labels[:, a] != labels[:, b])
        if not len(draws):
            continue
        train = indices[(indices != a) & (indices != b)]
        y = labels[draws][:, train].astype(float)
        delta = np.empty((len(draws), 2, 2))
        for source, block in enumerate(BLOCKS):
            (x, z), left, right = resample.transform(block, train, [a, b])
            order = resample.rankings(left, y, counts)
            size = min(counts[0], left.shape[1])
            for i in range(len(draws)):
                scores = resample.fit(x, y[i], z, ev.STRENGTH)
                delta[i, source, 0] = scores[0] - scores[1]
                u, v = ev.rotate(left[:, order[i, :size]], right[:, order[i, :size]])
                scores = resample.fit(u, y[i], v, ev.STRENGTH)
                delta[i, source, 1] = scores[0] - scores[1]
        fused = np.concatenate([delta, delta.mean(axis=1, keepdims=True)], axis=1)           # imu, video, combined
        fused = np.concatenate([fused, fused.mean(axis=2, keepdims=True)], axis=2)           # encoder, features, both
        sign = 2 * labels[draws, a].astype(float) - 1
        wins = .5 + .5 * np.sign(fused * sign[:, None, None])
        result[draws] += wins
        total[draws] += 1
        if draws[0] == 0:                                                                    # the true labels
            case, control = (a, b) if labels[0, a] == 1 else (b, a)
            observed.append((case, control, wins[0]))
    return result, total, observed


def evaluate(label, workers, tasks=None, shuffles=SHUFFLES):
    """tasks=None: all six tests together. A single test reproduces the project's own row (used by --check)."""
    from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev
    from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU import inputs, resample
    global BLOCKS, DRAWS
    state = ev.STATE
    truth = ev.legacy.make_label(state["labels"], label).dropna().astype(int)
    index = ev.LABELS.index(label)
    tasks = list(ev.TASKS) if tasks is None else tasks
    values = np.stack([truth.to_numpy()] + [np.random.default_rng([i, index]).permutation(truth.to_numpy()) for i in range(shuffles)])
    everyone = set.intersection(*[set(inputs.cohorts(state, task)["paired"]) for task in tasks])
    cohort = sorted(s for s in everyone if s in truth.index)
    DRAWS = values[:, truth.index.get_indexer(cohort)]
    assert DRAWS[0].sum() >= ev.MINIMUM_CASES and DRAWS.sum(1).min() >= 2
    BLOCKS = [pooled(ev, resample, cohort, source, tasks) for source in ("imu", "video")]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(pairs, [(i, workers) for i in range(workers)]))
    wins, total = sum(p[0] for p in parts), sum(p[1] for p in parts)
    cases = DRAWS.sum(1)
    np.testing.assert_array_equal(total, cases * (len(cohort) - cases))
    scores = wins / total[:, None, None]
    observed = [o for p in parts for o in p[2]]
    case_ids = sorted({o[0] for o in observed})
    summary, null = [], []
    for m, modality in enumerate(["imu", "video", "combined"]):
        for j, arm in enumerate(ev.ARMS):
            table = pd.DataFrame([(c, k, w[m, j]) for c, k, w in observed], columns=["case", "control", "correct"]).pivot(index="case", columns="control", values="correct").to_numpy()
            assert abs(table.mean() - scores[0, m, j]) < 1e-12
            omit = [np.delete(table, i, axis=0).mean() for i in range(len(case_ids))]
            shuffled = scores[1:, m, j]
            if not shuffles:
                summary.append(dict(label=label, task=tasks[0], modality=modality, arm=arm, auc=float(scores[0, m, j])))
                continue
            summary.append(dict(label=label, analysis="paired", task=ROW, modality=modality, arm=arm, n=len(cohort), cases=int(cases[0]),
                                pairs=int(total[0]), auc=float(scores[0, m, j]), auc_without_one_case_min=float(min(omit)), auc_without_one_case_max=float(max(omit)),
                                shuffled_labels_auc=float(shuffled.mean()), permutation_p=float((1 + (shuffled >= scores[0, m, j] - 1e-12).sum()) / (1 + len(shuffled))),
                                features_available=int(BLOCKS[0 if modality != "video" else 1][1].shape[1])))
            null.append(pd.DataFrame(dict(label=label, analysis="paired", task=ROW, modality=modality, arm=arm, auc=shuffled, permutation=np.arange(len(shuffled)))))
    return pd.DataFrame(summary), (pd.concat(null, ignore_index=True) if null else None)


def check(workers):
    """This script's pair loop on one test at a time must give the project's stored AUCs."""
    from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev
    from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU.paths import MAIN
    stored = pd.read_csv(MAIN / "summary.csv")
    stored = stored[stored.analysis.eq("paired") & stored.label.eq("prior2")].set_index(["task", "modality", "arm"]).auc
    worst = 0.0
    for task in ev.TASKS:
        mine = evaluate("prior2", workers, [task], 0)[0].set_index(["task", "modality", "arm"]).auc
        worst = max(worst, float((mine - stored.loc[mine.index]).abs().max()))
    print(f"largest difference to the project's stored per-test AUCs: {worst:.2e}")
    assert worst < 1e-9


def figures(name, summary, null, alpha):
    """The project's own AUC-by-test figure with one more row. Its plotting module is used as it is; only the list of
    rows and the labels are extended in this process."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU.paths import MAIN
    from classification_predictio_task.analysis.Claude_suggestion_FPF import plot_results as results
    font_manager.findfont(font_manager.FontProperties(family="Times New Roman"), fallback_to_default=False)
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
    table = pd.concat([pd.read_csv(MAIN / "summary.csv"), summary], ignore_index=True)
    shuffles = pd.concat([pd.read_csv(MAIN / "permutation.csv"), null], ignore_index=True)
    output = CLAUDE_TRY / "figures/fall_combined" / name
    output.mkdir(parents=True, exist_ok=True)

    def save(fig, folder, stem):
        fig.set_size_inches(13.4, 4.95)
        for ax in fig.axes:
            ax.axhline(.5, color="#8a8f98", lw=.8, zorder=1)                    # the pooled row is a different kind of model
        fig.supxlabel(f"Filled diamonds mark unadjusted p < {alpha:g}. Grey shows the shuffled range up to that cutoff. Lines show the range after omitting one case.\n"
                      "Last row: one model per panel from all six tests' encoder values and features together.", fontsize=11.5)
        fig.savefig(folder / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=.06)
        plt.close(fig)

    results.TASKS = list(results.TASKS) + [ROW]
    results.TASK_NAMES = dict(results.TASK_NAMES) | {ROW: ROW_NAME}
    results.USES = {"imu": "Virtual IMU only", "video": "Video only", "combined": "Virtual IMU + video"}
    results.save, results.ALPHA = save, alpha
    if name == "gvhmr_wimusim":
        results.SHORT = {label: f"GVHMR + WIMUSim  ·  {text}" for label, text in results.SHORT.items()}
    for label in table.label.unique():
        results.auc_figure(table, shuffles, label, output, None)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--alpha", type=float, default=.06)
    parser.add_argument("--check", action="store_true", help="only verify that single-test rows reproduce the stored run")
    args = parser.parse_args()
    setup(args.set)
    from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev
    from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU import inputs
    inputs.load()
    check(args.workers)
    if args.check:
        return
    out = CLAUDE_TRY / "tables/19_fall_v2"
    parts = [evaluate(label, args.workers) for label in ev.LABELS]
    summary, null = pd.concat([p[0] for p in parts], ignore_index=True), pd.concat([p[1] for p in parts], ignore_index=True)
    summary.round(4).to_csv(out / f"combined_tests_{args.set}.csv", index=False)
    private = Path(os.environ.get("CLAUDE_TRY_PRIVATE", CLAUDE_TRY / "private")) / "fall_combined"
    private.mkdir(parents=True, exist_ok=True)
    null.to_csv(private / f"permutation_{args.set}.csv", index=False)
    folder = figures(args.set, summary, null, args.alpha)
    pd.set_option("display.width", 220)
    print(summary[["label", "modality", "arm", "n", "cases", "auc", "auc_without_one_case_min", "auc_without_one_case_max", "permutation_p"]].round(3).to_string(index=False))
    print("figures:", folder)


if __name__ == "__main__":
    main()
