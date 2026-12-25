"""Experiment 22, step d. Leave-pair-out concordance of every clinical variable from each signal set (see PLAN.md).

The fall figure's procedure with the fall label replaced by each clinical variable. For every pair of people the
models are fitted on everyone else and asked which of the two has the higher value; the share of pairs (that differ on
the variable) ordered correctly is the concordance, which for a yes/no variable is the figure's held-out AUC.

Descriptions of a signal set (arms):
  encoder             frozen UniMTS values, standardised and rotated by the project's ev.rotate, ridge
  features            the project's resample.transform (one feature per construct, 75% presence, median fill,
                      standardise), the 20 features with the strongest univariate relation in the training people, ridge
  encoder+features    mean of the two models' held-out differences                      (primary, as in the figure)
  statistics          plain signal statistics of c_descriptors.py, treated like the encoder values
  all three           mean of the three models' held-out differences
Ridge regression on the variable (yes/no as 0/1, others as normal scores of their ranks), penalty 4 by default.
Because the model is linear in the variable, one training split serves every variable and every shuffle.

Stages
  --stage main        penalty 4, 2,000 shuffles of the clinical table across people         -> private/.../main_<set>.npz
  --stage penalty     penalties 0.04 and 400, observed values only                           -> penalty_<set>.npz
  --stage logistic    yes/no variables with the figure's own logistic model, observed only   -> logistic_<set>.npz
  --stage check       the project's logistic functions on its paired cohorts must give the stored AUCs of both figures
  --stage adjusted    added after the first results (post hoc): the ordered clinical variables after removing what
                      sex, age, height and weight explain, 2,000 shuffles                     -> adjusted_<set>.npz

Run with a clean PYTHONPATH:   ~/fall_project/.venv/bin/python d_concordance.py --stage main
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import os
from pathlib import Path
import sys
import time

for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve()
CLAUDE_TRY = HERE.parents[2]
PROJECT = Path(os.environ.get("FALL_PROJECT", Path.home() / "fall_project"))
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE.parent))

from classification_predictio_task.algorithms.Claude_suggestion_FPF import evaluate as ev          # noqa: E402
from classification_predictio_task.algorithms.Claude_suggestion_FPF.virtual_IMU import resample    # noqa: E402
from a_trace_signals import SETS                                                                   # noqa: E402
from b_clinical import VARIABLES                                                                   # noqa: E402

PRIVATE = CLAUDE_TRY / "private/clinical_information"
TASK_ROOT = PROJECT / "classification_predictio_task"
WORN = dict(name="Worn sensors (reference)", local=TASK_ROOT / "algorithms/Claude_suggestion_FPF/local", data=TASK_ROOT / "algorithms/tabpfn_3_5/data")
TASKS = list(ev.TASKS)
TESTSETS = ["all_tests"] + TASKS
ARMS = ["encoder", "features", "encoder+features", "statistics", "all three"]
PENALTY = 4.0
SHUFFLES = 2000
SEED = 20261224
COUNT = ev.FEATURE_COUNT
CHUNK = 6000
STATE = {}                      # inherited by forked workers


# ---------------------------------------------------------------------------------------------------------------------
# inputs
def load_set(key):
    """Per test: encoder values (people x 512), movement features with their construct and camera rank, statistics."""
    worn = key == "worn"
    if worn:
        embeddings = pd.read_csv(WORN["local"] / "embeddings_imu_core4.csv")
        folder, modality = WORN["data"], "imu"
    else:
        folder, modality = SETS[key]["local"], "virtual_imu"
        embeddings = pd.read_csv(folder / "embeddings_imu_all15.csv")
    columns = [f"e{i:03d}" for i in range(512)]
    catalog = pd.read_csv(folder / "feature_catalog.csv").set_index("feature_id")
    catalog = catalog[catalog.modality.eq(modality)]
    frame = pd.read_csv(folder / "subject_features.csv", usecols=["subject", *catalog.index]).set_index("subject").replace([np.inf, -np.inf], np.nan)
    statistics = None if worn else pd.read_csv(PRIVATE / f"descriptors_{key}.csv", index_col=[0, 1])
    out = {}
    for task in TASKS:
        vectors = embeddings[embeddings.task.eq(task)].set_index("subject").sort_index()
        candidates = catalog.loc[frame.columns].loc[lambda f: f.movement_group.eq(task)]
        construct = pd.factorize(candidates[ev.legacy.CONSTRUCT_KEYS].fillna("").astype(str).agg("|".join, axis=1))[0]
        camera = candidates.channel.map(ev.legacy.channel_rank).to_numpy()
        stats = None if worn else statistics.xs(task, level="task")
        out[task] = dict(people=vectors.index.tolist(), encoder=vectors[columns], features=frame[candidates.index], construct=construct, camera=camera,
                         statistics=stats, catalog=candidates)
    return out


def block(data, tasks, cohort):
    """Arrays of the cohort for one test or several side by side (constructs kept distinct by test)."""
    encoder = np.concatenate([data[t]["encoder"].loc[cohort].to_numpy(float) for t in tasks], axis=1)
    features = np.concatenate([data[t]["features"].reindex(cohort).to_numpy(float) for t in tasks], axis=1)
    construct, start = [], 0
    for t in tasks:
        construct.append(data[t]["construct"] + start)
        start += int(data[t]["construct"].max()) + 1 if len(data[t]["construct"]) else 0
    camera = np.concatenate([data[t]["camera"] for t in tasks])
    if data[tasks[0]]["statistics"] is None:
        statistics = np.zeros((len(cohort), 1))
    else:
        statistics = np.concatenate([data[t]["statistics"].loc[cohort].to_numpy(float) for t in tasks], axis=1)
        statistics = statistics[:, np.isfinite(statistics).all(0)]
    return encoder, features, np.concatenate(construct), camera, statistics


def people_of(data, testset):
    tasks = TASKS if testset == "all_tests" else [testset]
    return tasks, sorted(set.intersection(*[set(data[t]["people"]) for t in tasks]))


def clinical():
    table = pd.read_csv(PRIVATE / "clinical_variables.csv", index_col=0)
    kinds = {v[0]: v[3] for v in VARIABLES}
    return table, kinds


def adjusted():
    """Ordered clinical variables with sex, age, height and weight removed (least squares on the normal scores of the
    variable, all people with a value). Asks what a signal knows beyond who the person is."""
    table, kinds = clinical()
    families = {v[0]: v[2] for v in VARIABLES}
    design = np.column_stack([np.ones(len(table)), table[["female", "age", "height_cm", "weight_kg"]].to_numpy(float)])
    out = {}
    for name in table.columns:
        if kinds[name] != "ordered" or families[name] == "Person and body size":
            continue
        keep = table[name].notna().to_numpy()
        y = scores(table.loc[keep, name].to_numpy(), "ordered")
        residual = y - design[keep] @ np.linalg.lstsq(design[keep], y, rcond=None)[0]
        out[name] = pd.Series(residual, index=table.index[keep]).reindex(table.index)
    return pd.DataFrame(out), {name: "ordered" for name in out}


def scores(values, kind):
    """What the ridge model regresses on. A monotone transform of the variable; the concordance does not depend on it."""
    if kind == "binary":
        return values.astype(float)
    return norm.ppf((rankdata(values) - .5) / len(values))


def shuffles(everyone, cohort, count):
    """Row orders of the cohort induced by one master shuffle of all people (so shuffles agree across cohorts)."""
    rng = np.random.default_rng(SEED)
    keys = np.stack([np.arange(len(everyone), dtype=float)] + [rng.random(len(everyone)) for _ in range(count)])
    where = [everyone.index(s) for s in cohort]
    return np.argsort(keys[:, where], axis=1, kind="stable")


# ---------------------------------------------------------------------------------------------------------------------
# one training split, every variable and shuffle
def fold(arrays, train, pair, penalty):
    """Label-independent part of one split: for each linear arm the weights that turn training values into the
    held-out difference; for the features arm the standardised training features and the pair's difference."""
    encoder, features, construct, camera, statistics = arrays
    (x, z), left, right = resample.transform((encoder, features, construct, camera), train, pair)
    g_encoder = (z[0] - z[1]) @ np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T)
    x, z = ev.rotate(statistics[train], statistics[pair])
    g_statistics = (z[0] - z[1]) @ np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T)
    return g_encoder, g_statistics, left, right[0] - right[1]


def features_difference(left, delta, targets, penalty):
    """Held-out difference of the features model for every column of `targets` (training people x columns)."""
    columns = targets.shape[1]
    available = left.shape[1]
    if not available:
        return np.zeros(columns)
    size = min(COUNT, available)
    gram = left.T @ left
    relation = left.T @ targets                                       # proportional to the univariate correlation
    out = np.empty(columns)
    diagonal = np.arange(size)
    for start in range(0, columns, CHUNK):
        part = relation[:, start:start + CHUNK]
        if size < available:
            chosen = np.argpartition(-np.abs(part), size - 1, axis=0)[:size].T          # columns x size
        else:
            chosen = np.broadcast_to(np.arange(available), (part.shape[1], available))
        system = gram[chosen[:, :, None], chosen[:, None, :]]
        system[:, diagonal, diagonal] += size * penalty                # ev.rotate divides the selected block by sqrt(size)
        right_side = np.take_along_axis(part.T, chosen, axis=1)
        weights = np.linalg.solve(system, right_side[:, :, None])[:, :, 0]
        out[start:start + CHUNK] = (delta[chosen] * weights).sum(1)
    return out


def worker(job):
    first, step = job
    arrays, target, penalty, keep_pairs = STATE["arrays"], STATE["target"], STATE["penalty"], STATE["keep_pairs"]
    n, variables, draws = target.shape
    flat = target.reshape(n, variables * draws)
    indices = np.arange(n)
    wins = np.zeros((len(ARMS), variables, draws))
    total = np.zeros((variables, draws))
    observed = np.full((len(ARMS), variables, n, n), np.nan, dtype=np.float32) if keep_pairs else None
    for number, (a, b) in enumerate(combinations(indices, 2)):
        if number % step != first:
            continue
        train = indices[(indices != a) & (indices != b)]
        g_encoder, g_statistics, left, delta = fold(arrays, train, [a, b], penalty)
        values = flat[train]
        d = np.empty((len(ARMS), variables * draws))
        d[0] = g_encoder @ values
        d[1] = features_difference(left, delta, values, penalty)
        d[2] = (d[0] + d[1]) / 2
        d[3] = g_statistics @ values
        d[4] = (d[0] + d[1] + d[3]) / 3
        truth = np.sign(flat[a] - flat[b])
        correct = (.5 + .5 * np.sign(d * truth)).reshape(len(ARMS), variables, draws)
        valid = (truth != 0).reshape(variables, draws)
        wins += correct * valid
        total += valid
        if keep_pairs:
            observed[:, :, a, b] = np.where(valid[:, 0], correct[:, :, 0], np.nan)
    return wins, total, observed


def run(arrays, target, penalty, workers, keep_pairs=True):
    """target: people x variables x draws (draw 0 = observed). Returns concordance (arms x variables x draws) and the
    observed pair outcomes (arms x variables x people x people, upper triangle; 1 = the pair was ordered correctly)."""
    STATE.update(arrays=arrays, target=target, penalty=penalty, keep_pairs=keep_pairs)
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(worker, [(i, workers) for i in range(workers)]))
    wins, total = sum(p[0] for p in parts), sum(p[1] for p in parts)
    observed = None
    if keep_pairs:
        observed = np.full_like(parts[0][2], np.nan)
        for p in parts:
            observed = np.where(np.isnan(p[2]), observed, p[2])
    with np.errstate(invalid="ignore"):
        return wins / total[None], observed


# ---------------------------------------------------------------------------------------------------------------------
def evaluate_set(key, penalty, count, workers, variables=None):
    """Every test set and every variable for one signal set. Variables are grouped by who has a value."""
    data = load_set(key)
    table, kinds = variables or clinical()
    everyone = table.index.tolist()
    names = table.columns.tolist()
    concordance = np.full((len(TESTSETS), len(ARMS), len(names), count + 1), np.nan)
    pairs = np.full((len(TESTSETS), len(ARMS), len(names), len(everyone), len(everyone)), np.nan, dtype=np.float32)
    people = np.zeros((len(TESTSETS), len(names), len(everyone)), dtype=bool)
    virtual = load_set("a40v2_oe") if key == "worn" else data          # the reference uses the people of the virtual sets
    for i, testset in enumerate(TESTSETS):
        tasks, base = people_of(data, testset)
        base = [s for s in base if s in everyone and s in people_of(virtual, testset)[1]]
        present = table.loc[base].notna()
        patterns = {}
        for name in names:                                             # variables grouped by who has a value
            patterns.setdefault(tuple(present[name]), []).append(name)
        for pattern, group in patterns.items():
            cohort = [s for s, keep in zip(base, pattern) if keep]
            order = shuffles(everyone, cohort, count)
            target = np.stack([scores(table.loc[cohort, name].to_numpy(), kinds[name])[order].T for name in group], axis=1)     # people x variables x draws
            started = time.monotonic()
            result, observed = run(block(data, tasks, cohort), target, penalty, workers)
            where = [everyone.index(s) for s in cohort]
            for j, name in enumerate(group):
                v = names.index(name)
                concordance[i, :, v] = result[:, j]
                pairs[i, :, v][np.ix_(range(len(ARMS)), where, where)] = observed[:, j]
                people[i, v, where] = True
            print(f"{key:14s} {testset:17s} people {len(cohort)} variables {len(group):2d}  {time.monotonic() - started:5.0f} s", flush=True)
    return dict(concordance=concordance, pairs=pairs, people=people, variables=np.array(names), testsets=np.array(TESTSETS), arms=np.array(ARMS),
                subjects=np.array(everyone), penalty=penalty)


def logistic_set(key, workers):
    """Yes/no variables with the figure's own model (the project's logistic ridge, C = 1): observed values only."""
    data = load_set(key)
    table, kinds = clinical()
    everyone, names = table.index.tolist(), [n for n in table.columns if kinds[n] == "binary"]
    arms = ARMS[:3]
    pairs = np.full((len(TESTSETS), len(arms), len(names), len(everyone), len(everyone)), np.nan, dtype=np.float32)
    jobs = []
    for i, testset in enumerate(TESTSETS):
        tasks, base = people_of(data, testset)
        for v, name in enumerate(names):
            cohort = [s for s in base if s in everyone and not np.isnan(table.loc[s, name])]
            jobs.append((i, v, block(data, tasks, cohort)[:4], table.loc[cohort, name].to_numpy(int), [everyone.index(s) for s in cohort]))
    with ProcessPoolExecutor(workers) as pool:
        for (i, v, _, _, where), outcome in zip(jobs, pool.map(logistic_pairs, [(j[2], j[3]) for j in jobs], chunksize=1)):
            pairs[i, :, v][np.ix_(range(len(arms)), where, where)] = outcome
    return dict(pairs=pairs, variables=np.array(names), testsets=np.array(TESTSETS), arms=np.array(arms), subjects=np.array(everyone))


def logistic_pairs(job):
    """Leave-pair-out with the project's functions, as in its resample.evaluate_pairs. Returns arms x people x people."""
    arrays, y = job
    n = len(y)
    indices = np.arange(n)
    out = np.full((3, n, n), np.nan, dtype=np.float32)
    for a in np.flatnonzero(y == 1):
        for b in np.flatnonzero(y == 0):
            train = indices[(indices != a) & (indices != b)]
            labels = y[train].astype(float)
            (x, z), left, right = resample.transform(arrays, train, [a, b])
            p = resample.fit(x, labels, z, ev.STRENGTH)
            first = p[0] - p[1]
            order = resample.rankings(left, labels[None], [COUNT])[0]
            take = order[:min(COUNT, left.shape[1])]
            u, v = ev.rotate(left[:, take], right[:, take])
            p = resample.fit(u, labels, v, ev.STRENGTH)
            second = p[0] - p[1]
            lo, hi = min(a, b), max(a, b)
            out[:, lo, hi] = [.5 + .5 * np.sign(d) for d in (first, second, (first + second) / 2)]
    return out


def check(workers):
    """The loop above, on the project's paired cohorts and the fall outcome, must give the AUCs stored with the figures."""
    paired = pd.read_csv(TASK_ROOT / "results/Claude_suggestion_FPF/main_run/predictions.csv", usecols=["analysis", "task", "modality", "subject"])
    paired = paired[paired.analysis.eq("paired") & paired.modality.eq("video")]
    cohorts = {task: sorted(group.subject.unique()) for task, group in paired.groupby("task")}
    cohorts["all_tests"] = sorted(set.intersection(*[set(cohorts[t]) for t in TASKS]))
    truth = pd.read_csv(WORN["data"] / "labels.csv").set_index("subject").previous_count.ge(2).astype(int)
    for key, s in SETS.items():
        data = load_set(key)
        stored = pd.read_csv(s["results"] / "summary.csv")
        stored = stored[stored.analysis.eq("paired") & stored.label.eq("prior2") & stored.modality.eq("imu")].set_index(["task", "arm"]).auc
        pooled = pd.read_csv(CLAUDE_TRY / f"tables/19_fall_v2/combined_tests_{key}.csv")
        pooled = pooled[pooled.label.eq("prior2") & pooled.modality.eq("imu")].set_index("arm").auc
        jobs = [(block(data, TASKS if t == "all_tests" else [t], cohorts[t])[:4], truth.loc[cohorts[t]].to_numpy()) for t in TESTSETS]
        with ProcessPoolExecutor(workers) as pool:
            outcomes = list(pool.map(logistic_pairs, jobs))
        worst = 0.
        for testset, outcome in zip(TESTSETS, outcomes):
            mine = np.nanmean(outcome.reshape(3, -1), axis=1)
            reference = pooled if testset == "all_tests" else stored.loc[testset]
            expected = np.array([reference.loc[arm] for arm in ev.ARMS])
            worst = max(worst, float(np.abs(mine - expected).max()))
            print(f"{key:14s} {testset:17s} n {len(cohorts[testset])}  this loop {np.round(mine, 4)}  stored {np.round(expected, 4)}")
        tolerance = 5e-5                                              # the pooled table is rounded to four decimals
        assert worst < tolerance, worst
        print(f"{key}: largest difference to the stored AUCs {worst:.1e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["main", "penalty", "logistic", "check", "adjusted"])
    parser.add_argument("--sets", default="a40v2_oe,gvhmr_wimusim,worn")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--shuffles", type=int, default=SHUFFLES)
    args = parser.parse_args()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    if args.stage == "check":
        return check(args.workers)
    for key in args.sets.split(","):
        if args.stage == "main":
            np.savez_compressed(PRIVATE / f"main_{key}.npz", **evaluate_set(key, PENALTY, args.shuffles, args.workers))
        elif args.stage == "penalty":
            for penalty in (PENALTY / 100, PENALTY * 100):
                np.savez_compressed(PRIVATE / f"penalty_{penalty:g}_{key}.npz", **evaluate_set(key, penalty, 0, args.workers))
        elif args.stage == "adjusted":
            np.savez_compressed(PRIVATE / f"adjusted_{key}.npz", **evaluate_set(key, PENALTY, args.shuffles, args.workers, adjusted()))
        elif args.stage == "logistic":
            np.savez_compressed(PRIVATE / f"logistic_{key}.npz", **logistic_set(key, args.workers))


if __name__ == "__main__":
    main()
