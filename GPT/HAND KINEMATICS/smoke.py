"""Participant-held-out comparison of still-foot detection and spatial gait measures."""

import argparse
import platform
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold

from kinematics import CHANNELS, STILL, fit_predict, forward, phases, transitions
from walking import average, clean, load_walk, straight_strides, study, threshold

SEED = 35679
SCORES = ("length_m", "speed_m_s")


def counts(clip, mask):
    return {
        "subject": clip.subject,
        "tp": (mask & clip.target).sum(),
        "pred": mask.sum(),
        "truth": clip.target.sum(),
        "samples": len(mask),
    }


def detection(rows):
    table = pd.DataFrame(rows).groupby("subject").sum()
    return pd.DataFrame(
        {
            "f1": 2 * table.tp / (table.pred + table.truth),
            "precision": table.tp / table.pred.clip(lower=1),
            "recall": table.tp / table.truth,
            "fraction": table.pred / table.samples,
            "target": table.truth / table.samples,
        }
    )


def calibrate(clips):
    rows = []
    for gyro, acc in product((20, 30, 40, 60, 80, 100), (1.5, 2.5, 4, 6)):
        score = detection([counts(c, threshold(c, gyro, acc)) for c in clips])
        rows.append(dict(gyro_deg_s=gyro, acc_m_s2=acc, **score.mean()))
    grid = pd.DataFrame(rows)
    grid["selected"] = False
    grid.loc[grid.f1.idxmax(), "selected"] = True
    return grid


def to_mask(clip, prob):
    t = clip.trial["t"]
    return clean(clip, np.interp(t, t[::4], prob[:, STILL]) >= 0.5)


def learn(clips, device):
    people = np.unique([c.subject for c in clips])
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    filters = {"foot": "foot_filtered", "kinematics": "filtered"}
    estimates = {name: [None] * len(clips) for name in [*CHANNELS, *filters.values()]}
    for fold, (fit, test) in enumerate(folds.split(people), 1):
        training = [c for c in clips if c.subject in people[fit]]
        idx = [i for i, c in enumerate(clips) if c.subject in people[test]]
        assert not {c.subject for c in training} & {clips[i].subject for i in idx}
        y = [phases(c.target[::4]) for c in training]
        matrix = transitions(y)
        print(
            f"Fold {fold}, {len(fit)} training and {len(test)} held-out people,"
            f" {len(idx)} held-out foot clips",
            flush=True,
        )
        for mode in CHANNELS:
            prob = fit_predict(
                [c.x for c in training],
                y,
                [clips[i].x for i in idx],
                mode,
                SEED + fold,
                device,
            )
            for i, p in zip(idx, prob, strict=True):
                assert estimates[mode][i] is None and np.isfinite(p).all()
                estimates[mode][i] = to_mask(clips[i], p)
                if mode in filters:
                    estimates[filters[mode]][i] = to_mask(clips[i], forward(p, matrix))
    assert all(v is not None for pred in estimates.values() for v in pred)
    return estimates


def paired(method, ref):
    diff = np.asarray(method - ref)
    if not np.isfinite(diff).all() or not len(diff):
        raise ValueError("Expected complete participant pairs")
    rng = np.random.default_rng(SEED)
    low, high = np.quantile(
        rng.choice(diff, (2000, len(diff))).mean(axis=1), [0.025, 0.975]
    )
    return {
        "people": len(diff),
        "value": method.mean(),
        "reference": ref.mean(),
        "delta": diff.mean(),
        "low": low,
        "high": high,
        "lower": (diff < -1e-10).sum(),
        "higher": (diff > 1e-10).sum(),
    }


def evaluate(clips, masks, dest):
    detection_scores = {}
    values = {
        "worn": np.stack([c.worn for c in clips]),
        "routed": np.stack([c.baseline for c in clips]),
    }
    for name, pred in masks.items():
        detection_scores[name] = detection(
            [counts(c, p) for c, p in zip(clips, pred, strict=True)]
        )
    means = pd.DataFrame({k: v.mean() for k, v in detection_scores.items()}).T
    print("Mean detection metrics\n", means.round(5))
    means.to_csv(dest / "detection.csv", index_label="method")
    pairs = []
    for method, score in detection_scores.items():
        for ref, other in detection_scores.items():
            if ref != method:
                pairs.append(
                    dict(method=method, comparator=ref, **paired(score.f1, other.f1))
                )
    pd.DataFrame(pairs).to_csv(dest / "f1_paired.csv", index=False)
    for name, pred in masks.items():
        if name != "routed":
            values[name] = np.stack(
                [
                    average(straight_strides(c, p))
                    for c, p in zip(clips, pred, strict=True)
                ]
            )
    # Diagnostic only. Even perfect interval labels leave virtual motion
    # and the original minimum-angular-speed anchor rule unchanged.
    values["worn_mask"] = np.stack(
        [average(straight_strides(c, c.target)) for c in clips]
    )
    metrics = []
    common = []
    coverage = []
    agreement = []
    for j, metric in enumerate(SCORES):
        df = pd.DataFrame({name: a[:, j] for name, a in values.items()})
        df["person"] = [c.subject for c in clips]
        df["side"] = [c.side for c in clips]
        valid = df.dropna(subset=["worn"])
        shared = valid.dropna(subset=list(masks))
        for method in masks:
            err = (shared[method] - shared.worn).abs()
            score = err.groupby(shared.person).mean()
            common.append(
                {
                    "method": method,
                    "metric": metric,
                    "paired_foot_clips": len(shared),
                    "people": len(score),
                    "mae": score.mean(),
                }
            )
        for method in sorted(values.keys() - {"worn"}):
            use = valid.dropna(subset=[method])
            extra = use[use.routed.isna()]
            extra_error = (
                (extra[method] - extra.worn).abs().groupby(extra.person).mean()
            )
            coverage.append(
                {
                    "method": method,
                    "metric": metric,
                    "worn": len(valid),
                    "paired": len(use),
                    "people": use.person.nunique(),
                    "gained": len(extra),
                    "gained_mae": extra_error.mean(),
                    "lost": valid[method]
                    .isna()
                    .where(valid.routed.notna(), False)
                    .sum(),
                }
            )
            for ref in masks:
                if ref == method:
                    continue
                joint = use.dropna(subset=[ref])
                errors = joint[[method, ref]].sub(joint.worn, axis=0).abs()
                by_person = errors.groupby(joint.person).mean()
                metrics.append(
                    dict(
                        method=method,
                        comparator=ref,
                        metric=metric,
                        paired_foot_clips=len(joint),
                        **paired(by_person[method], by_person[ref]),
                    )
                )
            for side, table in use.dropna(subset=["routed"]).groupby("side"):
                by_person = table.groupby("person").mean(numeric_only=True)
                agreement.append(
                    dict(
                        method=method,
                        metric=metric,
                        side=side,
                        people=len(by_person),
                        paired_foot_clips=len(table),
                        icc=study.m.p.icc(by_person.worn, by_person[method]),
                        routed_icc=study.m.p.icc(by_person.worn, by_person.routed),
                        **paired_means(by_person, method),
                    )
                )
    for name, rows in [
        ("spatial", metrics),
        ("coverage", coverage),
        ("agreement", agreement),
        ("common", common),
    ]:
        out = pd.DataFrame(rows).sort_values(list(rows[0])[:3])
        out.to_csv(dest / (name + ".csv"), index=False)
        if name == "spatial":
            print(out[out.comparator == "routed"].round(5).to_string(index=False))


def paired_means(by_person, method):
    return {
        "participant_mae": (by_person[method] - by_person.worn).abs().mean(),
        "routed_participant_mae": (by_person.routed - by_person.worn).abs().mean(),
    }


def load(pool, rows):
    clips = []
    for i, batch in enumerate(pool.map(load_walk, rows.to_dict("records")), 1):
        clips.extend(batch)
        if i % 100 == 0 or i == len(rows):
            print(
                f"Read {i}/{len(rows)} walks, {len(clips)} complete foot clips",
                flush=True,
            )
    return clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dest = Path(__file__).resolve().parent / "results"
    dest.mkdir(exist_ok=True)
    print(
        "Revision",
        subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip(),
        "Python",
        platform.python_version(),
        "torch",
        torch.__version__,
        "numpy",
        np.__version__,
        "pandas",
        pd.__version__,
        args.device,
    )
    if args.device.startswith("cuda"):
        print(torch.cuda.get_device_name(args.device))
    catalog = study.catalog().query("task == 'walk'")
    dev = catalog[catalog.cohort == "development"]
    ev = catalog[catalog.cohort == "evaluation"]
    assert not set(dev.subject) & set(ev.subject)
    with ProcessPoolExecutor(args.workers) as pool:
        development = load(pool, dev)
        grid = calibrate(development)
        grid.to_csv(dest / "development.csv", index=False)
        best = grid.loc[grid.selected].iloc[0]
        print("Development thresholds", best.to_dict(), flush=True)
        clips = load(pool, ev)
    print(
        "Evaluation people",
        len({c.subject for c in clips}),
        "median clock uncertainty (s)",
        ev.camera_clock_uncertainty_s.median(),
    )
    masks = {
        "routed": [c.current for c in clips],
        "tuned": [threshold(c, best.gyro_deg_s, best.acc_m_s2) for c in clips],
    }
    masks.update(learn(clips, args.device))
    evaluate(clips, masks, dest)


if __name__ == "__main__":
    main()
