"""Stationary thresholds vs accepted straight strides, individual strides and clip means."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from compare_gait import OUT, SEED, folds, paired_stats, ratios, strata, walks
from prepare import ADJUSTED, CURRENT, GRID, SIDES, study

FIXED = {
    "current": CURRENT,
    "acc_only": (20, 2.5),
    "gyro_only": (60, 1.5),
    "adjusted": ADJUSTED,
    "lower": (40, 2.5),
    "higher": (80, 2.5),
}


def stride_pairs(reference, virtual, minimum=0.5):
    """Maximize number of matches, then maximize summed interval IoU."""
    if not len(reference) or not len(virtual):
        return {}
    a, b = reference[:, :2].T
    c, d = virtual[:, :2].T
    overlap = np.minimum(b[:, None], d) - np.maximum(a[:, None], c)
    span = np.maximum(b[:, None], d) - np.minimum(a[:, None], c)
    iou = np.maximum(overlap, 0) / span
    rows, cols = linear_sum_assignment(
        np.where(iou >= minimum, -iou, min(iou.shape) + 1)
    )
    return {i: j for i, j in zip(rows, cols, strict=True) if iou[i, j] >= minimum}


def grid_scores(data):
    rows = []
    for i, w in enumerate(data):
        for side in SIDES:
            ref = w["true_strides"][side]
            for key in GRID:
                n, p, k = w["stationary"][side, key]
                v = w["variants"][key][side]
                rows.append(
                    (
                        i,
                        w["person"],
                        side,
                        GRID.index(key),
                        n,
                        p,
                        k,
                        len(ref),
                        len(v),
                        len(stride_pairs(ref, v)),
                        len(stride_pairs(ref, v, 0.7)),
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "walk",
            "person",
            "side",
            "setting",
            "actual",
            "detected",
            "still",
            "ref",
            "pred",
            "tp",
            "strict",
        ],
    )


def choose(table, data):
    by_person = table.groupby(["person", "setting"]).sum(numeric_only=True)
    scores = pd.DataFrame(
        {
            "cv_still": 2 * by_person.still / (by_person.actual + by_person.detected),
            "cv_stride": 2 * by_person.tp / (by_person.ref + by_person.pred),
        }
    )
    selected = {name: {w["person"]: key for w in data} for name, key in FIXED.items()}
    chosen = []
    for fold, train, test in folds(data):
        training = scores.loc[sorted(train)].groupby("setting").mean()
        for name in scores:
            key = GRID[training[name].idxmax()]
            chosen.append((fold, name, *key, training[name].max()))
            selected.setdefault(name, {}).update(dict.fromkeys(test, key))
    pd.DataFrame(
        chosen, columns=["fold", "criterion", "gyro_deg_s", "acc_m_s2", "training_f1"]
    ).to_csv(OUT / "settings.csv", index=False)
    return selected


def summary(rows):
    """Return micro counts and participant averages. Each stride can be used once."""
    result = []
    intervals = []
    for side, frame in strata(rows):
        tables = {}
        for name, df in frame.groupby("method", sort=False):
            s = ratios(df)
            strict = ratios(df.assign(tp=df.strict)).f1
            still = ratios(df.assign(ref=df.actual, pred=df.detected, tp=df.still)).f1
            valid = df.ref > 0
            have = df.pred > 0
            result.append(
                {
                    "method": name,
                    "side": side,
                    "ref_clips": valid.sum(),
                    "paired_clips": (valid & have).sum(),
                    "extra_clips": (~valid & have).sum(),
                    "ref_strides": df.ref.sum(),
                    "pred_strides": df.pred.sum(),
                    "matched": df.tp.sum(),
                    "extra": (df.pred - df.tp).sum(),
                    "missed": (df.ref - df.tp).sum(),
                    "still_f1": still.mean(),
                    "stride_f1": s.f1.mean(),
                    "strict_f1": strict.mean(),
                    "precision": s.precision.mean(),
                    "recall": s.recall.mean(),
                }
            )
            tables[name] = pd.DataFrame(
                {"still_f1": still, "stride_f1": s.f1, "strict_f1": strict}
            )
        for metric in tables["current"]:
            wide = pd.DataFrame({name: t[metric] for name, t in tables.items()})
            for name in tables:
                for ref in ("current", "adjusted", "gyro_only"):
                    if ref != name:
                        intervals.append(
                            dict(
                                method=name,
                                comparator=ref,
                                side=side,
                                metric=metric,
                                **paired_stats(wide, name, ref),
                            )
                        )
    out = pd.DataFrame(result)
    print(out.query("side=='both'").round(4).to_string(index=False))
    out.to_csv(OUT / "thresholds.csv", index=False)
    pd.DataFrame(intervals).to_csv(OUT / "threshold_differences.csv", index=False)


def errors(data, settings):
    # Keys include the exact worn stride, so two methods must match the same reference.
    rows = []
    for idx, w in enumerate(data):
        for side in SIDES:
            ref = w["true_strides"][side]
            if not len(ref):
                continue
            for method, mapping in settings.items():
                v = w["variants"][mapping[w["person"]]][side]
                if len(v):
                    err = np.abs(v[:, 2:].mean(0) - ref[:, 2:].mean(0))
                    rows.append((idx, w["person"], side, -1, method, *err))
                for i, j in stride_pairs(ref, v).items():
                    rows.append(
                        (
                            idx,
                            w["person"],
                            side,
                            i,
                            method,
                            *np.abs(v[j, 2:] - ref[i, 2:]),
                        )
                    )
    table = pd.DataFrame(
        rows,
        columns=["walk", "person", "side", "stride", "method", "length_m", "speed_m_s"],
    )
    output = []
    for metric in ("length_m", "speed_m_s"):
        wide = table.pivot(
            index=["person", "walk", "side", "stride"], columns="method", values=metric
        ).reset_index()
        for side, df in strata(wide):
            for kind, subset in [
                ("clip", df[df.stride < 0]),
                ("stride", df[df.stride >= 0]),
            ]:
                for method in settings:
                    for comparator in ("current", "adjusted", "gyro_only"):
                        if comparator == method:
                            continue
                        common = subset.dropna(subset=[method, comparator])
                        x = common.groupby("person")[[method, comparator]].mean()
                        extra = subset[subset[comparator].isna()].dropna(
                            subset=[method]
                        )
                        output.append(
                            dict(
                                method=method,
                                comparator=comparator,
                                metric=metric,
                                side=side,
                                unit=kind,
                                shared=len(common),
                                gained=len(extra),
                                gained_mae=extra.groupby("person")[method]
                                .mean()
                                .mean(),
                                lost=subset[method]
                                .isna()
                                .where(subset[comparator].notna(), False)
                                .sum(),
                                **paired_stats(x, method, comparator),
                            )
                        )
    out = pd.DataFrame(output)
    out.to_csv(OUT / "threshold_errors.csv", index=False)
    print(
        out.query("method=='adjusted' and comparator=='current'")
        .round(5)
        .to_string(index=False)
    )


def agreement(data):
    """Average paired clip means by participant. Compare identical clips before and after."""
    rows = []
    for side in SIDES:
        for i, metric in enumerate(("length_m", "speed_m_s"), 2):
            records = []
            for w in data:
                if not len(w["true_strides"][side]):
                    continue
                r = {
                    "person": w["person"],
                    "worn": w["true_strides"][side][:, i].mean(),
                }
                for method in ("current", "gyro_only", "adjusted"):
                    strides = w["variants"][FIXED[method]][side]
                    r[method] = strides[:, i].mean() if len(strides) else np.nan
                records.append(r)
            frame = pd.DataFrame(records)
            for method in ("gyro_only", "adjusted"):
                full = frame.dropna(subset=[method]).groupby("person").mean()
                match = frame.dropna(subset=["current", method])
                shared = match.groupby("person").mean()

                new = study.m.p.icc(shared.worn, shared[method])
                old = study.m.p.icc(shared.worn, shared.current)
                x = shared[["worn", method, "current"]].to_numpy()
                rng = np.random.default_rng(SEED)
                diff = []
                for sample in rng.choice(x, (2000, len(x))):
                    y, p, q = sample.T
                    diff.append(study.m.p.icc(y, p) - study.m.p.icc(y, q))
                lo, hi = np.nanquantile(diff, [0.025, 0.975])
                rows.append(
                    {
                        "metric": metric,
                        "side": side,
                        "method": method,
                        "shared": len(match),
                        "people": len(shared),
                        "current_icc": old,
                        "new_icc": new,
                        "delta": new - old,
                        "low": lo,
                        "high": hi,
                        "expanded_people": len(full),
                        "expanded_icc": study.m.p.icc(full.worn, full[method]),
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "threshold_icc.csv", index=False)


def run(data):
    table = grid_scores(data)
    settings = choose(table, data)
    selected = []
    for name, mapping in settings.items():
        index = table.person.map({k: GRID.index(v) for k, v in mapping.items()})
        use = table[table.setting == index].assign(method=name)
        assert len(use) == 2 * len(data)
        selected.append(use)
    summary(pd.concat(selected, ignore_index=True))
    errors(data, settings)
    agreement(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(walks(parser.parse_args().directory))
