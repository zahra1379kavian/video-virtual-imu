"""Score a list of methods on one group of people with every measure of the brief, and write the tables.

  waveform       r (cross-half rotation), r without any fitting, amplitude ratio, error / worn RMS, by band
  descriptors    agreement across people of eleven plain descriptors at all 15 sites (ICC and Pearson)
  clinical       the study's 1,164 gait and balance features: ICC(A,1) and Pearson across people, by family
  classification task recognition and eyes open/closed, four train/test directions
Paired differences against the routed export come with 95% intervals from 2,000 participant resamples.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

import classify
import dataset
import features as F
import score
import site_features
import splits
import vimu

SEED = 20261223


def paired_waveform(tables, reference, draws=2000):
    """Per task and signal: each method's r, ratio and error, and the paired difference in r from the reference."""
    rows = []
    index = ["clip_id", "site", "signal", "band"]
    common = None
    for t in tables.values():
        ids = set(map(tuple, t[index].to_numpy()))
        common = ids if common is None else common & ids
    kept = {n: t[[tuple(v) in common for v in t[index].to_numpy()]] for n, t in tables.items()}
    rng = np.random.default_rng(SEED)
    for band in score.BANDS:
        ref = kept[reference][kept[reference].band.eq(band)].groupby(["task", "signal", "subject"])[["r", "r_fixed"]].median()
        for name, t in kept.items():
            person = t[t.band.eq(band)].groupby(["task", "signal", "subject"])[["r", "r_fixed", "ratio", "nrmse", "nrmse_fixed"]].median()
            for (task, signal), g in person.groupby(level=["task", "signal"]):
                d = (g[["r", "r_fixed"]] - ref.loc[g.index]).to_numpy()
                pick = rng.integers(len(d), size=(draws, len(d)))
                lo, hi = np.quantile(d[pick].mean(1), [0.025, 0.975], axis=0)
                rows.append(dict(band=band, task=task, signal=signal, method=name, people=len(g), **g.mean().to_dict(),
                                 r_minus_reference=d[:, 0].mean(), r_diff_lower=lo[0], r_diff_upper=hi[0],
                                 r_fixed_minus_reference=d[:, 1].mean(), r_fixed_diff_lower=lo[1], r_fixed_diff_upper=hi[1]))
    return pd.DataFrame(rows)


def icc_columns(a, b):
    """ICC(A,1) for every column of two (people, features) arrays with NaN where a person has no value."""
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(0).astype(float)
    a, b = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma, mb = a.sum(0) / n, b.sum(0) / n
        grand = (ma + mb) / 2
        row = np.where(ok, (a + b) / 2, 0.0)
        between = 2 * np.where(ok, (row - grand) ** 2, 0.0).sum(0) / (n - 1)
        source = n * ((ma - grand) ** 2 + (mb - grand) ** 2)
        resid = (np.where(ok, (a - row - ma + grand) ** 2, 0.0) + np.where(ok, (b - row - mb + grand) ** 2, 0.0)).sum(0) / (n - 1)
        denom = between + resid + (2 / n) * (source - resid)
        out = (between - resid) / denom
    flat = (np.nanmax(np.where(ok, a, np.nan), 0) == np.nanmin(np.where(ok, a, np.nan), 0)) | (np.nanmax(np.where(ok, b, np.nan), 0) == np.nanmin(np.where(ok, b, np.nan), 0))
    out[(n < 3) | (denom <= 1e-15) | flat] = np.nan
    return out


def clinical_bootstrap(person, methods, reference, draws=1000):
    """Participant bootstrap of the median ICC over features, overall and by task cell, and of the paired
    difference from the reference method. `person` has one row per person and feature with every source's value."""
    person = person.assign(cell=np.where(person.task.eq("sway"), "sway " + person.condition.str.replace("eyes_", ""), person.task))
    keys = ["family", *F.KEYS]
    feature_id = person.groupby(keys, sort=False).ngroup()
    people = sorted(person.subject.unique())
    row = person.subject.map({p: i for i, p in enumerate(people)}).to_numpy()
    wide = {m: np.full((len(people), feature_id.max() + 1), np.nan) for m in ["worn", *methods]}
    for m in wide:
        wide[m][row, feature_id.to_numpy()] = person[m].to_numpy(float)
    cells = person.groupby(feature_id).cell.first().to_numpy()
    groups = {"all tasks": np.ones(len(cells), bool)} | {c: cells == c for c in sorted(set(cells))}
    rng = np.random.default_rng(SEED)
    picks = [np.arange(len(people))] + [rng.integers(len(people), size=len(people)) for _ in range(draws)]
    med = {m: {g: [] for g in groups} for m in methods}
    for pick in picks:
        for m in methods:
            icc = icc_columns(wide["worn"][pick], wide[m][pick])
            for g, mask in groups.items():
                med[m][g].append(np.nanmedian(icc[mask]))
    rows = []
    for m in methods:
        for g in groups:
            v, ref = np.array(med[m][g]), np.array(med[reference][g])
            lo, hi = np.nanquantile(v[1:], [0.025, 0.975])
            dl, dh = np.nanquantile((v - ref)[1:], [0.025, 0.975])
            rows.append(dict(method=m, cell=g, median_icc=v[0], icc_lower=lo, icc_upper=hi, minus_reference=v[0] - ref[0], diff_lower=dl, diff_upper=dh,
                             features=int(groups[g].sum()), people=len(people)))
    return pd.DataFrame(rows)


def clinical_summary(table, methods, reference, draws=500):
    """Median ICC and Pearson by family and task, and overall, with a participant bootstrap for the overall medians."""
    cell = table.assign(cell=np.where(table.task.eq("sway"), "sway " + table.condition.str.replace("eyes_", ""), table.task))
    extra = ["spearman"] if "spearman" in cell else []
    by_family = cell.groupby(["family", "cell", "method"])[["icc", "pearson", *extra]].median().reset_index()
    counts = cell.drop_duplicates(["family", "cell", *F.KEYS]).groupby(["family", "cell"]).size().rename("features").reset_index()
    more = dict(spearman=("spearman", "median")) if extra else {}
    by_task = cell.groupby(["cell", "method"]).agg(icc=("icc", "median"), pearson=("pearson", "median"), share_icc_at_least_0_5=("icc", lambda v: float(np.mean(v >= 0.5))),
                                                    features=("icc", "size"), **more).reset_index()
    overall = table.groupby("method").agg(icc=("icc", "median"), pearson=("pearson", "median"), share_icc_at_least_0_5=("icc", lambda v: float(np.mean(v >= 0.5))),
                                         features=("icc", "size"), **more).reindex(methods).reset_index()
    return by_family.merge(counts, on=["family", "cell"]), by_task, overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roles", default="explore")
    parser.add_argument("--methods", required=True)
    parser.add_argument("--reference", default="rout")
    parser.add_argument("--skip", default="")
    parser.add_argument("--out", default="08_final", help="folder under tables/ (later rounds write elsewhere)")
    args = parser.parse_args()
    roles = tuple(args.roles.split(","))
    tag = "_".join(roles)
    methods = args.methods.split(",")
    out = Path(os.environ["CLAUDE_TRY"]) / f"tables/{args.out}/{tag}"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)

    if "waveform" not in args.skip:
        tables = {n: score.score(n, roles, force=n not in ("body", "rout")) for n in methods}
        wave = paired_waveform(tables, args.reference)
        wave.round(4).to_csv(out / "waveform.csv", index=False)
        full = wave[wave.band.eq("full")]
        print("\n=== waveform, 0.1-6 Hz: r (aligned) | r (no fitting) | amplitude ratio | error / worn RMS")
        print(pd.concat([full.pivot_table(index=["signal", "task"], columns="method", values=v)[methods].round(2) for v in ("r", "r_fixed", "ratio", "nrmse")],
                        axis=1, keys=["r", "r_fixed", "ratio", "nrmse"]).to_string())
        by_site = pd.concat([score.summary(t, keys=("task", "signal", "site"), band="full") for t in tables.values()])
        by_site.round(4).to_csv(out / "waveform_by_site.csv", index=False)

    if "descriptors" not in args.skip:
        desc = site_features.agreement(methods, roles)
        desc.round(4).to_csv(out / "site_descriptors.csv", index=False)
        print("\n=== plain descriptors at 15 sites: median ICC | median Pearson across people")
        print(desc.groupby("method")[["icc", "pearson", "spearman"]].median().reindex(methods).round(3).to_string())
        print(desc.groupby(["task", "method"]).icc.median().unstack()[methods].round(2).to_string())
        print("median Spearman by task")
        print(desc.groupby(["task", "method"]).spearman.median().unstack()[methods].round(2).to_string())

    if "clinical" not in args.skip:
        new = [m for m in methods if m not in F.STORED]
        for m in new:
            stored = F.FEATURES / f"{m}@nominal.csv.gz"
            newest = max(q.stat().st_mtime for q in (F.PRED / m).glob("*.npz"))
            if not stored.exists() or stored.stat().st_mtime < newest:      # extract only when predictions changed
                F.extract(m + "@nominal")
        names = [m if m in F.STORED else m + "@nominal" for m in methods]
        table, person = F.agreement(names, roles, return_people=True)
        table["method"] = table.method.str.replace("@nominal", "")
        person = person.rename(columns={n: n.replace("@nominal", "") for n in names})
        boot = clinical_bootstrap(person, methods, args.reference)
        boot.round(4).to_csv(out / "clinical_bootstrap.csv", index=False)
        print("\n=== clinical features: median ICC with 95% participant-bootstrap intervals, and difference from", args.reference)
        print(boot[boot.cell.eq("all tasks")].round(3).to_string(index=False))
        table.round(4).to_csv(out / "clinical_features.csv", index=False)
        by_family, by_task, overall = clinical_summary(table, methods, args.reference)
        by_family.round(3).to_csv(out / "clinical_by_family.csv", index=False)
        by_task.round(3).to_csv(out / "clinical_by_task.csv", index=False)
        overall.round(3).to_csv(out / "clinical_overall.csv", index=False)
        print("\n=== clinical features (the report's set):", table.drop_duplicates(['family', *F.KEYS]).shape[0], "features")
        print(overall.round(3).to_string())
        print(by_task.pivot_table(index="cell", columns="method", values="icc")[methods].round(2).to_string())
        if "spearman" in by_task:
            print("median Spearman by task")
            print(by_task.pivot_table(index="cell", columns="method", values="spearman")[methods].round(2).to_string())
        print(by_family.pivot_table(index=["family", "cell"], columns="method", values="icc")[methods].round(2).to_string())

    if "classification" not in args.skip:
        data = dataset.load()
        split = splits.people()
        if roles == ("confirm",):
            # classifiers are trained on explore people only (worn and virtual alike), tested on confirmation people
            people, folds = split["confirm"], [(split["explore"], split["confirm"])]
            pool = [d for d in data if d["subject"] in people + folds[0][0]]
        else:
            people = split["explore"]
            folds = splits.folds(people)
            pool = [d for d in data if d["subject"] in people]
        worn = classify.load_features("worn", pool)
        tables = []
        for name in methods:
            rows = classify.load_features(name, pool)
            for label in ("task", "eyes"):
                for set_name, sites in classify.SETS.items():
                    if label == "eyes" and set_name not in ("all 15 sites", "lumbar"):
                        continue
                    frame = classify.evaluate(label, rows, worn, people, folds, sites)
                    tables.append(classify.summarise(frame, label).assign(method=name, label=label, sites=set_name))
        cls = pd.concat(tables, ignore_index=True)
        cls.round(4).to_csv(out / "classification.csv", index=False)
        for label in ("task", "eyes"):
            t = cls[cls.label.eq(label)]
            print(f"\n=== {label}: " + ("balanced accuracy" if label == "task" else "ROC AUC, eyes closed against open"))
            print(t.pivot_table(index=["sites", "method"], columns="direction", values="value").reindex(methods, level=1).round(3).to_string())


if __name__ == "__main__":
    main()
