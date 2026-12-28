"""Reproduce the original intersection, then score new clinical feature panels."""

from functools import lru_cache
from io import StringIO

import clinical
import features
import numpy as np
import pandas as pd
import score

from study import (
    FOLLOW,
    OUT,
    OVERLAYS,
    PANELS,
    PAPER,
    PRIVATE,
    REF,
    cohort,
    comparisons,
    folder,
)

KEY = ["clip_id", "subject", *score.K]


def interval(x):
    v = x[1:]
    return np.nanquantile(v, [0.025, 0.975]) if np.isfinite(v).mean() > 0.95 else (np.nan, np.nan)


def read_new(name):
    # Emulate the paper's numeric CSV round trip. This matters for tied ranks.
    data = pd.read_pickle(PRIVATE / (name + "_features.pkl"))
    d = pd.read_csv(
        StringIO(data.to_csv(index=False)), keep_default_na=False, dtype={k: str for k in score.K}
    )
    d["value"] = pd.to_numeric(d.value, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return d.set_index(KEY, verify_integrity=True).value.sort_index()


@lru_cache(None)
def original(name):
    d = score.table(name)
    d = d[d.clip_id.isin(cohort().clip_id)]
    return d.set_index(KEY, verify_integrity=True).value.sort_index()


def values(name):
    if name in ["worn", *PAPER]:
        return original(name)
    v = read_new(name)
    if name in OVERLAYS and name not in ["wham_q", "gs_q", "ws_q", "hi_q", "wsi_q"]:
        base = original(OVERLAYS[name])
        # Never substitute the parent just because extraction failed.
        changed = {p.stem for p in folder(name).glob("*.npz")}
        assert set(v.index.get_level_values("clip_id")) <= changed
        v = pd.concat([base[~base.index.get_level_values("clip_id").isin(changed)], v])
        assert v.index.is_unique
    return v


def frame(panel):
    methods = PANELS[panel]
    mask = pd.read_csv(features.FAMILIES, keep_default_na=False, dtype={k: str for k in score.K})
    keys = mask.loc[mask.figure3_status.eq("included"), score.K].drop_duplicates()
    keys = keys[[clinical.category(*k[:3]) is not None for k in keys.itertuples(index=False, name=None)]]
    assert len(keys) == 71
    orig = pd.concat({m: original(m) for m in ["worn", *PAPER]}, axis=1)
    orig = orig.reset_index().merge(keys, on=score.K, validate="many_to_one").set_index(KEY).sort_index()
    data = orig[["worn", *PAPER]].dropna()
    all_methods = ["worn", *methods]
    # Quantify finite coverage *before* intersection. Restrict to the study keys.
    new = {m: values(m) for m in methods if m not in PAPER}
    combined = (
        orig[["worn", *[m for m in methods if m in PAPER]]].join(pd.DataFrame(new), how="left")
        if new
        else orig.copy()
    )
    worn = combined[combined.worn.notna()]
    paired = combined.reindex(data.index)[all_methods]
    common = paired.dropna()
    availability = []
    for group in ["all", *sorted(set(data.index.get_level_values("task")))]:

        def subset(df, group=group):
            return df if group == "all" else df[df.index.get_level_values("task") == group]

        lab, anchor, both = map(subset, (worn, paired, common))
        for name in methods:
            x = lab[name].dropna()
            y = anchor[name].dropna()
            availability.append(
                {
                    "task": group,
                    "method": name,
                    "worn_clip_keys": len(lab),
                    "available_clip_keys": len(x),
                    "available_clips": x.index.get_level_values("clip_id").nunique(),
                    "paper_clip_keys": len(anchor),
                    "paired_clip_keys": len(y),
                    "paired_clips": y.index.get_level_values("clip_id").nunique(),
                    "common_clip_keys": len(both),
                    "common_clips": both.index.get_level_values("clip_id").nunique(),
                }
            )
    pd.DataFrame(availability).to_csv(OUT / panel / "availability.csv", index=False)
    return paired


def people(frame):
    g = frame.dropna().groupby(level=["subject", *score.K])
    med = g.median()
    med["clips"] = g.size()
    return med.reset_index().merge(clinical.clinical(), on="subject", how="left", validate="many_to_one")


def stats(data, methods, path):
    person = people(data[["worn", *methods]])
    assert person.subject.nunique() == 35
    entries, avg = clinical.run(person, "evaluation", methods, path / "entries.csv")
    groups, contrasts = score.groups(avg, methods)
    return entries, avg, groups, contrasts


def linear_contrast(values, methods, first, second):
    if first == "interaction":
        return (
            values[:, methods.index(REF)]
            - values[:, methods.index("htdref")]
            - values[:, methods.index("gv_q")]
            + values[:, methods.index("gv")]
        )
    return values[:, methods.index(first)] - values[:, methods.index(second)]


def compare_features(panel, avg):
    methods = PANELS[panel]
    contrasts = comparisons(panel)
    if panel == "ablation":
        contrasts.append(("interaction", "factorial"))
    entries, summary, cfs = [], [], []
    for label in ("all", "standing", "moving"):
        arrays = [
            x
            for (g, f), x in avg.items()
            if label == "all" or (label == "standing") == g.startswith("sway")
        ]
        mean = np.mean(arrays, axis=0)
        gap = np.mean([abs(x[:, :, 4] - x[:, :, 5]) for x in arrays], axis=0)
        for m in methods:
            g = gap[:, methods.index(m)]
            lo, hi = interval(g)
            d = gap[:, methods.index(REF)] - g
            dl, dh = interval(d)
            cfs.append(
                {
                    "group": label,
                    "method": m,
                    "entries": len(arrays),
                    "gap": g[0],
                    "lo": lo,
                    "hi": hi,
                    "reference_minus_method": d[0],
                    "delta_lo": dl,
                    "delta_hi": dh,
                }
            )
        for a, b in contrasts:
            for z, metric in enumerate(["rho", "icc"]):
                d = linear_contrast(mean[:, :, z], methods, a, b)
                lo, hi = interval(d)
                summary.append(
                    {
                        "group": label,
                        "first": a,
                        "second": b,
                        "metric": metric,
                        "entries": len(arrays),
                        "delta": d[0],
                        "lo": lo,
                        "hi": hi,
                        "valid_draws": np.isfinite(d[1:]).sum(),
                    }
                )
    for (group, key), array in avg.items():
        for a, b in contrasts:
            for z, metric in enumerate(["rho", "icc"]):
                d = linear_contrast(array[:, :, z], methods, a, b)
                lo, hi = interval(d)
                entries.append(
                    {
                        "group": group,
                        "feature": key,
                        "first": a,
                        "second": b,
                        "metric": metric,
                        "delta": d[0],
                        "lo": lo,
                        "hi": hi,
                    }
                )
    for name, records in [("feature_contrasts", summary), ("entry_contrasts", entries), ("frailty", cfs)]:
        pd.DataFrame(records).to_csv(OUT / panel / (name + ".csv"), index=False)
    return np.mean(list(avg.values()), axis=0)[:, :, 0]


def task_weighting(panel, avg):
    """Secondary check giving each of the five tasks equal total weight."""
    by_task = {}
    for (group, _), a in avg.items():
        task = "sway" if group.startswith("sway") else group
        by_task.setdefault(task, []).append(a)
    task_means = {t: np.mean(arrays, axis=0) for t, arrays in by_task.items()}
    assert len(task_means) == 5
    results = []
    methods = PANELS[panel]
    for task, arr in {**task_means, "equal_tasks": np.mean(list(task_means.values()), axis=0)}.items():
        for j, m in enumerate(methods):
            row = {
                "task": task,
                "method": m,
                "entries": len(avg) if task == "equal_tasks" else len(by_task[task]),
            }
            for z, name in enumerate(["rho", "icc"]):
                s = arr[:, j, z]
                d = arr[:, methods.index(REF), z] - s
                lo, hi = interval(d)
                row.update(
                    {name: s[0], name + "_delta": d[0], name + "_delta_lo": lo, name + "_delta_hi": hi}
                )
            results.append(row)
    pd.DataFrame(results).to_csv(OUT / panel / "tasks.csv", index=False)


def support_summary(data, dest):
    """Separate a change of endpoints from a change of contributing clips for the reference."""

    def read_keys(path):
        keys = pd.read_csv(
            path / "entries_keys.csv", keep_default_na=False, dtype={k: str for k in score.K}
        )
        return keys[keys.method.eq(REF)].set_index(score.K, verify_integrity=True)

    original = read_keys(OUT / "anchor")
    common = read_keys(dest)
    records = []
    for label, values, selected in [
        ("paper", data[["worn", REF]], original),
        ("paper_restricted_to_joint_keys", data[["worn", REF]], original.loc[common.index]),
        ("joint", data, common),
    ]:
        obs = values.dropna().reset_index()
        kept = obs.merge(selected.reset_index()[score.K], on=score.K, validate="many_to_one")
        counts = kept.groupby(score.K).subject.nunique().reindex(selected.index)
        np.testing.assert_array_equal(counts, selected.n)
        grouped = selected.reset_index().groupby(["group", "feature"])[["rho", "icc"]].mean()
        records.append(
            {
                "mask": label,
                "finite_clip_keys": len(obs),
                "scored_clip_keys": len(kept),
                "scored_clips": kept.clip_id.nunique(),
                "people": kept.subject.nunique(),
                "keys": len(selected),
                "entries": len(grouped),
                "min_n": counts.min(),
                "max_n": counts.max(),
                "reference_rho": grouped.rho.mean(),
                "reference_icc": grouped.icc.mean(),
            }
        )
    pd.DataFrame(records).to_csv(dest / "support_summary.csv", index=False)


def analyze(panel):
    dest = OUT / panel
    dest.mkdir(parents=True, exist_ok=True)
    data = frame(panel)
    methods = PANELS[panel]
    entries, avg, groups, contrasts = stats(data, methods, dest)
    groups.to_csv(dest / "groups.csv", index=False)
    if panel == "external":
        support_summary(data, dest)
    if panel == "anchor":
        for name, d, cols in [
            ("groups", groups, ["group", "method"]),
            ("entries", entries, ["group", "feature", "method"]),
            ("contrasts", contrasts, ["group", "measure", "candidate", "comparator"]),
        ]:
            ref = pd.read_csv(FOLLOW / ("all_" + name + ".csv")).set_index(cols).sort_index()
            out = d.set_index(cols).sort_index()
            pd.testing.assert_frame_equal(ref, out, check_dtype=False, atol=1e-12, rtol=0)
        print("Paper groups, entries and paired intervals reproduced.")
    else:
        # Each alternative plus the original anchor mask separately. Never pool
        # these rows as though they came from one fixed set of participants.
        runs = PRIVATE / "sensitivity" / panel
        sensitivity = []
        shared = data.notna().all(axis=1)
        all_keys = pd.read_csv(dest / "entries_missing_keys.csv").empty
        for m in methods[1:]:
            if data[m].notna().equals(shared) and all_keys:
                g, c = groups, contrasts
            elif m in PAPER:
                g = pd.read_csv(FOLLOW / "all_groups.csv")
                c = pd.read_csv(FOLLOW / "all_contrasts.csv")
            else:
                d = runs / m
                d.mkdir(parents=True, exist_ok=True)
                _, _, g, c = stats(data, [REF, m], d)
            for row in c[(c.candidate == REF) & (c.comparator == m)].itertuples():
                s = g[g.group.eq(row.group)].set_index("method")
                sensitivity.append(
                    {
                        "method": m,
                        "group": row.group,
                        "metric": row.measure,
                        "entries": row.entries,
                        "reference": s.loc[REF, row.measure],
                        "alternative": s.loc[m, row.measure],
                        "delta": row.delta,
                        "lo": row.lo,
                        "hi": row.hi,
                    }
                )
        pd.DataFrame(sensitivity).to_csv(dest / "pairwise_support.csv", index=False)
    task_weighting(panel, avg)
    return compare_features(panel, avg)


if __name__ == "__main__":
    import sys

    analyze(sys.argv[1])
