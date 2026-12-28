"""Identically matched waveform panels, joint uncertainty and analysis checks."""

import argparse

import numpy as np
import pandas as pd

from agreement import analyze, linear_contrast, original, read_new
from study import (
    FOLLOW,
    OUT,
    OVERLAYS,
    PANELS,
    PRINCIPAL,
    PRIVATE,
    REF,
    cohort,
    comparisons,
    folder,
)

INDEX = ["clip_id", "subject", "task", "signal", "site", "region", "band"]
WAVE = ["r", "fixed", "ratio", "rmse"]
LEVELS = ["signal", "region", "band"]


def paper_wave():
    t = pd.read_pickle(FOLLOW / "private/all_waves.pkl")
    assert t.clip_id.nunique() == 968 and set(t.clip_id) <= set(cohort().clip_id)
    store = {
        m: v.set_index(INDEX, verify_integrity=True)[WAVE].sort_index() for m, v in t.groupby("method")
    }
    assert all(x.index.equals(store[REF].index) for x in store.values())
    return store


def clipped(name, old):
    if name in old:
        return old[name]
    raw = pd.read_pickle(PRIVATE / (name + "_waves.pkl")).set_index(INDEX, verify_integrity=True)[WAVE]
    raw = raw.reindex(old[REF].index)
    base = OVERLAYS[name]
    if base in old:
        changed = {p.stem for p in folder(name).glob("*.npz")}
        replace = ~raw.index.get_level_values("clip_id").isin(changed)
        raw.loc[replace] = old[base].loc[replace]
    return raw


def waveform(panel):
    old = paper_wave()
    dest = OUT / panel
    if panel == "anchor":
        for name in ["gv", REF, "htdref"]:
            fresh = pd.read_pickle(PRIVATE / (name + "_waves.pkl")).set_index(INDEX, verify_integrity=True)[
                WAVE
            ]
            fresh = fresh.reindex(old[name].index)
            np.testing.assert_allclose(fresh, old[name], atol=2e-9, rtol=1e-9)
        methods = list(old)
    else:
        methods = PANELS[panel]
    arrays = {m: clipped(m, old) for m in methods}
    good = {m: np.isfinite(d.values).all(axis=1) for m, d in arrays.items()}
    common = np.logical_and.reduce(list(good.values()))
    index = old[REF].index
    assert common.any()
    rows = []
    for sig in ("acc", "gyr"):
        mask = index.get_level_values("signal") == sig
        for m in methods:
            rows.append(
                {
                    "method": m,
                    "signal": sig,
                    "paper_windows": mask.sum(),
                    "available": (good[m] & mask).sum(),
                    "common_windows": (common & mask).sum(),
                    "common_clips": index.get_level_values("clip_id")[common & mask].nunique(),
                }
            )
    pd.DataFrame(rows).to_csv(dest / "waveform_coverage.csv", index=False)
    # First take medians over all sites and clips within participant and task.
    k = ["signal", "task", "region", "band"]
    per_task = pd.concat(
        {m: d.loc[common].groupby(level=k + ["subject"]).median() for m, d in arrays.items()},
        names=["method"],
    )
    people = per_task.groupby(level=LEVELS + ["method", "subject"]).mean()
    for name, stat, levels in [("waves", people, LEVELS), ("waves_task", per_task, k)]:
        g = stat.groupby(level=levels + ["method"])
        vals = g.mean()
        vals["people"] = g.r.count()
        if panel == "anchor":
            orig = (
                pd.read_csv(FOLLOW / ("all_" + name + ".csv")).set_index(levels + ["method"]).sort_index()
            )
            pd.testing.assert_frame_equal(vals, orig, atol=1e-12, rtol=0)
        vals.to_csv(dest / (name + ".csv"))
    pairs = comparisons(panel) if panel != "anchor" else [(REF, m) for m in methods if m != REF]
    if panel == "ablation":
        pairs.append(("interaction", "factorial"))
    members = sorted(cohort().subject.unique())
    contrasts = []
    main = None
    rng = np.random.default_rng(5)
    for key, group in people.groupby(level=LEVELS):
        x = group.reset_index().pivot(index="subject", columns="method", values="r").loc[:, methods]
        assert x.notna().all().all()
        y = x.to_numpy()
        if key == ("acc", "trunk", "mid"):
            assert x.index.tolist() == members
            main = y
        idx = rng.integers(len(y), size=(5000, len(y)))
        for a, b in pairs:
            d = linear_contrast(y, methods, a, b)
            lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
            contrasts.append(
                dict(zip(LEVELS, key), first=a, second=b, people=len(y), delta=d.mean(), lo=lo, hi=hi)
            )
    contrasts = pd.DataFrame(contrasts)
    contrasts.to_csv(dest / "wave_contrasts.csv", index=False)
    if panel == "anchor":
        prior = pd.read_csv(FOLLOW / "all_waves_contrasts.csv").rename(
            columns={"candidate": "first", "comparator": "second"}
        )
        prior = prior[prior["first"].eq(REF)]
        by = LEVELS + ["first", "second"]
        pd.testing.assert_frame_equal(
            prior.set_index(by).sort_index(), contrasts.set_index(by).sort_index(), atol=1e-12, rtol=0
        )
    else:
        task_intervals(per_task, methods, pairs, dest)
    return main


def task_intervals(per_task, methods, pairs, dest):
    """Descriptive paired intervals for the five trunk/head task breakdowns."""
    rows = []
    rng = np.random.default_rng(5)
    levels = ["signal", "task", "band"]
    for key, group in per_task.xs("trunk", level="region").groupby(level=levels):
        x = group.reset_index().pivot(index="subject", columns="method", values="r").loc[:, methods]
        assert x.notna().all().all()
        y = x.to_numpy()
        ix = rng.integers(len(y), size=(5000, len(y)))
        for a, b in pairs:
            d = linear_contrast(y, methods, a, b)
            lo, hi = np.quantile(d[ix].mean(1), [0.025, 0.975])
            rows.append(
                dict(zip(levels, key), first=a, second=b, people=len(y), delta=d.mean(), lo=lo, hi=hi)
            )
    pd.DataFrame(rows).to_csv(dest / "trunk_task_contrasts.csv", index=False)


def simultaneous(panel, feature, acc):
    """One max-standardized-deviation family per experiment, with fully paired participant draws."""
    methods = PANELS[panel]
    ix = np.random.default_rng(94).integers(35, size=(2000, 35))
    waves = np.vstack([acc.mean(0), acc[ix].mean(1)])
    draws = []
    items = []
    for m in PRINCIPAL[panel]:
        for measure, s in [("rho", feature), ("r", waves)]:
            d = s[:, methods.index(REF)] - s[:, methods.index(m)]
            draws.append(d)
            items.append(
                {
                    "metric": measure,
                    "method": m,
                    "reference": s[0, methods.index(REF)],
                    "alternative": s[0, methods.index(m)],
                }
            )
    values = np.array(draws).T
    paired = values[1:][np.isfinite(values[1:]).all(axis=1)]
    assert len(paired) > 1900
    sd = paired.std(0, ddof=1)
    use = sd > 1e-12
    zmax = np.max(np.abs((paired[:, use] - values[0, use]) / sd[use]), axis=1)
    bound = np.quantile(zmax, 0.95)
    for j, item in enumerate(items):
        d = values[0, j]
        half = bound * sd[j] if use[j] else np.nan
        item.update(delta=d, sim_lo=d - half, sim_hi=d + half, valid_draws=len(paired), critical=bound)
    result = pd.DataFrame(items)
    result.to_csv(OUT / panel / "principal.csv", index=False)
    print(result.round(4).to_string(index=False))


def gates(panel):
    d = pd.read_pickle(PRIVATE / (panel + "_gate.pkl"))
    if panel == "external":
        ab = pd.read_pickle(PRIVATE / "ablation_gate.pkl")
        d = pd.concat([d, ab[ab.method.isin([REF, "gv_q", "matched_q"])]])
    assert d.groupby("method").size().eq(969).all() and d.subject.nunique() == 35
    t = d.groupby(["method", "task"]).agg(
        clips=("clip_id", "size"),
        opened=("active", "sum"),
        samples=("samples", "sum"),
        weight=("weight", "sum"),
        changed=("changed", "sum"),
        views=("views", "median"),
    )
    t["weight_fraction"] = t.weight / t.samples
    t["lumbar_changed_fraction"] = t.changed / t.samples
    t.to_csv(OUT / panel / "activation.csv")


def verify():
    # Re-extract all original reference clips with their own orientations.
    for name in ["gv", REF, "htdref"]:
        pd.testing.assert_series_equal(read_new(name), original(name), check_exact=True)
    print("Original signals reproduced the archived feature values on all clips.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=PANELS)
    args = parser.parse_args()
    if args.panel == "anchor":
        verify()
    feat = analyze(args.panel)
    acc = waveform(args.panel)
    if args.panel != "anchor":
        gates(args.panel)
        simultaneous(args.panel, feat, acc)
