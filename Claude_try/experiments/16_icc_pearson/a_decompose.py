"""16a. Why can ICC rise while Pearson r falls? Check of the calculations and a decomposition, descriptor by descriptor.

For two measurements of the same people, Lin's concordance coefficient factorises exactly:
    CCC = r * C_b,   C_b = 2 / (v + 1/v + u^2),   v = SD_virtual / SD_worn,   u = (mean_virtual - mean_worn) / sqrt(SD_virtual SD_worn)
r is how well people are ordered and spaced (blind to any shift or rescaling); C_b is 1 only when the two measurements
have the same mean and the same spread across people. ICC(A,1) for two measurements is numerically close to CCC.
A method can therefore gain ICC by fixing mean and spread (C_b) while losing r.

This script
  1. recomputes ICC(A,1) with an independent ANOVA implementation and compares it with lib/features.icc and with CCC;
  2. reports r, C_b, v, u and ICC per method and task (median over 15 sites x 2 signals x 11 descriptors);
  3. tests two explanations for the body model's high Pearson r in standing:
       settling movements   descriptors recomputed without the first 5 s and the last 2 s of each standing clip;
       a few people         leave-one-person-out range of the median Pearson r, and Spearman's rank correlation.
No fitting. Uses the stored window descriptors of every method.
"""
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import classify
import dataset
import features as F
import site_features
import splits
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/16_icc_pearson"
METHODS = ["body", "rout", "r_mount_eq2", "tr_v2", "hyb5"]
HEAD_WINDOWS, TAIL_WINDOWS = 4, 2          # windows start every 1.25 s: starts 0-3.75 s, and the last two


def icc_a1(x, y):
    """ICC(A,1), two-way, absolute agreement, single measurement (McGraw & Wong 1996), from mean squares."""
    data = np.column_stack([x, y])
    n, k = data.shape
    grand = data.mean()
    msr = k * ((data.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((data.mean(0) - grand) ** 2).sum() / (k - 1)
    mse = ((data - data.mean(1, keepdims=True) - data.mean(0) + grand) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)


def parts(x, y):
    sx, sy = x.std(), y.std()
    if sx < 1e-12 or sy < 1e-12:
        return None
    r = float(np.corrcoef(x, y)[0, 1])
    v, u = sy / sx, (y.mean() - x.mean()) / np.sqrt(sx * sy)
    cb = 2 / (v + 1 / v + u * u)
    rho = float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    return dict(pearson=r, spearman=rho, c_b=cb, scale=v, shift=u, ccc=r * cb, icc=icc_a1(x, y), icc_lib=F.icc(x, y))


def person_values(rows, people, quiet):
    """{task: DataFrame(people x 330)} of mean window descriptors; quiet drops the first and last windows in standing."""
    out = {}
    for r in rows:
        if r["subject"] not in people:
            continue
        f = r["feats"]
        if quiet and r["task"] == "sway":
            if len(f) <= HEAD_WINDOWS + TAIL_WINDOWS + 2:
                continue
            f = f[HEAD_WINDOWS: len(f) - TAIL_WINDOWS]
        out.setdefault(r["task"], []).append((r["subject"], r["clip_id"], f.mean(0).reshape(-1)))
    return {task: pd.DataFrame(np.stack([v for _, _, v in items]), index=pd.MultiIndex.from_tuples([(s, c) for s, c, _ in items]))
            for task, items in out.items()}


def main():
    data = dataset.load()
    split = splits.people()
    rows_out = []
    for role in ("explore", "confirm"):
        people = split[role]
        pool = [d for d in data if d["subject"] in split["explore"] + split["development"] + split["confirm"]]
        stored = {name: classify.load_features(name, pool) for name in ["worn"] + METHODS}
        for quiet in (False, True):
            worn = person_values(stored["worn"], people, quiet)
            for name in METHODS:
                virt = person_values(stored[name], people, quiet)
                for task in worn:
                    if task not in virt or (quiet and task != "sway"):
                        continue
                    common = worn[task].index.intersection(virt[task].index)
                    a = worn[task].loc[common].groupby(level=0).mean()
                    b = virt[task].loc[common].groupby(level=0).mean().loc[a.index]
                    if len(a) < 10:
                        continue
                    av, bv = a.to_numpy(), b.to_numpy()
                    for col in range(av.shape[1]):
                        p = parts(av[:, col], bv[:, col])
                        if p is None:
                            continue
                        unit, k = divmod(col, 11)
                        signal, site = divmod(unit, 15)
                        loo = [np.corrcoef(np.delete(av[:, col], i), np.delete(bv[:, col], i))[0, 1] for i in range(len(av))]
                        rows_out.append(p | dict(role=role, quiet=quiet, method=name, task=task, signal=("acc", "gyr")[signal], site=vimu.NAMES[site],
                                                 group=vimu.GROUP[site], descriptor=site_features.NAMES[k], kind=site_features.KIND[site_features.NAMES[k]],
                                                 people=len(av), pearson_loo_min=float(np.nanmin(loo)), pearson_loo_max=float(np.nanmax(loo)),
                                                 sd_worn=float(av[:, col].std()), sd_virtual=float(bv[:, col].std())))
    table = pd.DataFrame(rows_out)
    table.to_pickle(vimu.PRIVATE / "16a_decompose.pkl")
    pd.set_option("display.width", 250)
    print("largest |ICC independent - ICC lib|:", float((table.icc - table.icc_lib).abs().max()),
          "| largest |ICC - CCC|:", float((table.icc - table.ccc).abs().max()), "| median |ICC - CCC|:", float((table.icc - table.ccc).abs().median()))
    cols = ["icc", "ccc", "pearson", "spearman", "c_b", "scale", "shift", "pearson_loo_min", "pearson_loo_max"]
    summary = table.groupby(["role", "quiet", "task", "method"])[cols].median().reset_index()
    summary.round(4).to_csv(OUT / "a_decomposition_by_task.csv", index=False)
    for role in ("explore", "confirm"):
        for task in vimu.TASKS:
            s = summary[summary.role.eq(role) & summary.task.eq(task) & ~summary.quiet]
            print(f"\n=== {role} people, {task}: median over descriptors")
            print(s.set_index("method").reindex(METHODS)[cols].round(2).to_string())
        s = summary[summary.role.eq(role) & summary.task.eq("sway") & summary.quiet]
        print(f"\n=== {role} people, sway, settling windows removed")
        print(s.set_index("method").reindex(METHODS)[cols].round(2).to_string())
    sway = table[table.task.eq("sway")]
    kind = sway.groupby(["role", "quiet", "kind", "method"])[["icc", "pearson", "c_b"]].median().reset_index()
    kind.round(4).to_csv(OUT / "a_sway_by_kind.csv", index=False)
    grp = sway.groupby(["role", "quiet", "signal", "group", "method"])[["icc", "pearson", "c_b", "scale", "shift"]].median().reset_index()
    grp.round(4).to_csv(OUT / "a_sway_by_group.csv", index=False)
    for role in ("explore", "confirm"):
        print(f"\n=== {role} people, sway: median Pearson by descriptor kind (whole clip | settling removed)")
        t = kind[kind.role.eq(role)].pivot_table(index="kind", columns=["quiet", "method"], values="pearson")
        print(t.round(2).to_string())
        print(f"=== {role} people, sway: median Pearson by signal and site group (whole clip | settling removed)")
        t = grp[grp.role.eq(role)].pivot_table(index=["signal", "group"], columns=["quiet", "method"], values="pearson")
        print(t.round(2).to_string())


if __name__ == "__main__":
    main()
