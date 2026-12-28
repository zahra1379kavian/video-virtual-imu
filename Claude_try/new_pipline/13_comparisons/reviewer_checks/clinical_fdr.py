"""6. Participant permutations of the original clinical heatmap statistic, with BH correction."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import clinical_heatmap as heat
import layout
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import study
from scipy.stats import false_discovery_control, rankdata

from review_data import PLOTS, REF, SEED, save

DRAWS = 999_999
FIELDS = list(heat.MEASURES)


def standardized(values):
    ranks = rankdata(values, axis=-1, method="average")
    ranks -= ranks.mean(-1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return ranks / np.linalg.norm(ranks, axis=-1, keepdims=True)


def test_entry(job):
    """Shuffle one clinical record per person, with the same ordering across all keys in a cell."""
    method, key, x, y, observed, seed = job
    union = np.isfinite(x).any(axis=0)
    x = x[:, union]
    y = y[:, union]
    n = x.shape[1]
    # Combine dot products only for keys with identical participant masks.
    parts = {}
    for series in x:
        mask = tuple(np.flatnonzero(np.isfinite(series)))
        assert len(mask) >= 10
        parts[mask] = parts.get(mask, 0.0) + standardized(series[list(mask)]) / len(x)
    ranks = standardized(y)
    rng = np.random.default_rng(seed)
    exceed = np.zeros(len(y), int)
    valid = np.zeros(len(y), int)
    for step in range(0, DRAWS, 4096):
        size = min(4096, DRAWS - step)
        order = rng.permuted(np.broadcast_to(np.arange(n), (size, n)), axis=1)
        if step == 0:
            order = np.vstack([np.arange(n), order])
        stat = 0.0
        for mask, weights in parts.items():
            # A subset of the union needs new midranks after every shuffle.
            z = ranks[:, order] if len(mask) == n else standardized(y[:, order[:, mask]])
            stat = stat + z @ weights
        if step == 0:
            np.testing.assert_allclose(stat[:, 0], observed, atol=1e-12, rtol=0)
            stat = stat[:, 1:]
        valid += np.isfinite(stat).sum(axis=1)
        exceed += (np.abs(stat) >= np.abs(observed[:, None]) - 1e-12).sum(axis=1)
    assert (valid > 0).all()
    return [
        {
            "method": method,
            "group": key[0],
            "feature": key[1],
            "clinical": target,
            "keys": len(x),
            "n_min": min(map(len, parts)),
            "n_max": max(map(len, parts)),
            "n_union": n,
            "rho": observed[i],
            "permutations": DRAWS,
            "defined": valid[i],
            "extreme": exceed[i],
            "p": (exceed[i] + 1) / (valid[i] + 1),
        }
        for i, target in enumerate(FIELDS)
    ]


def inputs(method):
    medians, sides, clinical, cohort = heat.inputs(heat.CLINICAL, method)
    s = clinical.loc[cohort.eq("evaluation"), FIELDS]
    assert set(s.index) == set(study.cohort().subject) and np.isfinite(s).all().all()
    rho, bounds = heat.correlations(medians, sides, s)
    assert rho.notna().all().all()
    x = medians.reindex(columns=s.index).copy()
    x.loc[("walking", heat.POOLED, "", ""), :] = heat.strides_score.composite(sides.reindex(s.index))
    jobs = []
    for i, (key, part) in enumerate(x.groupby(level=["group", "feature"])):
        jobs.append(
            (
                method,
                key,
                part.to_numpy(float),
                s.to_numpy(float).T,
                rho.loc[key, FIELDS].to_numpy(float),
                SEED + i,
            )
        )
    return jobs, rho, bounds


def draw(method, rho, bounds, marks):
    """Reuse the original cell colors and layout. Mark discoveries in the 392-cell family."""
    w, h = 2 * heat.WIDTH + 42, heat.HEIGHT + 115
    fig = plt.figure(figsize=(w / 72, h / 72), facecolor="white")
    fig.text(
        10 / w, 1 - 24 / h, heat.METHODS[method][0], fontsize=22, va="center", weight="bold", color=layout.INK
    )
    fig.text(
        0.345,
        1 - 24 / h,
        "Clinical associations in 35 evaluation participants",
        fontsize=17,
        va="center",
        color=layout.MUTED,
    )
    fig.text(1 - 295 / w, 1 - 24 / h, "Spearman ρ", ha="right", va="center", fontsize=16)
    scale = fig.add_axes([1 - 280 / w, 1 - 21 / h, 255 / w, 10 / h])
    scale.imshow(np.linspace(-1, 1, 513)[None, :], cmap=heat.CMAP, aspect="auto", extent=(-1, 1, 0, 1))
    scale.set(xticks=[-1, -0.5, 0, 0.5, 1], xticklabels=["−1", "−0.5", "0", "0.5", "1"], yticks=[])
    scale.tick_params(length=0, pad=2, labelsize=12)
    scale.set_frame_on(False)
    total = 0
    for left, groups in [(10, list(heat.TASKS)[:3]), (w / 2 + 11, list(heat.TASKS)[3:])]:
        ax = fig.add_axes([left / w, 31 / h, heat.WIDTH / w, (heat.HEIGHT + 36) / h])
        heat.draw_panel(ax, groups, rho, bounds)
        cells = [a for a in ax.texts if a.get_position()[0] > 225 and a.get_position()[1] > 0]
        flags = [
            marks.loc[(group, feature), field]
            for group in groups
            for feature in heat.TASKS[group][1]
            for field in FIELDS
        ]
        assert len(cells) == len(flags)
        for text, mark in zip(cells, flags):
            if mark:
                text.set_text(text.get_text() + "*")
                text.set_weight("bold")
                total += 1
    assert total == marks.to_numpy().sum()
    fig.text(
        10 / w,
        14 / h,
        f"* Benjamini–Hochberg q ≤ 0.05 across this map ({total} of {rho.size} cells)",
        va="center",
        fontsize=14,
        color=layout.INK,
    )
    fig.text(
        1 - 10 / w,
        14 / h,
        "Two-sided participant shuffles. The n range covers all sides and axes.",
        ha="right",
        va="center",
        fontsize=13,
        color=layout.MUTED,
    )
    fig.savefig(PLOTS / ("06_revised.png" if method == REF else "06_gv.png"), dpi=190)
    plt.close(fig)


def main(workers):
    maps = {m: inputs(m) for m in heat.METHODS}
    jobs = [job for jobs, _, _ in maps.values() for job in jobs]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i, result in enumerate(pool.map(test_entry, jobs), 1):
            rows.extend(result)
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} feature rows tested", flush=True)
    df = pd.DataFrame(rows)
    df["q_map"] = df.groupby("method").p.transform(lambda s: false_discovery_control(s, method="bh"))
    df["q_joint"] = false_discovery_control(df.p, method="bh")
    df["survives_map"] = df.q_map.le(0.05)
    df["survives_joint"] = df.q_joint.le(0.05)
    save(df, "06_clinical")
    totals = (
        df.assign(nominal=df.p.lt(0.05))
        .groupby(["method", "clinical"])
        .agg(
            cells=("p", "size"),
            nominal=("nominal", "sum"),
            map_bh=("survives_map", "sum"),
            joint_bh=("survives_joint", "sum"),
        )
        .reset_index()
    )
    save(totals, "06_counts")
    print(totals.to_string(index=False))
    for method, (_, rho, bounds) in maps.items():
        marks = df[df.method.eq(method)].pivot(
            index=["group", "feature"], columns="clinical", values="survives_map"
        )
        draw(method, rho, bounds, marks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    main(parser.parse_args().workers)
