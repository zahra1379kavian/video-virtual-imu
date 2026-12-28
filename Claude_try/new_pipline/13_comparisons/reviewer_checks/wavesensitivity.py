"""5. Paired waveform summaries for fixed shifts of the clock or sensor mounts."""

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import study
import vimu

from review_data import REF, save

INDEX = ["clip_id", "subject", "task", "signal", "site", "region", "band"]
METRICS = ["r", "ratio", "rmse", "fixed"]


def run_jobs(worker, jobs, workers):
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(worker, jobs, chunksize=2), 1):
            if i % 100 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} in {time.monotonic() - start:.1f} s", flush=True)


def reference():
    # The paper drops site/band combinations missing from any original method.
    full = pd.read_pickle(study.FOLLOW / "private/all_waves.pkl")
    df = full[full.method.eq(REF)].set_index(INDEX, verify_integrity=True)[METRICS]
    assert df.index.get_level_values("clip_id").nunique() == 968
    return df.sort_index()


def summarize(name, frames, parameter, unit):
    """A common clip/site/band grid, then paper aggregation and paired bootstrap."""
    original = reference()
    paired = pd.concat({k: f.reindex(original.index) for k, f in frames.items()}, axis=1)
    keep = np.isfinite(paired).all(axis=1)
    paired = paired.loc[keep]
    print(name, "paired", len(paired), "of", len(original), "reference windows")
    data = pd.concat({k: paired[k] for k in frames}, names=[parameter]).reset_index()
    data["site"] = data.site.map(dict(enumerate(vimu.NAMES)))
    rows = []
    for area in ["region", "site"]:
        keys = [parameter, "signal", area, "band"]
        per_task = data.groupby([*keys, "subject", "task"])[METRICS].median().reset_index()
        people = per_task.groupby([*keys, "subject"])[METRICS].mean().reset_index()
        people["task"] = "all"
        obs = data.groupby([*keys, "task"]).clip_id.agg(windows="size", clips="nunique").reset_index()
        all_obs = obs.groupby(keys)[["windows", "clips"]].sum().reset_index().assign(task="all")
        counts = pd.concat([obs, all_obs]).set_index([*keys, "task"])
        by = ["task", "signal", area, "band"]
        groups = pd.concat([per_task, people]).groupby(by)
        rng = np.random.default_rng(5)
        for (task, signal, zone, band), group in groups:
            g = group.set_index(["subject", parameter])[METRICS].unstack(parameter)
            assert not g.isna().any().any()
            ix = rng.integers(len(g), size=(5000, len(g)))
            for k in frames:
                diff = (g["r"][k] - g["r"][0]).to_numpy()
                lo, hi = np.quantile(diff[ix].mean(1), [0.025, 0.975])
                item = dict(
                    task=task,
                    signal=signal,
                    level=area,
                    location=zone,
                    band=band,
                    people=len(g),
                    windows=counts.windows[k, signal, zone, band, task],
                    clips=counts.clips[k, signal, zone, band, task],
                    **{parameter: k},
                    delta_r=diff.mean(),
                    lo=lo,
                    hi=hi,
                    delta_rmse=(g["rmse"][k] - g["rmse"][0]).mean(),
                )
                if unit == "samples":
                    item["approx_ms"] = k * 1000 / 128
                item.update({col: g[col][k].mean() for col in METRICS})
                rows.append(item)
    summary = pd.DataFrame(rows)
    save(summary, "05_" + name + "_waves")
    print(
        summary.query("task == 'all' and signal == 'acc' and location == 'trunk' and band == 'mid'")
        .round(5)
        .to_string(index=False)
    )
