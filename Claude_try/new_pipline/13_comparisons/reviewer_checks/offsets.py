"""5a. Score earlier and later virtual waveforms on a fixed span of worn samples."""

import argparse
import os

import measure
import numpy as np
import pandas as pd
import study
import sync
import vimu

from review_data import LOCAL, REF, save
from wavesensitivity import INDEX, METRICS, run_jobs, summarize

OFFSETS = [-8, -4, -2, 0, 2, 4, 8]
DEST = LOCAL / "offsets"
COLUMNS = ["site", "region", "band", "offset", *METRICS]


def shift(x, d):
    result = np.roll(x, d, axis=1)
    if d > 0:
        result[:, :d] = np.nan
    if d < 0:
        result[:, d:] = np.nan
    return result


def validate(c, cid, x, signal, actual):
    """Compare the vectorized paper scorer with vimu.waveform_rows on the same valid windows."""
    base = sync.lag_samples(cid, float(c["fs"]))
    ok = c["real_valid"].copy()
    for d in OFFSETS:
        ok &= np.isfinite(shift(x, base + d)).all(-1)
    for d in OFFSETS:
        rows = vimu.waveform_rows(dict(c, real_valid=ok), x, signal, lag=base + d)
        check = {
            (vimu.NAMES.index(r["site"]), r["band"]): [r[k] for k in ("r", "ratio", "rmse", "r_fixed")]
            for r in rows
        }
        got = {(r[0], r[2]): r[4:] for r in actual if r[3] == d}
        assert got.keys() == check.keys()
        np.testing.assert_allclose([got[j] for j in got], [check[j] for j in got], atol=1e-9, rtol=1e-9)


def one(job):
    row, check = job
    cid = row["clip_id"]
    path = DEST / (cid + ".pkl")
    if os.environ.get("FRESH") != "1" and path.exists() and not check:
        return
    with np.load(vimu.CACHE / (cid + ".npz")) as inputs:
        c = {k: inputs[k] for k in ("fs", "real_acc", "real_gyr", "real_valid", "body_valid")}
    assert abs(float(c["fs"]) - 128) < 0.5
    root = study.folder(measure.config(REF, cid))
    parts = []
    with np.load(root / (cid + ".npz")) as signals:
        for signal in ("acc", "gyr"):
            x = np.where(c["body_valid"][..., None], signals[signal].astype(float), np.nan)
            # test.score handles the original lag and intersects every finite mask.
            # Include zero so body_valid applies even after the extra shifts.
            shifted = {d: shift(x, d) for d in OFFSETS}
            data = measure.wave_score(c, cid, shifted, signal)
            if check:
                validate(c, cid, x, signal, data)
            if data:
                parts.append(
                    pd.DataFrame(data, columns=COLUMNS).assign(
                        clip_id=cid, subject=row["subject"], task=row["task"], signal=signal
                    )
                )
    tmp = path.with_suffix(".tmp")
    pd.to_pickle(pd.concat(parts) if parts else None, tmp)
    tmp.replace(path)


def gate():
    path = study.OUT / "ablation"
    settings = [REF, "slow", "fast", "short", "long", "low", "high"]
    out = pd.read_csv(path / "groups.csv").query("group == 'standing'").set_index("method")
    out = out.loc[settings, ["rho", "icc"]].copy()
    for key, default in [("SPEED", 0.05), ("HOLD", 10.0), ("UPRIGHT", 0.45)]:
        out[key] = [measure.stance.LIMITS.get(m, {}).get(key, default) for m in settings]
    counts = pd.read_csv(path / "activation.csv")
    counts["group"] = np.where(counts.task.eq("sway"), "standing", "moving")
    opened = counts.groupby(["method", "group"]).opened.sum().unstack()
    save(out.join(opened.add_suffix("_opened")).reset_index(), "05_stance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    gate()
    DEST.mkdir(exist_ok=True)
    cat = study.cohort()
    pilot = set(cat.groupby("task").head(1).clip_id)
    jobs = [(r, r["clip_id"] in pilot) for r in cat.to_dict("records")]
    run_jobs(one, sorted(jobs, key=lambda j: not j[1]), args.workers)
    table = pd.concat([pd.read_pickle(DEST / (cid + ".pkl")) for cid in cat.clip_id])
    frames = {d: g.set_index(INDEX, verify_integrity=True)[METRICS] for d, g in table.groupby("offset")}
    assert list(frames) == OFFSETS and all(t.index.equals(frames[0].index) for t in frames.values())
    summarize("offset", frames, "offset_samples", "samples")
