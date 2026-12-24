"""Step 1b. Is part of the waveform mismatch a clock offset between video and worn sensors?

For each clip we shift the body signal by -0.4..0.4 s and record the aligned correlation at every
shift, site, signal and band. A clip-level lag is chosen on one half of the clip (all 15 gyroscopes
pooled, 0.1-6 Hz) and scored on the other half, so the gain is not an in-sample maximum.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/01_root_cause"
STEP, SPAN = 2, 52          # 2 samples = 15.6 ms; +-52 samples = +-0.41 s
LAGS = np.arange(-SPAN, SPAN + 1, STEP)


def corr_parts(x, y):
    """Numerator and both energies of the correlation, so halves and sites can be pooled."""
    return np.array([np.sum(x * y), np.sum(x * x), np.sum(y * y)])


def one(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    out = []
    for signal in ("gyr", "acc"):
        for i, name in enumerate(vimu.NAMES):
            x, y = clip[f"body_{signal}"][i], clip[f"real_{signal}"][i]
            ok = clip["real_valid"][i] & clip["body_valid"][i] & np.isfinite(x).all(1) & np.isfinite(y).all(1)
            sl = vimu.longest(ok)
            if sl.stop - sl.start < (vimu.MIN_SECONDS + 2 * SPAN / fs) * fs:
                continue
            for label, (lo, hi) in vimu.BANDS.items():
                a, b = vimu.band(x[sl], fs, lo, hi), vimu.band(y[sl], fs, lo, hi)
                core = slice(SPAN, len(b) - SPAN)          # the same worn samples at every lag
                target = b[core]
                middle = len(target) // 2
                halves = [slice(0, middle), slice(middle, len(target))]
                for lag in LAGS:
                    shifted = a[SPAN - lag: len(a) - SPAN - lag]   # positive lag: video is late
                    aligned = vimu.cross_half(shifted, target)
                    parts = [corr_parts(aligned[h], target[h]) for h in halves]
                    out.append((name, signal, label, int(lag), *parts[0], *parts[1]))
    table = pd.DataFrame(out, columns=["site", "signal", "band", "lag", "n1", "x1", "y1", "n2", "x2", "y2"])
    return table.assign(clip_id=row["clip_id"], subject=row["subject"], task=row["task"], cohort=row["cohort"], fs=fs)


def r(n, x, y):
    return n / np.sqrt(x * y)


if __name__ == "__main__":
    cat = vimu.catalog()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        table = pd.concat(pool.map(one, cat.to_dict("records"), chunksize=4), ignore_index=True)
    table.to_pickle(vimu.PRIVATE / "01b_lag_curves.pkl")
    # Clip-level lag: pooled gyroscope correlation over sites, picked on half 1 and on half 2 separately.
    gyro = table[(table.signal == "gyr") & (table.band == "full")]
    pooled = gyro.groupby(["clip_id", "lag"])[["n1", "x1", "y1", "n2", "x2", "y2"]].sum().reset_index()
    pooled["r1"], pooled["r2"] = r(pooled.n1, pooled.x1, pooled.y1), r(pooled.n2, pooled.x2, pooled.y2)
    pick1 = pooled.loc[pooled.groupby("clip_id").r1.idxmax()].set_index("clip_id").lag
    pick2 = pooled.loc[pooled.groupby("clip_id").r2.idxmax()].set_index("clip_id").lag
    both = pooled.assign(r=r(pooled.n1 + pooled.n2, pooled.x1 + pooled.x2, pooled.y1 + pooled.y2))
    best = both.loc[both.groupby("clip_id").r.idxmax()].set_index("clip_id").lag
    lags = pd.DataFrame(dict(lag_half1=pick1, lag_half2=pick2, lag_all=best)).reset_index()
    lags = lags.merge(cat[["clip_id", "subject", "task", "cohort", "camera", "camera_clock_uncertainty_s"]], on="clip_id")
    fs = 128.0
    for key in ("lag_half1", "lag_half2", "lag_all"):
        lags[key + "_ms"] = 1000 * lags[key] / fs
    lags.to_csv(vimu.PRIVATE / "01b_clip_lags.csv", index=False)
    print("clips with a lag estimate:", len(lags))
    print(lags.groupby("task").agg(median_ms=("lag_all_ms", "median"), iqr_lo=("lag_all_ms", lambda v: v.quantile(.25)),
                                  iqr_hi=("lag_all_ms", lambda v: v.quantile(.75)),
                                  abs_med=("lag_all_ms", lambda v: v.abs().median()),
                                  half_agreement_ms=("lag_half1_ms", lambda v: (v - lags.loc[v.index, "lag_half2_ms"]).abs().median())).round(1).to_string())
    # Score: no shift, cross-half lag (half 2 scored at the lag picked on half 1 and vice versa), oracle lag.
    t = table.merge(lags[["clip_id", "lag_half1", "lag_half2", "lag_all"]], on="clip_id")
    zero = t[t.lag == 0].assign(mode="no shift")
    zero["r"] = r(zero.n1 + zero.n2, zero.x1 + zero.x2, zero.y1 + zero.y2)
    a = t[t.lag == t.lag_half2][["clip_id", "site", "signal", "band", "n1", "x1", "y1"]]
    b = t[t.lag == t.lag_half1][["clip_id", "site", "signal", "band", "n2", "x2", "y2"]]
    cross = a.merge(b, on=["clip_id", "site", "signal", "band"]).merge(zero[["clip_id", "site", "signal", "band", "subject", "task", "cohort"]], on=["clip_id", "site", "signal", "band"])
    cross["r"], cross["mode"] = r(cross.n1 + cross.n2, cross.x1 + cross.x2, cross.y1 + cross.y2), "clip lag, cross-half"
    ratio_zero = np.sqrt((zero.x1 + zero.x2) / (zero.y1 + zero.y2))
    allr = pd.concat([zero[["clip_id", "site", "signal", "band", "subject", "task", "cohort", "r", "mode"]],
                      cross[["clip_id", "site", "signal", "band", "subject", "task", "cohort", "r", "mode"]]])
    ev = allr[allr.cohort == "evaluation"]
    summary = vimu.by_person(ev, ["r"], ["mode", "task", "signal", "band"])
    summary.round(4).to_csv(OUT / "b_lag_effect.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.pivot_table(index=["signal", "task"], columns=["band", "mode"], values="r").round(2).to_string())
    # Site-specific lag curve (median over clips) to see whether lag depends on the site.
    site = table[(table.band == "full") & (table.cohort == "evaluation")].copy()
    site["r"] = r(site.n1 + site.n2, site.x1 + site.x2, site.y1 + site.y2)
    curve = site.groupby(["task", "signal", "site", "lag"]).r.mean().reset_index()
    peak = curve.loc[curve.groupby(["task", "signal", "site"]).r.idxmax()]
    peak = peak.assign(lag_ms=1000 * peak.lag / fs)
    peak.round(3).to_csv(OUT / "b_lag_peak_by_site.csv", index=False)
    print(peak.pivot_table(index="site", columns=["signal", "task"], values="lag_ms").round(0).to_string())
