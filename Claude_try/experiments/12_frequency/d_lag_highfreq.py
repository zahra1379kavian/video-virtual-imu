"""12d. Is part of the 3-6 Hz disagreement a clock offset between video and worn sensors?

A lag of 30 ms costs little below 1 Hz but is a phase error of 40 degrees at 3.75 Hz and 57 degrees at 5.25 Hz.
The 30 Hz full-resolution tracks are precise enough to measure it. For the three trunk sites (vertical translational
acceleration, as in 13a/14b):
  lag        the shift of the tracked signal that maximises its correlation with the worn signal at 0.5-6 Hz,
             estimated on one half of the clip and applied to the other half (cross-half), over +-0.25 s
  r          per band, before and after that shift; also with the lag of the whole clip (upper bound)
and the same lag estimate from the body model's vertical acceleration for comparison.
Also written: the lag per clip (private/12d_clip_lags.csv), to see whether it is a property of the recording session.
Uses worn data: a diagnostic of the reference alignment, not a method.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "13_translation"))
from a_image_vertical import corr, to_clip
import tracks
import vimu

warnings.filterwarnings("ignore")
OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/12_frequency"
BANDS = {"0.5-1.5": (0.5, 1.5), "1.5-3": (1.5, 3.0), "3-4.5": (3.0, 4.5), "4.5-6": (4.5, 6.0), "3-6": (3.0, 6.0)}
SITES = (0, 1, 2)
G = 9.80665
SPAN = 32                                   # +-0.25 s at 128 Hz


def best_lag(a, b):
    """Samples by which a must be delayed to match b (lists of 1-D arrays, pooled), with parabolic refinement."""
    lags = np.arange(-SPAN, SPAN + 1)
    score = np.zeros(len(lags))
    for x, y in zip(a, b):
        core = slice(SPAN, len(x) - SPAN)
        for k, lag in enumerate(lags):
            score[k] += np.sum(x[SPAN - lag: len(x) - SPAN - lag] * y[core])
    k = int(np.argmax(score))
    shift = 0.0
    if 0 < k < len(lags) - 1:
        y0, y1, y2 = score[k - 1], score[k], score[k + 1]
        shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-30)
    return lags[k] + shift


def delayed(x, lag):
    n = np.arange(len(x))
    return np.interp(n - lag, n, x)


def one(job):
    row, view = job
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    t = clip["video_t"]
    lk = tracks.load_lk(f"{row['clip_id']}__{view['camera']}")
    if lk is None or "body_pos" not in clip:
        return [], None
    mpp = tracks.metres_per_pixel(lk["xy"], row["height_m"])
    if mpp is None:
        return [], None
    up = -tracks.path_from_steps(lk["step"], mpp)[:, :, 1]
    est, body, worn, ok = {}, {}, {}, np.ones(len(t), bool)
    for i in SITES:
        q, a = clip["real_quat"][i], clip["real_acc"][i]
        est[i] = to_clip(lk["t"], up[:, i], t)
        body[i] = clip["body_pos"][i][:, 2].astype(float)
        ok &= clip["real_valid"][i] & clip["body_valid"][i] & np.isfinite(a).all(1) & np.isfinite(q).all(1) & np.isfinite(est[i]) & np.isfinite(body[i])
        worn[i] = Rotation.from_quat(np.nan_to_num(q[:, [1, 2, 3, 0]], nan=0.5)).apply(np.nan_to_num(a.astype(float)))[:, 2] - G
    sl = vimu.longest(ok)
    if sl.stop - sl.start < 5 * fs:
        return [], None

    def acc(p, lo, hi):
        sos = butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos")
        return np.gradient(np.gradient(sosfiltfilt(sos, p[sl] - p[sl].mean()), 1 / fs), 1 / fs)

    def flt(x, lo, hi):
        return sosfiltfilt(butter(2, [lo, hi], btype="bandpass", fs=fs, output="sos"), x[sl] - x[sl].mean())

    edge = int(0.5 * fs)
    core = slice(edge, sl.stop - sl.start - edge)
    wide_v = [acc(est[i], 0.5, 6)[core] for i in SITES]
    wide_b = [acc(body[i], 0.5, 6)[core] for i in SITES]
    wide_w = [flt(worn[i], 0.5, 6)[core] for i in SITES]
    n = len(wide_w[0])
    halves = [slice(0, n // 2), slice(n // 2, n)]
    lag_clip = best_lag(wide_v, wide_w)
    lag_half = [best_lag([x[h] for x in wide_v], [x[h] for x in wide_w]) for h in halves]
    lag_body = best_lag(wide_b, wide_w)
    rows = []
    for label, (lo, hi) in BANDS.items():
        for source, paths in (("tracks", est), ("body", body)):
            for i in SITES:
                v, w = acc(paths[i], lo, hi)[core], flt(worn[i], lo, hi)[core]
                cross = np.concatenate([delayed(v, lag_half[1])[halves[0]], delayed(v, lag_half[0])[halves[1]]])
                rows.append(dict(site=vimu.NAMES[i], band=label, source=source, r_raw=corr(v, w), r_cross_half_lag=corr(cross, w),
                                 r_clip_lag=corr(delayed(v, lag_clip), w)))
    tag = dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"], kind=row["kind"], camera=view["camera"])
    info = tag | dict(lag_ms=1000 * lag_clip / fs, lag_first_ms=1000 * lag_half[0] / fs, lag_second_ms=1000 * lag_half[1] / fs,
                      lag_body_ms=1000 * lag_body / fs, seconds=n / fs, start_s=float(t[sl.start]))
    return [x | tag for x in rows], info


if __name__ == "__main__":
    cat = vimu.catalog("evaluation")
    cat = cat[cat.task.isin(["walk", "tug", "sit_to_stand", "turn_360"])]
    main = tracks.views(main_only=True).set_index("clip_id")
    jobs = [(row, main.loc[row["clip_id"]].to_dict()) for row in cat.to_dict("records") if row["clip_id"] in main.index]
    with ProcessPoolExecutor(14) as pool:
        parts = list(pool.map(one, jobs, chunksize=4))
    table = pd.DataFrame([x for rows, _ in parts for x in rows])
    lags = pd.DataFrame([info for _, info in parts if info])
    lags.to_csv(vimu.PRIVATE / "12d_clip_lags.csv", index=False)
    table.to_pickle(vimu.PRIVATE / "12d_lag_highfreq.pkl")
    pd.set_option("display.width", 250)
    s = vimu.by_person(table, ["r_raw", "r_cross_half_lag", "r_clip_lag"], ["task", "source", "band"])
    s.round(3).to_csv(OUT / "d_lag_highfreq.csv", index=False)
    print("clips", lags.clip_id.nunique(), "people", lags.subject.nunique())
    print(s.pivot_table(index=["task", "source"], columns="band", values=["r_raw", "r_cross_half_lag", "r_clip_lag"])[["r_raw", "r_cross_half_lag", "r_clip_lag"]].round(2).to_string())
    g = lags.groupby("task").lag_ms
    print("\nlag of the tracked signal behind the worn signal (ms), per clip")
    print(pd.DataFrame(dict(median=g.median(), q10=g.quantile(0.1), q90=g.quantile(0.9), median_abs=lags.lag_ms.abs().groupby(lags.task).median(), clips=g.size())).round(1).to_string())
    halves = lags[["lag_first_ms", "lag_second_ms"]].dropna()
    print("agreement of the two half-clip lags: r = %.2f, median |difference| = %.1f ms" % (halves.corr().iloc[0, 1], (halves.lag_first_ms - halves.lag_second_ms).abs().median()))
    print("tracks-based lag against body-model-based lag: r = %.2f" % lags[["lag_ms", "lag_body_ms"]].corr().iloc[0, 1])
    person = lags.groupby(["subject", "task"]).lag_ms.agg(["median", "std", "size"])
    print("within person and task: median SD of clip lags %.1f ms; SD across people of the person median %.1f ms" % (person["std"].median(), person["median"].groupby("task").std().mean()))
    stats = pd.DataFrame(dict(all_clips_sd=[lags.lag_ms.std()], within_person_task_sd=[person["std"].median()],
                              across_person_sd=[person["median"].groupby("task").std().mean()], median_abs=[lags.lag_ms.abs().median()]))
    stats.round(2).to_csv(OUT / "d_lag_statistics.csv", index=False)
