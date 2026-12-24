"""12e. One clock offset per recording, and three checks that it is a clock offset.

Writes private/sync_table.csv with, per clip:
  lag_ms        the offset used everywhere else: pooled over all clips of the recording (tracks; sway: pendulum)
  lag_loo_ms    the same with the clip itself left out (other clips of the recording), where there are others
  lag_other_ms  from the person's OTHER recordings only (other tasks), i.e. with no worn data of this recording
  lag_gyro_ms   independent estimate from the body-model gyroscope at thighs and shanks (moving tasks)
Checks printed: tracks against gyroscope estimate; a recording's offset against the same person's other recordings;
spread within and between recordings.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

import sync
import vimu

warnings.filterwarnings("ignore")
OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/12_frequency"


if __name__ == "__main__":
    cat = vimu.catalog()
    with ProcessPoolExecutor(14) as pool:
        got = dict(pool.map(sync.curves, cat.to_dict("records"), chunksize=4))
    cat["recording"] = cat.real_aligned_imu + "|" + cat.task + "|" + cat.condition.astype(str)
    rows = []
    for rec, group in cat.groupby("recording"):
        ids = list(group.clip_id)
        primary = "sway" if group.task.iloc[0] == "sway" else "tracks"
        have = [c for c in ids if primary in got[c]]
        pooled = sync.summarise([got[c][primary] for c in have]) if have else (np.nan, np.nan)
        gyro = [got[c]["gyro"] for c in ids if "gyro" in got[c]]
        gyro_lag = sync.summarise(gyro)[0] if gyro else np.nan
        tracks_only = pooled
        if primary == "tracks" and (have or gyro):
            # joint estimate: the two normalised cross-correlation curves are added, so the estimator with the sharper
            # and higher peak decides (tracks where the trunk moves vertically, gyroscope in turns)
            total = 0
            for items in ([got[c]["tracks"] for c in have], gyro):
                if items:
                    curve = sum(c for c, _, _ in items)
                    total = total + curve / np.sqrt(sum(e for _, e, _ in items) * sum(e for _, _, e in items) + 1e-30)
            pooled = (1000.0 * sync.peak(total) / 128.0, float(np.max(total)) / (2 if have and gyro else 1))
        for c in ids:
            others = [got[o][primary] for o in have if o != c]
            own = sync.summarise([got[c][primary]])[0] if primary in got[c] else np.nan
            rows.append(dict(clip_id=c, subject=group.subject.iloc[0], task=group.task.iloc[0], condition=group.condition.iloc[0],
                             recording=rec, clips=len(ids), lag_ms=pooled[0], peak_r=pooled[1], lag_tracks_ms=tracks_only[0], lag_clip_ms=own,
                             lag_loo_ms=sync.summarise(others)[0] if others else np.nan, lag_gyro_ms=gyro_lag))
    table = pd.DataFrame(rows)
    rec = table.drop_duplicates("recording")
    # offset predicted from the same person's other recordings (median of their offsets)
    other = {}
    for subject, g in rec.groupby("subject"):
        for r in g.itertuples():
            rest = g[(g.recording != r.recording) & g.lag_ms.notna() & g.peak_r.gt(0.2)]
            other[r.recording] = float(rest.lag_ms.median()) if len(rest) else np.nan
    table["lag_other_ms"] = table.recording.map(other)
    table.drop(columns="recording").to_csv(sync.FILE, index=False)
    rec = table.drop_duplicates("recording")
    pd.set_option("display.width", 250)
    print("recordings", len(rec), "| with an offset", int(rec.lag_ms.notna().sum()))
    g = rec.groupby("task")
    print(pd.DataFrame(dict(recordings=g.size(), median=g.lag_ms.median(), sd=g.lag_ms.std(), median_abs=g.lag_ms.apply(lambda v: v.abs().median()),
                            peak_r=g.peak_r.median())).round(1).to_string())
    m = rec[rec.task.ne("sway")].dropna(subset=["lag_tracks_ms", "lag_gyro_ms"])
    d = (m.lag_tracks_ms - m.lag_gyro_ms).abs()
    print("tracks against gyroscope estimate, moving recordings: n = %d, r = %.2f, median |difference| = %.1f ms, within 20 ms: %.0f%%"
          % (len(m), m[["lag_tracks_ms", "lag_gyro_ms"]].corr().iloc[0, 1], d.median(), 100 * (d < 20).mean()))
    print(pd.DataFrame(dict(median_abs_difference=d.groupby(m.task).median(), within_20ms=(d < 20).groupby(m.task).mean(), n=d.groupby(m.task).size())).round(2).to_string())
    close = m[d < 20]
    print("where the two agree within 20 ms: r = %.2f over n = %d" % (close[["lag_tracks_ms", "lag_gyro_ms"]].corr().iloc[0, 1], len(close)))
    o = rec.dropna(subset=["lag_ms", "lag_other_ms"])
    print("a recording's offset against the person's other recordings: n = %d, r = %.2f, median |difference| = %.1f ms"
          % (len(o), o[["lag_ms", "lag_other_ms"]].corr().iloc[0, 1], (o.lag_ms - o.lag_other_ms).abs().median()))
    for task in vimu.TASKS:
        oo = o[o.task.eq(task)]
        if len(oo) > 5:
            print("   %-13s n = %2d, r = %.2f, median |difference| = %.1f ms" % (task, len(oo), oo[["lag_ms", "lag_other_ms"]].corr().iloc[0, 1], (oo.lag_ms - oo.lag_other_ms).abs().median()))
    w = table[table.clips.ge(3)].dropna(subset=["lag_clip_ms"])
    print("clips within a recording: median SD of single-clip offsets %.1f ms; leave-one-out against pooled: median |difference| %.2f ms"
          % (w.groupby("recording" if "recording" in w else "subject").lag_clip_ms.std().median(), (table.lag_loo_ms - table.lag_ms).abs().median()))
    wide = rec.pivot_table(index="subject", columns="task", values="lag_ms")
    print("correlation of offsets between tasks across people\n", wide.corr().round(2).to_string())
    stats = pd.DataFrame(dict(task=rec.task, lag_ms=rec.lag_ms)).groupby("task").lag_ms.agg(["size", "median", "std"]).round(2)
    stats.to_csv(OUT / "e_sync_offsets_by_task.csv")
