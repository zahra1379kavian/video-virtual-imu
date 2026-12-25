"""15c. Which ingredient of the standing signal decides how well people are RANKED by sway magnitude?

The report's sway-magnitude features are statistics of the lumbar accelerometer's two horizontal sensor axes after a
3.5 Hz low-pass (movement_features/main_code/imu_feature_math.sway_signals). Here the simplest of them, the standard
deviation per axis, is computed the same way for the worn sensor and for pendulum signals that differ in one
ingredient at a time, and people are ranked (Spearman across people; a person's clips are averaged per condition).
Also per band, to see where the ranking is carried. No fitting. All 35 evaluation people.

  rout                         the study's export (10 Hz tracks, 0.1-2 Hz, gravity term, fitted gain, noise share)
  at10 / lk30                  tracker: AllTracker 10 Hz on a 320-pixel crop / Lucas-Kanade 30 Hz at full resolution
  _grav / _full                gravity term only / gravity and translation term
  _2                           displacement limited to 0.1-2 Hz (default for lk30: 0.1-6 Hz)
  _dn                          with the noise share from disagreement between camera views
  _main                        the body model's camera only
  fuse                         AllTracker below 0.5 Hz, Lucas-Kanade above (lib/sway.fused_displacement)
The table is given for all 35 evaluation people and for the explore people alone; choices are made on the latter.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import spearmanr

import sway
import vimu

warnings.filterwarnings("ignore")
OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/15_sway"
VARIANTS = {"at10_grav": ("at10", (0.1, 2.0), False, False, False), "at10_full": ("at10", (0.1, 2.0), True, False, False),
            "lk30_grav_2": ("lk30", (0.1, 2.0), False, False, False), "lk30_full_2": ("lk30", (0.1, 2.0), True, False, False),
            "lk30_grav": ("lk30", (0.1, 6.0), False, False, False), "lk30_full": ("lk30", (0.1, 6.0), True, False, False),
            "lk30_full_dn": ("lk30", (0.1, 6.0), True, True, False), "lk30_grav_2_dn": ("lk30", (0.1, 2.0), False, True, False),
            "at10_grav_dn": ("at10", (0.1, 2.0), False, True, False), "lk30_full_main": ("lk30", (0.1, 6.0), True, False, True),
            "fuse_full": ("fuse", None, True, False, False), "fuse_full_dn": ("fuse", None, True, True, False),
            "fuse_grav": ("fuse", None, False, False, False),
            # one lean angle shared by trunk and leg sites (lib/sway.shared_tilt)
            "at10_grav_shared": ("at10", (0.1, 2.0), False, False, False), "at10_grav_dn_shared": ("at10", (0.1, 2.0), False, True, False),
            "fuse_grav_shared": ("fuse", None, False, False, False), "fuse_full_shared": ("fuse", None, True, False, False),
            "lk30_full_dn_shared": ("lk30", (0.1, 6.0), True, True, False)}
BANDS = {"lp3.5": None, "0.1-0.5": (0.1, 0.5), "0.5-1": (0.5, 1.0), "1-3.5": (1.0, 3.5)}
SITE = 0


def stats(x, fs):
    """SD of the two horizontal sensor axes after the extractor's 3.5 Hz low-pass, and per band."""
    out = {}
    low = sosfiltfilt(butter(4, 3.5, fs=fs, output="sos"), x[:, :2] - x[:, :2].mean(0), axis=0)
    for label, band in BANDS.items():
        y = low if band is None else vimu.band(x[:, :2], fs, *band)
        out[label] = y.std(0)
    return out


def one(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    t = clip["video_t"].astype(float)
    ok = clip["real_valid"][SITE] & np.isfinite(clip["real_acc"][SITE]).all(1)
    if ok.mean() < 0.99 or len(t) < 12 * fs:
        return []
    est = {"worn": clip["real_acc"][SITE].astype(float), "rout": clip["rout_acc"][SITE].astype(float), "body": clip["body_acc"][SITE].astype(float)}
    for name, (tracker, band, translation, denoise, main) in VARIANTS.items():
        try:
            if tracker == "fuse":
                disp, _ = sway.fused_displacement(row["clip_id"], row["height_m"], t, 0.5, main, denoise)
            else:
                disp, _ = sway.displacement(row["clip_id"], row["height_m"], t, tracker, band, main, denoise)
            if name.endswith("_shared"):
                disp = sway.shared_tilt(clip, disp)
            est[name] = sway.pendulum(clip, disp, translation)[0][SITE]
        except Exception:
            pass
    rows = []
    for name, x in est.items():
        if not np.isfinite(x).all():
            continue
        for label, sd in stats(x, fs).items():
            rows.append(dict(method=name, band=label, x=sd[0], y=sd[1], total=float(np.hypot(*sd))))
    return [r | dict(clip_id=row["clip_id"], subject=row["subject"], condition=row["condition"]) for r in rows]


if __name__ == "__main__":
    cat = vimu.catalog("evaluation")
    cat = cat[cat.task.eq("sway")]
    with ProcessPoolExecutor(10) as pool:
        table = pd.DataFrame([r for part in pool.map(one, cat.to_dict("records"), chunksize=2) for r in part])
    table.to_pickle(vimu.PRIVATE / "15c_magnitude.pkl")
    import splits
    explore = set(splits.people()["explore"])
    everyone = table
    rows = []
    for cohort, table in (("all 35", everyone), ("explore", everyone[everyone.subject.isin(explore)])):
      person = table.groupby(["method", "band", "condition", "subject"])[["x", "y", "total"]].mean().reset_index()
      worn = person[person.method.eq("worn")].set_index(["band", "condition", "subject"])
      for (method, band, condition), g in person[person.method.ne("worn")].groupby(["method", "band", "condition"]):
        g = g.set_index("subject")
        w = worn.loc[(band, condition)].reindex(g.index).dropna()
        g = g.loc[w.index]
        if len(g) < 12:
            continue
        # the sign of an axis is irrelevant for an SD; the horizontal axes may be swapped by a method's frame, so the
        # swapped pairing is also given (total is frame-free)
        direct = np.mean([spearmanr(w.x, g.x)[0], spearmanr(w.y, g.y)[0]])
        swapped = np.mean([spearmanr(w.x, g.y)[0], spearmanr(w.y, g.x)[0]])
        rows.append(dict(cohort=cohort, method=method, band=band, condition=condition, people=len(g), axes_direct=direct, axes_swapped=swapped,
                         total=spearmanr(w.total, g.total)[0], ratio=float(np.median(g.total / w.total))))
    out = pd.DataFrame(rows)
    out.round(3).to_csv(OUT / "c_magnitude_ranking.csv", index=False)
    pd.set_option("display.width", 250)
    order = ["body", "rout", "at10_grav", "at10_grav_dn", "at10_full", "lk30_grav_2", "lk30_grav_2_dn", "lk30_full_2", "lk30_grav", "lk30_full", "lk30_full_dn",
             "lk30_full_main", "fuse_grav", "fuse_full", "fuse_full_dn", "at10_grav_shared", "at10_grav_dn_shared", "fuse_grav_shared", "fuse_full_shared",
             "lk30_full_dn_shared"]
    for cohort in ("all 35", "explore"):
        for value in ("total", "axes_direct"):
            print(f"=== {cohort} people: Spearman across people of lumbar horizontal SD ({value})")
            print(out[out.cohort.eq(cohort)].pivot_table(index="method", columns=["condition", "band"], values=value).reindex(order).round(2).to_string())
