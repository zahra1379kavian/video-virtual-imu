"""15a. Standing sway: what limits the accelerometer waveform, and does a 30 Hz full-resolution rebuild help?

Part 1 (worn sensors only). How much of each site's 0.1-6 Hz accelerometer power sits in the first 5 s and the last
2 s of a standing clip (settling movements: lowering the arms, shifting the feet), and how the remaining quiet part
divides into gravity seen through tilt and translation.

Part 2. Pendulum signals from tracked displacement (lib/sway.py), scored like every other method on the whole clip
and on the quiet part only:
  body          the body model (report's method 1)
  rout          the study's export (10 Hz tracks, 0.1-2 Hz, gravity term only, fitted gain)
  at10_grav     10 Hz tracks, gravity term only, no gain            (what `rout` is before its gain)
  at10_full     10 Hz tracks, gravity + translation term
  lk30_grav     30 Hz full-resolution tracks, gravity term only
  lk30_full     30 Hz full-resolution tracks, gravity + translation term, 0.1-6 Hz
  lk30_full_2   the same, displacement limited to 0.1-2 Hz
  lk30_main     lk30_full from the body model's camera only
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

import splits
import sway
import vimu

warnings.filterwarnings("ignore")
OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/15_sway"
BANDS = {"full": (0.1, 6.0), "0.1-0.5": (0.1, 0.5), "0.5-1": (0.5, 1.0), "1-2": (1.0, 2.0), "2-3": (2.0, 3.0), "3-6": (3.0, 6.0)}
HEAD, TAIL = 5.0, 2.0
UP = np.array([0, 0, 9.80665])


def quiet(valid, fs):
    out = valid.copy()
    out[:, : int(HEAD * fs)] = False
    out[:, -int(TAIL * fs):] = False
    return out


def one(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    t = clip["video_t"].astype(float)
    T = len(t)
    worn_rows = []
    for i, name in enumerate(vimu.NAMES):
        a, q, ok = clip["real_acc"][i].astype(float), clip["real_quat"][i], clip["real_valid"][i]
        if not (ok.all() and np.isfinite(a).all() and np.isfinite(q).all()) or T < 12 * fs:
            continue
        grav = Rotation.from_quat(q[:, [1, 2, 3, 0]]).inv().apply(UP)
        x = vimu.band(a, fs, 0.1, 6)
        edge = np.zeros(T, bool)
        edge[: int(HEAD * fs)] = True
        edge[-int(TAIL * fs):] = True
        item = dict(site=name, edge_power_share=float((x[edge] ** 2).sum() / (x ** 2).sum()),
                    rms_whole=float(np.sqrt((x ** 2).mean())), rms_quiet=float(np.sqrt((x[~edge] ** 2).mean())))
        for label, (lo, hi) in BANDS.items():
            g, l, f = (vimu.band(v, fs, lo, hi)[~edge] for v in (grav, a - grav, a))
            item[f"gravity_share_{label}"] = float((g ** 2).mean() / max((f ** 2).mean(), 1e-30))
            item[f"translation_share_{label}"] = float((l ** 2).mean() / max((f ** 2).mean(), 1e-30))
            item[f"rms_quiet_{label}"] = float(np.sqrt((f ** 2).mean()))
        worn_rows.append(item)
    est = {"body": (clip["body_acc"], clip["body_gyr"]), "rout": (clip["rout_acc"], clip["rout_gyr"])}
    views = {}
    for name, (tracker, band, translation, main) in {
            "at10_grav": ("at10", (0.1, 2.0), False, False), "at10_full": ("at10", (0.1, 2.0), True, False),
            "lk30_grav": ("lk30", (0.1, 6.0), False, False), "lk30_full": ("lk30", (0.1, 6.0), True, False),
            "lk30_full_2": ("lk30", (0.1, 2.0), True, False), "lk30_main": ("lk30", (0.1, 6.0), True, True)}.items():
        try:
            disp, used = sway.displacement(row["clip_id"], row["height_m"], t, tracker, band, main)
            est[name] = sway.pendulum(clip, disp, translation)
            views[name] = len(used)
        except Exception as error:
            continue
    rows = []
    for name, (acc, gyr) in est.items():
        for part, mask in (("whole", clip["real_valid"]), ("quiet", quiet(clip["real_valid"], fs))):
            c = dict(clip, real_valid=mask)
            for signal, values in (("acc", acc), ("gyr", gyr)):
                values = np.where(clip["body_valid"][:, :, None], values, np.nan)
                for item in vimu.waveform_rows(c, values, signal, bands=BANDS):
                    rows.append(item | dict(method=name, part=part, views=views.get(name, 0)))
    tag = dict(clip_id=row["clip_id"], subject=row["subject"], condition=row["condition"])
    return [x | tag for x in worn_rows], [x | tag for x in rows]


if __name__ == "__main__":
    cat = vimu.catalog()
    cat = cat[cat.task.eq("sway")]
    split = splits.people()
    with ProcessPoolExecutor(26) as pool:
        parts = list(pool.map(one, cat.to_dict("records"), chunksize=2))
    worn = pd.DataFrame([x for a, _ in parts for x in a])
    table = pd.DataFrame([x for _, b in parts for x in b])
    group = dict(zip(vimu.NAMES, vimu.GROUP))
    for t in (worn, table):
        t["group"] = t.site.map(group)
        t["role"] = t.subject.map(lambda s: splits.role(s, split))
    worn.to_pickle(vimu.PRIVATE / "15a_worn.pkl")
    table.to_pickle(vimu.PRIVATE / "15a_sources.pkl")
    pd.set_option("display.width", 250)
    ev = worn[worn.role.ne("development")]
    cols = ["edge_power_share", "rms_whole", "rms_quiet", "gravity_share_0.1-0.5", "gravity_share_0.5-1", "gravity_share_1-2",
            "translation_share_1-2", "rms_quiet_0.1-0.5", "rms_quiet_0.5-1", "rms_quiet_1-2", "rms_quiet_2-3", "rms_quiet_3-6"]
    s = vimu.by_person(ev, cols, ["site"]).set_index("site").reindex(vimu.NAMES)
    s.round(4).to_csv(OUT / "a_worn_composition_by_site.csv")
    print("=== worn accelerometer in standing, 35 evaluation people (m/s^2; shares of 0.1-6 Hz power)")
    print(s.round(3).to_string())
    for role, label in ((["explore", "development"], "explore + development people"), (["confirm"], "confirmation people")):
        sub = table[table.role.isin(role)]
        summary = vimu.by_person(sub, ["r", "r_fixed", "ratio"], ["method", "part", "signal", "band", "group"])
        summary.round(3).to_csv(OUT / f"a_sources_by_group_{'explore' if 'explore' in role else 'confirm'}.csv", index=False)
        order = ["body", "rout", "at10_grav", "at10_full", "lk30_grav", "lk30_full", "lk30_full_2", "lk30_main"]
        for signal in ("acc", "gyr"):
            for part in ("whole", "quiet"):
                t = summary[summary.signal.eq(signal) & summary.part.eq(part)].pivot_table(index=["band", "group"], columns="method", values="r")
                print(f"\n=== {label}: {signal} r, {part} clip")
                print(t[[c for c in order if c in t.columns]].reindex(["full", "0.1-0.5", "0.5-1", "1-2", "2-3"], level=0).round(2).to_string())
        t = summary[summary.signal.eq("acc") & summary.part.eq("quiet") & summary.band.isin(["0.1-0.5", "0.5-1", "1-2", "2-3"])].pivot_table(index=["band", "group"], columns="method", values="ratio")
        print(f"\n=== {label}: acc amplitude ratio, quiet part")
        print(t[[c for c in order if c in t.columns]].round(2).to_string())
