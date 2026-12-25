"""17a. Failure atlas: every task x site x signal, with the measured quantities that explain a weak cell.

For each cell (explore people; scores with the recording's clock offset removed):
  r_body, r_new            waveform agreement of the body model and of the second-round signal, 0.1-6 Hz
  r_slow / r_mid / r_high  the new signal by band (0.1-1, 1-3, 3-6 Hz)
  ratio_body               body-model amplitude over worn amplitude
  frame_gap                r after per-clip axis alignment minus r with no fitting, body model (axis mismatch)
  worn_rms                 size of the worn signal, 0.1-6 Hz (m/s^2 or rad/s)
  fast_share               share of the worn signal's power at 3-6 Hz
  impulsiveness            kurtosis of the worn signal's magnitude (3 for a Gaussian signal; impacts raise it)
  track_support            share of frames in which the 30 Hz tracker holds at least 4 points on the site's patch
  best_axis, axis_gain     accelerometer only: the translation component whose replacement by the worn one raises r most
                           (vertical, lateral, depth; experiment 14a) and by how much
A cell is then labelled with the mechanisms its numbers meet (rules at the bottom of this file; not fitted).
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

import splits
import tracks
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/17_task_atlas"
NEW = sys.argv[1] if len(sys.argv) > 1 else "v4a_hyb5"


def worn_stats(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    rows = []
    view = tracks.views(row["clip_id"], main_only=True)
    lk = tracks.load_lk(f"{row['clip_id']}__{view.camera.iloc[0]}") if len(view) else None
    support = np.isfinite(lk["step"]).all(2).mean(0) if lk is not None else np.full(15, np.nan)
    for i, name in enumerate(vimu.NAMES):
        for signal in ("acc", "gyr"):
            x = clip[f"real_{signal}"][i].astype(float)
            ok = clip["real_valid"][i] & np.isfinite(x).all(1)
            sl = vimu.longest(ok)
            if sl.stop - sl.start < 2.5 * fs:
                continue
            full, high = vimu.band(x[sl], fs, 0.1, 6), vimu.band(x[sl], fs, 3, 6)
            rows.append(dict(site=name, signal=signal, worn_rms=float(np.sqrt((full ** 2).sum(1).mean())),
                             fast_share=float((high ** 2).sum() / max((full ** 2).sum(), 1e-30)),
                             impulsiveness=float(kurtosis(np.linalg.norm(full, axis=1), fisher=False)), track_support=float(support[i])))
    return [r | dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"]) for r in rows]


if __name__ == "__main__":
    import score
    assert score.SYNC, "run with CLAUDE_TRY_SYNC=1"
    people = splits.people()["explore"]
    cat = vimu.catalog()
    cat = cat[cat.subject.isin(people)]
    with ProcessPoolExecutor(12) as pool:
        worn = pd.DataFrame([r for part in pool.map(worn_stats, cat.to_dict("records"), chunksize=8) for r in part])
    keys = ["task", "site", "signal"]
    atlas = vimu.by_person(worn, ["worn_rms", "fast_share", "impulsiveness", "track_support"], keys).drop(columns="people")
    body, new = score.score("body", ("explore",)), score.score(NEW, ("explore",))
    b = vimu.by_person(body[body.band.eq("full")], ["r", "r_fixed", "ratio"], keys).rename(columns=dict(r="r_body", ratio="ratio_body"))
    b["frame_gap"] = b.r_body - b.r_fixed
    atlas = atlas.merge(b[keys + ["r_body", "ratio_body", "frame_gap"]], on=keys)
    for band, label in (("full", "r_new"), ("slow", "r_slow"), ("mid", "r_mid"), ("high", "r_high")):
        n = vimu.by_person(new[new.band.eq(band)], ["r"], keys).rename(columns=dict(r=label))
        atlas = atlas.merge(n[keys + [label]], on=keys, how="left")
    oracle = pd.read_pickle(vimu.PRIVATE / "14a_axis_oracle.pkl")
    oracle = oracle[oracle.band.eq("full") & oracle.oracle.isin(["video", "vertical", "lateral", "depth"])]
    o = vimu.by_person(oracle, ["r"], ["task", "site", "oracle"]).pivot_table(index=["task", "site"], columns="oracle", values="r")
    gain = o[["vertical", "lateral", "depth"]].sub(o["video"], axis=0)
    axis = pd.DataFrame(dict(best_axis=gain.idxmax(axis=1), axis_gain=gain.max(axis=1))).reset_index().assign(signal="acc")
    atlas = atlas.merge(axis, on=keys, how="left")
    atlas["group"] = atlas.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
    # mechanisms: thresholds are plain cut-offs on the measured quantities above, set before looking at the labels they give
    floor = dict(acc=0.10, gyr=0.03)                      # worn signal smaller than this: below what video resolves
    labels = []
    for r in atlas.itertuples():
        found = []
        if r.worn_rms < floor[r.signal]:
            found.append("signal below the measurement floor")
        if r.signal == "acc" and r.best_axis == "depth" and r.axis_gain > 0.15:
            found.append("motion along the camera's viewing direction")
        if r.signal == "acc" and r.ratio_body > 1.5:
            found.append("noise in translation (amplitude too large)")
        if r.impulsiveness > 6 and r.fast_share > 0.15:
            found.append("sparse fast events (impacts, or settling movements in standing)")
        if r.frame_gap > 0.15:
            found.append("sensor axes differ from the nominal placement")
        if r.track_support < 0.5:
            found.append("no stable image track (fast or hidden segment)")
        labels.append("; ".join(found) if found else "none of the listed mechanisms")
    atlas["mechanisms"] = labels
    atlas.round(3).to_csv(OUT / f"a_atlas_{NEW}.csv", index=False)
    pd.set_option("display.width", 280)
    pd.set_option("display.max_colwidth", 110)
    cols = ["task", "site", "r_body", "r_new", "r_slow", "r_mid", "r_high", "ratio_body", "worn_rms", "fast_share", "impulsiveness", "track_support", "mechanisms"]
    for signal in ("acc", "gyr"):
        print(f"=== {signal}: the 14 weakest cells of the new signal")
        print(atlas[atlas.signal.eq(signal)].sort_values("r_new").head(14)[cols].round(2).to_string(index=False))
    print("=== r of the new signal by task and site group")
    print(atlas.pivot_table(index=["signal", "task"], columns="group", values="r_new").round(2).to_string())
    print("=== how often each mechanism is met among cells with r_new < 0.4")
    weak = atlas[atlas.r_new < 0.4]
    counts = pd.Series([m for cell in weak.mechanisms for m in cell.split("; ")]).value_counts()
    print(counts.to_string(), "\ncells with r_new < 0.4:", len(weak), "of", len(atlas))
