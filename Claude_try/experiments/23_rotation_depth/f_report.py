"""Step F. Summaries of experiments 1 and 2: median within person, mean over people, bootstrap interval over people."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, vimu  # noqa: E402

import splits  # noqa: E402

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 300)
RNG = np.random.default_rng(20261225)
UPPER = ["forehead", "sternum", "lumbar", "upperarm_L", "upperarm_R", "wrist_L", "wrist_R", "hand_L", "hand_R"]


def people(table, values, keys):
    return table.groupby(keys + ["subject"], observed=True)[values].median().reset_index()


def mean_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return (np.nan, np.nan, np.nan, len(x))
    boot = RNG.choice(x, (4000, len(x))).mean(1)
    return (x.mean(), *np.quantile(boot, [0.025, 0.975]), len(x))


def fmt(x):
    m, lo, hi, n = mean_ci(x)
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}] n={n}" if np.isfinite(m) else "n/a"


def site_mean(table, values, keys, sites):
    """Per person: median over clips per site, then mean over the sites; returns one row per person and key."""
    p = people(table[table.site.isin(sites)], values, keys + ["site"])
    return p.groupby(keys + ["subject"], observed=True)[values].mean().reset_index()


def held_out_gain(table, prefix, keys, gains=(0.25, 0.5, 0.75, 1.0)):
    """For each person the gain is the one with the highest mean r among the other people (per key)."""
    cols = [f"{prefix}_g{g}" for g in gains]
    p = people(table, cols, keys + ["site"]).groupby(keys + ["subject"], observed=True)[cols].mean().reset_index()
    out = []
    for key, part in p.groupby(keys, observed=True):
        for s in part.subject:
            others = part[part.subject.ne(s)][cols].mean()
            if not others.notna().all():
                continue
            best = others.idxmax()
            out.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)), subject=s, gain=best.split("_g")[1],
                            r=float(part[part.subject.eq(s)][best].iloc[0])))
    return pd.DataFrame(out)


def rotation(role=None):
    t = pickle.load(open(OUT / "d_rotation.pkl", "rb"))
    t["role"] = t.subject.map({s: splits.role(s) for s in t.subject.unique()})
    if role:
        t = t[t.role.isin(role)]
    print(f"\n================ EXPERIMENT 1: ROTATION ({'all people' if not role else '+'.join(role)}) ================")
    print("clips", t.clip_id.nunique(), "people", t.subject.nunique())
    one = t[t.stretch.eq("one_plus")]
    print("\n-- cameras per region on the scored stretch (mean), by task --")
    print(people(one[one.band.eq("high") & one.kind.eq("patch")], ["views"], ["task"]).groupby("task").views.mean().round(2).to_dict())
    cols = ["r_body", "r_single_g1.0", "r_all_g1.0", "r_oracle_single", "r_oracle_all"]
    for kind in ("patch", "segment"):
        sites = UPPER if kind == "patch" else [s for s in UPPER if not s.startswith("hand")]
        print(f"\n-- PRIMARY: three-axis gyroscope r, head/trunk/arm sites ({len(sites)}), region = {kind} --")
        for band in ("high", "mid", "slow"):
            sub = one[one.kind.eq(kind) & one.band.eq(band)]
            p = site_mean(sub, cols, ["task"], sites)
            for task, part in p.groupby("task"):
                gain = part["r_all_g1.0"] - part.r_body
                gain1 = part["r_single_g1.0"] - part.r_body
                print(f"{band:5s} {task:13s} body {fmt(part.r_body)} | single {fmt(part['r_single_g1.0'])} | all {fmt(part['r_all_g1.0'])}"
                      f" | all-body {fmt(gain)} | single-body {fmt(gain1)} | oracle 1 view {part.r_oracle_single.mean():.2f}"
                      f" all views {part.r_oracle_all.mean():.2f}")
    print("\n-- held-out gain (chosen on the other people), high band, patch, head/trunk/arm --")
    sub = one[one.kind.eq("patch") & one.band.eq("high") & one.site.isin(UPPER)]
    for prefix in ("r_single", "r_all"):
        h = held_out_gain(sub, prefix, ["task"])
        if not len(h):
            continue
        for task, part in h.groupby("task"):
            print(f"{prefix:9s} {task:13s} {fmt(part.r)} gains chosen {part.gain.value_counts().to_dict()}")
    print("\n-- by site group, high band (3-6 Hz), patch | segment: body / single / all / oracle-all --")
    for kind in ("patch", "segment"):
        sub = one[one.kind.eq(kind) & one.band.eq("high")]
        p = people(sub, cols, ["task", "group", "site"]).groupby(["task", "group", "subject"], observed=True)[cols].mean().reset_index()
        print(kind)
        print(p.groupby(["task", "group"], observed=True)[cols].mean().round(2).to_string())
    print("\n-- by site, walking and sit-to-stand, high band, patch --")
    sub = one[one.kind.eq("patch") & one.band.eq("high") & one.task.isin(["walk", "sit_to_stand"])]
    p = people(sub, cols + ["comp_r_image", "comp_r_body", "comp_ratio_image"], ["task", "site"])
    print(p.groupby(["task", "site"], observed=True)[cols + ["comp_r_image", "comp_r_body", "comp_ratio_image"]].mean().round(2).to_string())
    print("\n-- component along the body-model camera's viewing direction (nothing fitted in the scored band) --")
    for kind in ("patch", "segment"):
        sub = one[one.kind.eq(kind)]
        p = people(sub, ["comp_r_image", "comp_r_body", "comp_ratio_image"], ["task", "group", "band", "site"])
        p = p.groupby(["task", "group", "band", "subject"], observed=True)[["comp_r_image", "comp_r_body", "comp_ratio_image"]].mean().reset_index()
        print(kind)
        print(p.groupby(["task", "band", "group"], observed=True)[["comp_r_image", "comp_r_body", "comp_ratio_image"]].mean().round(2)
              .unstack("group").to_string())
    per = t[t.stretch.eq("per_view") & t.band.eq("high") & t.kind.eq("patch") & t.site.isin(UPPER)]
    if len(per):
        print("\n-- component along each camera's own viewing direction, high band, patch, head/trunk/arm sites --")
        p = people(per, ["comp_r_image", "comp_r_body", "comp_ratio_image", "px_per_m"], ["task", "camera", "site"])
        p = p.groupby(["task", "camera", "subject"], observed=True)[["comp_r_image", "comp_r_body", "comp_ratio_image", "px_per_m"]].mean().reset_index()
        g = p.groupby(["task", "camera"], observed=True)
        print(g[["comp_r_image", "comp_r_body", "comp_ratio_image", "px_per_m"]].mean().round(2).assign(people=g.size()).to_string())
    two = t[t.stretch.eq("two_plus")]
    print("\n-- stretches seen by two or more cameras: three-axis r, high band, patch, head/trunk/arm --")
    sub = two[two.kind.eq("patch") & two.band.eq("high")]
    p = site_mean(sub, cols + ["views"], ["task"], UPPER)
    for task, part in p.groupby("task"):
        print(f"{task:13s} views {part.views.mean():.1f} body {fmt(part.r_body)} | single {fmt(part['r_single_g1.0'])} | all {fmt(part['r_all_g1.0'])}"
              f" | all-single {fmt(part['r_all_g1.0'] - part['r_single_g1.0'])} | oracle all {part.r_oracle_all.mean():.2f}")
    return t


def depth(role=None):
    t = pickle.load(open(OUT / "e_depth.pkl", "rb"))
    t["role"] = t.subject.map({s: splits.role(s) for s in t.subject.unique()})
    if role:
        t = t[t.role.isin(role)]
    print(f"\n================ EXPERIMENT 2: DEPTH ({'all people' if not role else '+'.join(role)}) ================")
    site = t[t.kind.isin(["patch", "segment"])]
    cov = site[site.kind.eq("patch")].drop_duplicates(["clip_id", "site"])
    print("clip-sites:", len(cov), "| with a two-camera stretch >= 2.5 s:", int((cov.seconds > 0).sum()),
          "| clips:", cov[cov.seconds > 0].clip_id.nunique(), "of", cov.clip_id.nunique(), "| people:", cov[cov.seconds > 0].subject.nunique())
    print("share of scorable trunk samples seen by two or more cameras (mean over people):",
          round(cov.groupby("subject").covered_share.mean().mean(), 3))
    s = site[site.seconds > 0]
    print("camera sets on covered stretches:", s[s.band.eq("mid") & s.kind.eq("patch")].drop_duplicates("clip_id").cameras.value_counts().head(8).to_dict())
    for kind in ("patch", "segment"):
        print(f"\n-- PRIMARY: trunk acceleration by axis, region = {kind}: multi-view | body model | (single view) --")
        for band in ("mid", "high"):
            sub = s[s.kind.eq(kind) & s.band.eq(band)]
            cols = [f"r_{a}_{m}" for a in ("walk", "lat", "vert") for m in ("multi", "single", "body")] + \
                   [f"ratio_{a}_{m}" for a in ("walk", "lat", "vert") for m in ("multi", "body")] + ["r_h13b_multi", "r_h13b_body"]
            p = site_mean(sub, cols, [], ["lumbar", "sternum", "forehead"])
            print(f"{band}: walking direction  multi {fmt(p.r_walk_multi)} | body {fmt(p.r_walk_body)} | multi-body {fmt(p.r_walk_multi - p.r_walk_body)}"
                  f" | amplitude multi {p.ratio_walk_multi.mean():.2f} body {p.ratio_walk_body.mean():.2f}")
            print(f"{band}: lateral            multi {fmt(p.r_lat_multi)} | single {fmt(p.r_lat_single)} | body {fmt(p.r_lat_body)}"
                  f" | amplitude multi {p.ratio_lat_multi.mean():.2f} body {p.ratio_lat_body.mean():.2f}")
            print(f"{band}: vertical           multi {fmt(p.r_vert_multi)} | single {fmt(p.r_vert_single)} | body {fmt(p.r_vert_body)}"
                  f" | amplitude multi {p.ratio_vert_multi.mean():.2f} body {p.ratio_vert_body.mean():.2f}")
            print(f"{band}: horizontal pair, heading fitted per method on the other half (13b): multi {fmt(p.r_h13b_multi)} | body {fmt(p.r_h13b_body)}")
            q = people(sub, ["r_walk_multi", "r_walk_body", "ratio_walk_multi", "eig", "views"], ["site"])
            print(q.groupby("site")[["r_walk_multi", "r_walk_body", "ratio_walk_multi", "eig", "views"]].mean().round(2).to_string())
    print("\n-- walking-direction error as a share of the worn RMS (1.00 = no better than predicting zero), patch, trunk sites --")
    for band in ("mid", "high"):
        sub = s[s.kind.eq("patch") & s.band.eq(band)].copy()
        cols = []
        for m in ("multi", "body"):
            rho, r = sub[f"ratio_walk_{m}"], sub[f"r_walk_{m}"]
            sub[f"as_is_{m}"] = np.sqrt(1 + rho ** 2 - 2 * rho * r)
            sub[f"k_{m}"] = r / rho                                      # best scale for this stretch (uses worn data)
            per = sub.groupby("subject")[f"k_{m}"].median()
            others = {p: per.drop(p).mean() for p in per.index}          # scale taken from the other people
            k = sub.subject.map(others)
            sub[f"scaled_{m}"] = np.sqrt(1 + (k * rho) ** 2 - 2 * k * rho * r)
            sub[f"scale_{m}"] = k
            cols += [f"as_is_{m}", f"scaled_{m}", f"scale_{m}"]
        p = site_mean(sub, cols, [], ["lumbar", "sternum", "forehead"])
        print(f"{band}: multi as is {fmt(p.as_is_multi)} | multi x {p.scale_multi.mean():.2f} {fmt(p.scaled_multi)}"
              f" | body as is {fmt(p.as_is_body)} | body x {p.scale_body.mean():.2f} {fmt(p.scaled_body)}"
              f" | scaled multi - scaled body {fmt(p.scaled_multi - p.scaled_body)}")
    print("\n-- three-axis accelerometer, study scoring, covered stretches, patch, trunk sites --")
    acc = [c for c in s.columns if c.startswith("acc3_")]
    for band in ("mid", "high", "full"):
        sub = s[s.kind.eq("patch") & s.band.eq(band)]
        p = site_mean(sub, acc, [], ["lumbar", "sternum", "forehead"])
        print(band, " | ".join(f"{c[5:]} {p[c].mean():.2f}" for c in acc),
              f"| multi-single {fmt(p.acc3_multi - p.acc3_single)} | multi-body {fmt(p.acc3_multi - p.acc3_body)}")
    print("\n-- three-axis accelerometer: share of the added walking-direction part chosen on the other people --")
    options = {"0": "acc3_single", "0.25": "acc3_multi_x0.25", "0.5": "acc3_multi_x0.5", "1": "acc3_multi"}
    if all(c in s.columns for c in options.values()):
        for band in ("mid", "high", "full"):
            sub = s[s.kind.eq("patch") & s.band.eq(band)]
            p = site_mean(sub, list(options.values()) + ["acc3_body"], [], ["lumbar", "sternum", "forehead"]).set_index("subject")
            picks, values = [], []
            for person in p.index:
                best = p.drop(person)[list(options.values())].mean().idxmax()
                picks.append([k for k, v in options.items() if v == best][0])
                values.append(p.loc[person, best])
            values = pd.Series(values, index=p.index)
            print(f"{band}: held-out choice {fmt(values)} (chosen {pd.Series(picks).value_counts().to_dict()})"
                  f" | minus single {fmt(values - p.acc3_single)} | minus body {fmt(values - p.acc3_body)}")
    w = t[t.kind.eq("worn")]
    if len(w):
        for band in ("mid", "high"):
            print(f"worn lumbar against worn sternum, walking direction, {band}: {fmt(people(w[w.band.eq(band)], ['r_walk_worn_pair'], []).r_walk_worn_pair)}")
    print("\n-- by camera set, mid band, patch: walking-direction r multi | body, clips, people --")
    sub = s[s.kind.eq("patch") & s.band.eq("mid")]
    g = sub.groupby("cameras").agg(clips=("clip_id", "nunique"), people=("subject", "nunique"), multi=("r_walk_multi", "median"),
                                   body=("r_walk_body", "median"), eig=("eig", "median"), heading_r=("heading_r", "median"))
    print(g[g.clips >= 10].round(2).to_string())
    print("heading: one clip's gyroscope estimate minus the heading used (deg), median abs:",
          round(sub.heading_gyro_clip.abs().median(), 1))
    return t


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    for role in (None, ["explore", "confirm"], ["confirm"]):
        if which in ("both", "rotation"):
            rotation(role)
        if which in ("both", "depth"):
            depth(role)
