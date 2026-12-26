"""Step H. Aggregate tables of both experiments (no person-level rows): tables/23_rotation_depth/*.csv.

Every value is a median over a person's clips, then a mean over people, with a bootstrap 95% interval over people.
`people` says which participants: all, or the 12 confirmation people (reused in earlier analyses, so not a clean test).
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, accepted  # noqa: E402
import splits  # noqa: E402

TABLES = Path(os.environ["CLAUDE_TRY"]) / "tables/23_rotation_depth"
RNG = np.random.default_rng(20261225)
UPPER = ["forehead", "sternum", "lumbar", "upperarm_L", "upperarm_R", "wrist_L", "wrist_R", "hand_L", "hand_R"]
TRUNK = ["lumbar", "sternum", "forehead"]


def stat(x, name):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return {name: np.nan, name + "_lo": np.nan, name + "_hi": np.nan}
    boot = RNG.choice(x, (4000, len(x))).mean(1)
    return {name: x.mean(), name + "_lo": np.quantile(boot, 0.025), name + "_hi": np.quantile(boot, 0.975)}


def per_person(table, cols, keys, sites):
    """Median over clips per person and site, then mean over the sites: one row per person and key."""
    p = table[table.site.isin(sites)].groupby(keys + ["site", "subject"], observed=True)[cols].median().reset_index()
    return p.groupby(keys + ["subject"], observed=True)[cols].mean().reset_index()


def subsets(table):
    role = {s: splits.role(s) for s in table.subject.unique()}
    yield "all", table
    yield "confirmation", table[table.subject.map(role).eq("confirm")]


def rotation():
    t = pickle.load(open(OUT / "d_rotation.pkl", "rb"))
    rows = []
    cols = ["r_body", "r_single_g1.0", "r_all_g1.0", "r_oracle_single", "r_oracle_all", "views"]
    for people, part in subsets(t[t.stretch.eq("one_plus")]):
        for region in ("patch", "segment"):
            sites = UPPER if region == "patch" else UPPER[:7]
            p = per_person(part[part.kind.eq(region)], cols, ["task", "band"], sites)
            for (task, band), q in p.groupby(["task", "band"]):
                rows.append(dict(people=people, region=region, sites=len(sites), task=task, band=band, n=len(q),
                                 **stat(q.r_body, "body"), **stat(q["r_single_g1.0"], "one_camera"),
                                 **stat(q["r_all_g1.0"], "all_cameras"), **stat(q["r_all_g1.0"] - q.r_body, "gain_all"),
                                 **stat(q["r_single_g1.0"] - q.r_body, "gain_one"),
                                 oracle_one_camera=q.r_oracle_single.mean(), oracle_all_cameras=q.r_oracle_all.mean(),
                                 cameras=q.views.mean()))
    pd.DataFrame(rows).round(3).to_csv(TABLES / "rotation_three_axis.csv", index=False)
    rows = []
    one = t[t.stretch.eq("one_plus")]
    comp = ["comp_r_image", "comp_r_body", "comp_ratio_image", "r_body", "r_single_g1.0", "r_all_g1.0", "r_oracle_all", "views"]
    p = one.groupby(["task", "band", "kind", "site", "subject"], observed=True)[comp].median().reset_index()
    for (task, band, region, site), q in p.groupby(["task", "band", "kind", "site"]):
        rows.append(dict(task=task, band=band, region=region, site=site, n=len(q), **stat(q.comp_r_image, "image"),
                         **stat(q.comp_r_body, "body"), **stat(q.comp_r_image - q.comp_r_body, "gain"),
                         amplitude_image_over_worn=q.comp_ratio_image.mean(), three_axis_body=q.r_body.mean(),
                         three_axis_one_camera=q["r_single_g1.0"].mean(), three_axis_all_cameras=q["r_all_g1.0"].mean(),
                         three_axis_oracle_all=q.r_oracle_all.mean(), cameras=q.views.mean()))
    pd.DataFrame(rows).round(3).to_csv(TABLES / "rotation_viewing_axis_by_site.csv", index=False)
    per = t[t.stretch.eq("per_view") & t.band.eq("high")]
    p = per.groupby(["task", "kind", "group", "camera", "site", "subject"], observed=True)[
        ["comp_r_image", "comp_r_body", "px_per_m"]].median().reset_index()
    p = p.groupby(["task", "kind", "group", "camera", "subject"], observed=True)[["comp_r_image", "comp_r_body", "px_per_m"]].mean().reset_index()
    g = p.groupby(["task", "kind", "group", "camera"], observed=True)
    out = g[["comp_r_image", "comp_r_body", "px_per_m"]].mean().assign(n=g.size()).reset_index()
    out[out.n >= 8].rename(columns={"kind": "region"}).round(3).to_csv(TABLES / "rotation_viewing_axis_by_camera.csv", index=False)
    aff = one[one.kind.eq("segment") & one.site.isin(["sternum", "lumbar"]) & one.r_affine.notna()]
    cols = ["r_body", "r_single_g1.0", "r_affine", "comp_r_image_a", "comp_r_body_a", "comp_r_image_b", "comp_r_body_b",
            "comp_ratio_image_a", "comp_ratio_image_b", "slant"]
    p = aff.groupby(["task", "band", "site", "subject"], observed=True)[cols].median().reset_index()
    g = p.groupby(["task", "band", "site"])
    g[cols].mean().assign(n=g.size()).reset_index().round(3).to_csv(TABLES / "rotation_out_of_plane_one_camera.csv", index=False)


def depth():
    t = pickle.load(open(OUT / "e_depth.pkl", "rb"))
    site = t[t.kind.isin(["patch", "segment"])]
    cov = site[site.kind.eq("patch")].drop_duplicates(["clip_id", "site"])
    s = site[site.seconds > 0]
    seconds = s[s.band.eq("mid") & s.kind.eq("patch") & s.site.eq("sternum")].groupby("subject").seconds.sum()
    pd.DataFrame([dict(clips_scorable=cov.clip_id.nunique(), clips_two_cameras=cov[cov.seconds > 0].clip_id.nunique(),
                       people_scorable=cov.subject.nunique(), people_two_cameras=cov[cov.seconds > 0].subject.nunique(),
                       share_of_trunk_samples_two_cameras=cov.groupby("subject").covered_share.mean().mean(),
                       covered_seconds_per_person_median=seconds.median(), people_with_30_s=int((seconds >= 30).sum()),
                       cameras_on_stretch=s.views.mean(), weakest_direction_eigenvalue=s.eig.median())]
                 ).round(3).to_csv(TABLES / "depth_coverage.csv", index=False)
    rows, rows3 = [], []
    for people, part in subsets(s):
        for region in ("patch", "segment"):
            for band in ("mid", "high"):
                sub = part[part.kind.eq(region) & part.band.eq(band)]
                for axis in ("walk", "lat", "vert"):
                    cols = [f"r_{axis}_{m}" for m in ("multi", "single", "body")] + [f"ratio_{axis}_{m}" for m in ("multi", "single", "body")]
                    for label, sites in (("trunk mean", TRUNK), ("lumbar", ["lumbar"]), ("sternum", ["sternum"]), ("forehead", ["forehead"])):
                        if people != "all" and label != "trunk mean":
                            continue
                        q = per_person(sub, cols, [], sites)
                        rows.append(dict(people=people, region=region, band=band, axis=axis, site=label, n=len(q),
                                         **stat(q[f"r_{axis}_multi"], "two_cameras"), **stat(q[f"r_{axis}_single"], "one_camera"),
                                         **stat(q[f"r_{axis}_body"], "body"),
                                         **stat(q[f"r_{axis}_multi"] - q[f"r_{axis}_body"], "gain_over_body"),
                                         amplitude_two_cameras=q[f"ratio_{axis}_multi"].mean(),
                                         amplitude_body=q[f"ratio_{axis}_body"].mean()))
                q = per_person(sub, ["r_h13b_multi", "r_h13b_single", "r_h13b_body"], [], TRUNK)
                rows.append(dict(people=people, region=region, band=band, axis="horizontal pair, heading fitted on the other half",
                                 site="trunk mean", n=len(q), **stat(q.r_h13b_multi, "two_cameras"),
                                 **stat(q.r_h13b_single, "one_camera"), **stat(q.r_h13b_body, "body"),
                                 **stat(q.r_h13b_multi - q.r_h13b_body, "gain_over_body")))
            for band in ("mid", "high", "full"):
                sub = part[part.kind.eq(region) & part.band.eq(band)]
                acc = [c for c in sub.columns if c.startswith("acc3_")]
                q = per_person(sub, acc, [], TRUNK)
                rows3.append(dict(people=people, region=region, band=band, n=len(q), **stat(q.acc3_body, "body"),
                                  **stat(q.acc3_single, "one_camera"), **stat(q.acc3_multi, "two_cameras"),
                                  **stat(q["acc3_multi_x0.5"], "two_cameras_half_weight"), **stat(q.acc3_oracle, "worn_depth_oracle"),
                                  **stat(q.acc3_multi - q.acc3_single, "two_minus_one"),
                                  **stat(q["acc3_multi_x0.5"] - q.acc3_single, "half_weight_minus_one"),
                                  **stat(q.acc3_oracle - q.acc3_single, "oracle_minus_one"),
                                  body_depth_zeroed=q["acc3_shrink0.0"].mean(), body_depth_quarter=q["acc3_shrink0.25"].mean()))
    pd.DataFrame(rows).round(3).to_csv(TABLES / "depth_by_axis.csv", index=False)
    pd.DataFrame(rows3).round(3).to_csv(TABLES / "depth_three_axis_accelerometer.csv", index=False)
    g = pickle.load(open(OUT / "g_gains.pkl", "rb"))
    rows = []
    for band, part in g.groupby("band"):
        q = part.groupby("subject").median(numeric_only=True)
        for method in ("multi", "body"):
            for target in ("walk", "lat", "vert"):
                rows.append(dict(band=band, estimate={"multi": "two_cameras", "body": "body"}[method], axis=target, n=len(q),
                                 **{f"gain_on_worn_{src}": q[f"{method}_{target}_from_{src}"].mean() for src in ("walk", "lat", "vert")},
                                 **{f"quadrature_gain_on_worn_{src}": q[f"{method}_{target}_from_{src}_q"].mean() for src in ("walk", "lat", "vert")},
                                 **stat(q[f"{method}_{target}_from_{target}"], "own_axis_gain"),
                                 **stat(q[f"{method}_{target}_r"], "r"), **stat(q[f"{method}_{target}_partial_r"], "partial_r")))
    pd.DataFrame(rows).round(3).to_csv(TABLES / "depth_gain_matrix.csv", index=False)
    i = pickle.load(open(OUT / "g_information.pkl", "rb"))
    rows = []
    names = ["one", "one+phase", "other", "two", "two+phase", "multi", "body"]
    for band, part in i.groupby("band"):
        q = part.groupby("subject").median(numeric_only=True)
        for target in ("walk", "lat", "vert"):
            rows.append(dict(band=band, axis=target, n=len(q), **{name: q[f"{target}_{name}"].mean() for name in names},
                             **stat(q[f"{target}_two"] - q[f"{target}_one+phase"], "two_minus_one_phase"),
                             **stat(q[f"{target}_two+phase"] - q[f"{target}_one+phase"], "two_phase_minus_one_phase"),
                             **stat(q[f"{target}_multi"] - q[f"{target}_one+phase"], "geometric_minus_one_phase")))
    pd.DataFrame(rows).round(3).to_csv(TABLES / "depth_leave_one_clip_out_regression.csv", index=False)


def clocks():
    s = pd.read_csv(OUT / "sync_cameras.csv")
    kept = accepted(s)
    v = pd.read_csv(OUT / "sync_validation.csv")
    rule = (v.wide_peak >= 0.3) & ((v.margin >= 0.15) | (v.task.eq("walk") & (v.margin >= 0.05))) & (v.wide_lag_s.abs() <= 2.2)
    rows = []
    for task, part in s.groupby("task"):
        vt = v[v.task.eq(task)]
        rows.append(dict(task=task, cameras_with_study_offset=int(part.source.eq("refined").sum()),
                         cameras_without=int(part.source.eq("blind").sum()),
                         kept_with_study_offset=int(kept[kept.task.eq(task)].source.eq("refined").sum()),
                         kept_without=int(kept[kept.task.eq(task)].source.eq("blind").sum()),
                         blind_test_cameras=len(vt), blind_within_50ms=float(vt.ok.mean()),
                         blind_test_kept_by_rule=int(rule[vt.index].sum()), kept_within_50ms=float(vt.ok[rule[vt.index]].mean())))
    pd.DataFrame(rows).round(3).to_csv(TABLES / "camera_clocks.csv", index=False)


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    rotation()
    depth()
    clocks()
    for path in sorted(TABLES.glob("*.csv")):
        print(path.name, len(pd.read_csv(path)), "rows")
