"""Export and read back the selected route, then score the final comparisons."""

from fall_labels import recurrent_fallers

import sys, shutil, json, ast
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *
import simulate_track_imu as run  # the extension's run.py, loaded here first: this folder also has a run.py (Stage 1), and Stage 7 would otherwise pick that one up

assert Path(run.__file__).parent == EXT
from scipy.spatial.transform import Rotation
from sklearn.metrics import roc_auc_score
import h5py


def module(label, path):
    spec = spec_from_file_location(label, path)
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fusion = module("fusion", STAGE_CODE[7] / "fuse_body_and_tracks.py")
gate = module("gate", STAGE_CODE[7] / "gate.py")
stage4 = module("stage4", STAGE_CODE[4] / "evaluate_standing_features.py")
DIR = STAGES[10]
FILES = ("Accelerometer", "Gyroscope", "Orientation", "Angles")


def export(row, trial):
    p = DIR / "virtual_imu" / (row["clip_id"] + ".h5")
    p.parent.mkdir(exist_ok=True)
    temp = p.with_suffix(".partial.h5")
    shutil.copyfile(row["simulated_imu"], temp)
    with h5py.File(temp, "r+") as f:
        group = f["Native"]
        idx = np.searchsorted(group["Time"][:], trial["time_us"])
        np.testing.assert_array_equal(group["Time"][idx], trial["time_us"])
        group["valid"][idx] = trial["valid"]
        f.attrs["method1_route"] = "stage2_lk" if row["task"] == "sway" else "stage9_lk"
        for s, data in trial["sensors"].items():
            sg = group["Sensors"][s]
            for k in FILES:
                sg[k][idx] = data["values"][k]
            sg["valid"][idx] = data["valid"]
    temp.replace(p)
    loaded = load_paired_clip(row, p)
    np.testing.assert_array_equal(loaded["time_us"], trial["time_us"])
    np.testing.assert_array_equal(loaded["valid"], trial["valid"])
    assert set(loaded["sensors"]) == set(PARTS)
    for s, ss in loaded["sensors"].items():
        np.testing.assert_array_equal(ss["valid"], trial["sensors"][s]["valid"])
        for k in FILES:
            np.testing.assert_allclose(
                ss["values"][k], trial["sensors"][s]["values"][k], rtol=1e-6, atol=1e-6
            )
    return loaded


def fine_only(row, base):
    n = base["video_t"]
    t = np.arange(n[0], n[-1] + 1e-7, 1 / 30)
    raw, kin = fusion.body(row)
    views = fusion.observations(row, raw, kin, t)
    # Freeze the body pose and positions after deriving camera geometry. Dynamic inputs are the pixel tracks only.
    for s in PARTS:
        kin[s + "_position"][:] = np.median(kin[s + "_position"], axis=0)
    static = replace(
        base,
        {
            s: standing_values(
                base["sensors"][s]["values"], None, 1, np.diff(n), 1, foot=True
            )
            for s in PARTS
        },
    )
    corr, bones, _, _ = fusion.solve(
        views, kin, t, "lk", row["clip_id"], "fine", fusion.settings()
    )
    return replace(static, fusion.reconstruct(static, kin, t, corr, bones))


def job(row):
    import warnings

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ts = trials(row)
    routes = {"coarse": ts["baseline"], "real": ts["real"]}
    if row["task"] == "sway":
        changes = read(cache(2, row))
        for m in TRACKERS:
            routes["selected_" + m] = replace(ts[m], changes[m])
        routes["chain_lk"] = replace(
            routes["selected_lk"], read(STAGES[3] / "lk" / (row["clip_id"] + ".pkl"))
        )
    else:
        routes.update({"selected_" + m: ts[m] for m in TRACKERS})
    routes["selected_lk"] = export(row, routes["selected_lk"])
    routes["joined"] = replace(ts["baseline"], read(cache(7, row))[0])
    routes["fine_only"] = fine_only(row, ts["baseline"])
    vals = pd.concat([features(row, m, t) for m, t in routes.items()])
    if row["task"] == "sway":
        # The four Stage 4 features on every route (signal_source 'stage4'); the frozen extractor does not have them.
        vals = pd.concat(
            [
                vals,
                *[
                    x
                    for x in (stage4.map_rows(row, m, t) for m, t in routes.items())
                    if len(x)
                ],
            ]
        )
    meta = {k: row[k] for k in CLIP_KEYS}
    scores = signal_scores(
        meta, ts["real"], {m: t for m, t in routes.items() if m != "real"}
    )
    coord = coordination_rows(meta, routes, ts["real"]["valid"], include_timing=True)
    return vals, pd.DataFrame(scores), pd.DataFrame(coord)


def feature_stats(raw, fallers):
    cols = KEYS + ["subject", "cohort", "clip_id"]
    data = raw.pivot(index=cols, columns="method", values="value").reset_index()
    rows = []
    associations = []
    rng = np.random.default_rng(2135)
    for cohort in ["all", "evaluation", "development"]:
        g = data if cohort == "all" else data[data.cohort == cohort]
        for key, rows_clip in g.groupby(KEYS):
            for m in [c for c in raw.method.unique() if c != "real"]:
                # Require paired samples within the same clip before averaging repeats.
                p = (
                    rows_clip.dropna(subset=["real", m])
                    .groupby("subject")[["real", m]]
                    .mean()
                )
                if not len(p):
                    continue
                a, b = p.to_numpy().T
                n = len(a)
                peer = (a.sum() - a) / max(1, n - 1)
                sc = agreement(a, b)
                if n < 3 or min(np.ptp(a), np.ptp(b)) == 0:
                    sc["icc"] = np.nan
                lo = hi = np.nan
                if np.isfinite(sc["icc"]):
                    ix = rng.integers(n, size=(n, 500))
                    boot = gate.icc_cols(a[ix], b[ix])
                    if np.isfinite(boot).any():
                        lo, hi = np.nanquantile(boot, [0.025, 0.975])
                rec = dict(zip(KEYS, key)) | dict(method=m, cohort=cohort)
                rows.append(
                    rec
                    | sc
                    | dict(
                        lower=lo,
                        upper=hi,
                        peer_mae=np.mean(abs(peer - a)) if n > 1 else np.nan,
                    )
                )
                if m == "selected_lk" and cohort == "all":
                    lab = p.index.isin(fallers)
                    if len(set(lab)) == 2:
                        associations.append(
                            rec
                            | dict(
                                n=n,
                                fallers=lab.sum(),
                                real_auc=roc_auc_score(lab, a),
                                video_auc=roc_auc_score(lab, b),
                            )
                        )
    return pd.DataFrame(rows), pd.DataFrame(associations)


def paired_comparisons(raw):
    rng = np.random.default_rng(481)
    rows = []
    for key, g in raw.query("cohort=='evaluation'").groupby(KEYS):
        wide = g.pivot(index=["subject", "clip_id"], columns="method", values="value")
        for m in sorted(set(wide.columns) - {"real", "selected_lk"}):
            p = (
                wide[["real", "selected_lk", m]]
                .dropna()
                .groupby(level="subject")
                .mean()
            )
            if len(p) < 3:
                continue
            a, b, c = p.to_numpy().T
            ix = rng.integers(len(p), size=(len(p), 500))
            selected, other = icc(a, b), icc(a, c)
            delta = gate.icc_cols(a[ix], b[ix]) - gate.icc_cols(a[ix], c[ix])
            if min(np.ptp(a), np.ptp(b), np.ptp(c)) == 0:
                continue
            lo, hi = (
                np.nanquantile(delta, [0.025, 0.975])
                if np.isfinite(delta).any()
                else (np.nan, np.nan)
            )
            rows.append(
                dict(zip(KEYS, key))
                | dict(
                    comparator=m,
                    n=len(p),
                    selected_icc=selected,
                    comparator_icc=other,
                    change=selected - other,
                    lower=lo,
                    upper=hi,
                )
            )
    return pd.DataFrame(rows)


def summary_ci(table, groups, field):
    rng = np.random.default_rng(514)
    out = []
    for key, g in table.groupby(groups):
        v = g.groupby("subject")[field].median().dropna().to_numpy()
        if not len(v):
            continue
        lo, hi = np.quantile(
            np.median(rng.choice(v, (500, len(v))), axis=1), [0.025, 0.975]
        )
        out.append(
            dict(zip(groups, key))
            | dict(n=len(v), median=np.median(v), lower=lo, upper=hi)
        )
    return pd.DataFrame(out)


def main():
    rows = catalog().to_dict("records")
    for i, (row, r) in enumerate(zip(rows, pool_map(job, rows, 8))):
        dump(DIR / "scores" / (row["clip_id"] + ".pkl"), r)
    batch = [read(DIR / "scores" / (r["clip_id"] + ".pkl")) for r in rows]
    raw, sig, coord = [pd.concat(items, ignore_index=True) for items in zip(*batch)]
    raw.to_pickle(DIR / "clip_features.pkl")
    sig.to_pickle(DIR / "signal_clips.pkl")
    # One-camera and multi-camera share the same estimator and method parameters in Stage 7.
    cam = pd.read_pickle(STAGES[7] / "features.pkl")
    raw = pd.concat([raw, cam[cam.method == "single_lk"]])
    atlas = csv(OLD / "feature_agreement.csv").query(
        "cohort=='all' and support=='common' and method=='lk' and atlas_eligible"
    )
    atlas = atlas[pd.to_numeric(atlas.icc, errors="coerce").notna()]
    # The four Stage 4 features are scored as their own group with their own random streams: no number of the
    # atlas features moves, and summary.csv keeps its denominators.
    added = raw[raw.signal_source == "stage4"]
    raw = raw.merge(atlas[KEYS], on=KEYS)

    fallers = recurrent_fallers()
    pd.concat(
        [
            paired_comparisons(raw).assign(feature_set="atlas"),
            paired_comparisons(added).assign(feature_set="stage4"),
        ]
    ).to_csv(DIR / "paired_ablation.csv", index=False)
    f, assoc = feature_stats(raw, fallers)
    f4, assoc4 = feature_stats(added, fallers)
    pd.concat([f.assign(feature_set="atlas"), f4.assign(feature_set="stage4")]).to_csv(
        DIR / "features.csv", index=False
    )
    pd.concat(
        [assoc.assign(feature_set="atlas"), assoc4.assign(feature_set="stage4")]
    ).to_csv(DIR / "exploratory_falls.csv", index=False)
    f.assign(passed=f.icc.ge(0.75)).groupby(
        ["cohort", "task", "condition", "method"]
    ).agg(
        estimable=("icc", "count"),
        passing=("passed", "sum"),
        median_icc=("icc", "median"),
    ).to_csv(DIR / "summary.csv")
    keys = ["task", "condition", "cohort", "method", "sensor", "signal", "band"]
    extra = pd.read_pickle(STAGES[7] / "signals.pkl").query("method=='single_lk'")
    sig = pd.concat([sig, extra])
    summary_ci(sig[sig.band != "size"], keys, "waveform_share").to_csv(
        DIR / "waveform.csv", index=False
    )
    summary_ci(sig[sig.band == "size"], keys, "size_ratio").to_csv(
        DIR / "size.csv", index=False
    )
    idx = CLIP_KEYS + ["sensor", "other"]
    coord = coord.groupby(idx + ["method"], as_index=False).first()
    ref = coord[coord.method == "real"][idx + ["angular_speed_correlation"]].rename(
        columns={"angular_speed_correlation": "worn"}
    )
    c = coord.merge(ref, on=idx)
    c["error"] = (c.angular_speed_correlation - c.worn).abs()
    summary_ci(
        c[c.method != "real"],
        ["task", "condition", "cohort", "method", "sensor", "other"],
        "error",
    ).to_csv(DIR / "coordination.csv", index=False)
    # Archived generative routes used seed averaging and original native masks.
    old = EXT.parents[1] / "Results/VSMP_IMU_and_POSE2IMU/analysis"
    for scope in ["dev", "eval"]:
        generative = pd.read_csv(old / "routes" / scope / "agreement_all_routes.csv")
        generative[
            generative.route.isin(
                ["R0", "A", "A-camera", "B", "B-camera", "B-folds", "P1"]
            )
        ].to_csv(DIR / (scope + "_generative_features.csv"), index=False)
        shutil.copyfile(
            old / "signal_agreement" / (scope + "_by_task.csv"),
            DIR / (scope + "_generative_signals.csv"),
        )
    print(
        f"{len(rows)} native files round-tripped, {len(f)} agreement rows", flush=True
    )


if __name__ == "__main__":
    main()
