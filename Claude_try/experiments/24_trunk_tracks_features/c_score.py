"""24c. Main (literature-suggested) features for each signal set of 24a: agreement with worn sensors and frailty.

For every entry of the main list (Claude_try/literature_features/feature_status.py):
  agreement   Spearman correlation between the set's feature and the worn feature over people (mean rank over
              sides and axes, as in the status table)
  icc         ICC(A,1) between the two, mean over the catalogue entries matched by side, axis and measure
  frailty     Spearman correlation with the Clinical Frailty Scale
Rules fixed before scoring (stated to the user on 25 Dec 2026):
  primary     mean agreement over the lumbar-acceleration entries of the moving tasks: chair-rise peak vertical
              velocity, gait acceleration RMS, harmonic ratio, and step regularity, stride regularity and chair-rise
              power where the extractor returns them for every compared set
  pass        candidate minus body model and candidate minus control both have a 95% interval above zero
              (people resampled, 2,000 draws)
  guard       entries where the body model already agrees at 0.9 or more must not drop by more than 0.05
  standing    mean agreement over the 20 standing entries, each tracker option against the body model and the report
Exploratory: every participant has been used before. Only aggregates are written.

Run: ~/fall_project/.venv/bin/python Claude_try/experiments/24_trunk_tracks_features/c_score.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve()
CLAUDE_TRY = HERE.parents[2]
sys.path.insert(0, str(CLAUDE_TRY / "literature_features"))
import feature_status as fs  # noqa: E402

OUT = CLAUDE_TRY / "tables/24_trunk_tracks_features"
SETS = {"worn": fs.SETS["worn"], "body_export": fs.SETS["body_model"], "report": fs.SETS["report_pipeline"]}
SETS |= {name: (fs.PRIVATE / "fall" / name / "local", "virtual_imu") for name in ["t24_body", "t24_ctrl", "t24_cand", "t24_keep", "t24_all"]}
LABEL = {"body_export": "body model (stored)", "report": "report's pipeline", "t24_body": "body model", "t24_ctrl": "control", "t24_cand": "candidate",
         "t24_keep": "variant A", "t24_all": "variant B"}
PRIMARY = [("sit_to_stand", "sit_to_stand_peak_vertical_velocity"), ("walking", "gait_acceleration_rms"), ("walking", "harmonic_ratio"),
           ("walking", "step_regularity"), ("walking", "stride_regularity"), ("sit_to_stand", "sit_to_stand_mean_concentric_power"),
           ("sit_to_stand", "relative_sit_to_stand_mean_concentric_power")]
KEYS = ["feature", "movement_group", "measure", "condition", "channel", "side", "axis"]
DRAWS = 2000


def load(folder):
    values = pd.read_csv(folder / "subject_features.csv", low_memory=False)
    values["subject"] = values.subject.astype(str)
    return pd.read_csv(folder / "feature_catalog.csv"), values.set_index("subject").replace([np.inf, -np.inf], np.nan)


def rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 12:
        return np.nan
    x, y = rankdata(a[ok]), rankdata(b[ok])
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else np.nan


def icc_a1(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 12:
        return np.nan
    x = np.column_stack([a[ok], b[ok]])
    n, k = x.shape
    grand = x.mean()
    msr = k * ((x.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - grand) ** 2).sum() / (k - 1)
    mse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + grand) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def matched_icc(data, name, feature, task):
    cw, vw, mw = data["worn"]
    cs, vs, ms = data[name]
    a = cw[cw.modality.eq(mw) & cw.feature.eq(feature) & cw.movement_group.eq(task)].fillna("")
    b = cs[cs.modality.eq(ms) & cs.feature.eq(feature) & cs.movement_group.eq(task)].fillna("")
    pairs = a.merge(b, on=KEYS, suffixes=("_w", "_s"))
    out = []
    for p in pairs.itertuples():
        if p.feature_id_w in vw.columns and p.feature_id_s in vs.columns:
            both = pd.concat([pd.to_numeric(vw[p.feature_id_w], errors="coerce"), pd.to_numeric(vs[p.feature_id_s], errors="coerce")], axis=1).dropna()
            out.append(icc_a1(both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()))
    return float(np.nanmean(out)) if len(out) and np.isfinite(out).any() else np.nan


def mean_agreement(values, entries, name, idx):
    """Mean over entries of the Spearman agreement between worn and `name`, for people picked by index (may repeat)."""
    out = [rho(values["worn"][e][idx], values[name][e][idx]) for e in entries]
    return float(np.nanmean(out)) if np.isfinite(out).any() else np.nan


def compare(values, entries, a, b, count, rng):
    """Mean agreement of a and of b over entries, and a minus b with a 95% interval over people."""
    usable = [e for e in entries if all(np.isfinite(values[s][e]).sum() >= 12 for s in ("worn", a, b))]
    if not usable:
        return dict(entries=0)
    everyone = np.arange(count)
    mean_a, mean_b = mean_agreement(values, usable, a, everyone), mean_agreement(values, usable, b, everyone)
    boot = []
    for _ in range(DRAWS):
        pick = rng.integers(count, size=count)
        boot.append(mean_agreement(values, usable, a, pick) - mean_agreement(values, usable, b, pick))
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    return dict(entries=len(usable), mean_a=mean_a, mean_b=mean_b, difference=mean_a - mean_b, low=float(lo), high=float(hi))


if __name__ == "__main__":
    data = {}
    for name, (folder, modality) in SETS.items():
        if not (folder / "subject_features.csv").exists():
            print("missing", name, folder)
            continue
        data[name] = (*load(folder), modality)
    names = [n for n in data if n != "worn"]
    clinical = pd.read_csv(fs.CLINICAL, low_memory=False)
    clinical["value"] = pd.to_numeric(clinical.value, errors="coerce")
    clinical = clinical.pivot_table(index="subject", columns="feature", values="value")
    clinical.index = clinical.index.astype(str)
    cfs = clinical["Clinical Frailty Scale score"]
    people = sorted(set(data["worn"][1].index) & set(cfs.index))
    scale = cfs.reindex(people).to_numpy(float)
    values = {n: {} for n in data}                                           # values[set][(task, feature)] = array over people
    rows = []
    for task, entries in fs.MAIN.items():
        for feature, _ in entries:
            entry = (task, feature)
            for n in data:
                m = fs.measure(data[n][0], data[n][1], data[n][2], feature, task)
                values[n][entry] = (m if m is not None else pd.Series(dtype=float)).reindex(people).to_numpy(float)
            w = values["worn"][entry]
            row = dict(task=task, feature=feature, people_worn=int(np.isfinite(w).sum()), frailty_worn=rho(w, scale))
            for n in names:
                x = values[n][entry]
                row["people_" + n] = int((np.isfinite(x) & np.isfinite(w)).sum())
                row["agreement_" + n] = rho(w, x)
                row["icc_" + n] = matched_icc(data, n, feature, task)
                row["frailty_" + n] = rho(x, scale)
            rows.append(row)
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.round(3).to_csv(OUT / "main_features_by_set.csv", index=False)
    pd.set_option("display.width", 260, "display.max_rows", 300, "display.max_columns", 60)
    show = [n for n in ["t24_body", "t24_ctrl", "t24_cand", "t24_keep", "t24_all", "report"] if n in data]
    print("\n=== agreement with worn sensors (Spearman over people); people with a value in brackets for the body model")
    view = table[["task", "feature", "people_worn", "frailty_worn"] + ["agreement_" + n for n in show] + ["people_t24_body", "people_t24_cand"]]
    print(view.rename(columns=lambda c: c.replace("agreement_", "")).round(2).to_string(index=False))
    print("\n=== ICC(A,1) with worn sensors")
    print(table[["task", "feature"] + ["icc_" + n for n in show]].rename(columns=lambda c: c.replace("icc_", "")).round(2).to_string(index=False))
    print("\n=== relation to the Clinical Frailty Scale")
    print(table[["task", "feature", "frailty_worn"] + ["frailty_" + n for n in show]].rename(columns=lambda c: c.replace("frailty_", "")).round(2).to_string(index=False))

    if "body_export" in data and "t24_body" in data:                          # the baseline written here must equal the stored one
        d = (table.agreement_t24_body - table.agreement_body_export).abs()
        print(f"\nsanity: body model rewritten here against the stored body-model features: largest change in agreement {d.max():.3f}, entries compared {d.notna().sum()}")

    rng = np.random.default_rng(20261225)
    out = []
    moving_all = [(t, f) for t, e in fs.MAIN.items() if not t.startswith("sway") for f, _ in e]
    standing = [(t, f) for t, e in fs.MAIN.items() if t.startswith("sway") for f, _ in e]
    high = [e for e in moving_all if (table[(table.task.eq(e[0])) & (table.feature.eq(e[1]))].agreement_t24_body >= 0.9).any()]
    plans = [("primary (lumbar acceleration, moving tasks)", PRIMARY, [("t24_cand", "t24_body"), ("t24_cand", "t24_ctrl"), ("t24_ctrl", "t24_body"),
                                                                       ("t24_keep", "t24_body"), ("t24_all", "t24_body"), ("t24_all", "t24_cand")]),
             ("guard (body model at 0.9 or more)", high, [("t24_cand", "t24_body"), ("t24_keep", "t24_body"), ("t24_all", "t24_body")]),
             ("all moving-task entries", moving_all, [("t24_cand", "t24_body"), ("t24_keep", "t24_body"), ("t24_all", "t24_body")]),
             ("standing, 20 entries", standing, [("t24_cand", "t24_body"), ("t24_all", "t24_body"), ("t24_keep", "t24_body"), ("report", "t24_body"),
                                                 ("t24_cand", "report"), ("t24_all", "report"), ("t24_keep", "report"), ("t24_all", "t24_keep"), ("t24_cand", "t24_all")])]
    for title, entries, pairs in plans:
        for a, b in pairs:
            if a in data and b in data:
                out.append(dict(outcome=title, a=LABEL[a], b=LABEL[b]) | compare(values, entries, a, b, len(people), rng))
    summary = pd.DataFrame(out)
    summary.round(3).to_csv(OUT / "outcomes.csv", index=False)
    print("\n=== outcomes: mean agreement of a and b, a minus b with a 95% interval over people")
    print(summary.round(3).to_string(index=False))
    per = []
    for entry in PRIMARY + [("walking", "stride_time_sd"), ("walking", "step_time_sd"), ("walking", "gait_speed"), ("tug", "tug_chair_rise_duration"), ("sit_to_stand", "rising_duration")]:
        for a, b in [("t24_cand", "t24_body"), ("t24_cand", "t24_ctrl")]:
            if a in data and b in data:
                r = compare(values, [entry], a, b, len(people), rng)
                if r.get("entries"):
                    per.append(dict(task=entry[0], feature=entry[1], a=LABEL[a], b=LABEL[b]) | {k: v for k, v in r.items() if k != "entries"})
    per = pd.DataFrame(per)
    per.round(3).to_csv(OUT / "primary_by_feature.csv", index=False)
    print("\n=== single entries: candidate against body model and control")
    print(per.round(3).to_string(index=False))
