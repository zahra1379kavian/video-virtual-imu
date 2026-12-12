"""Stage 8, part 2: turn the noisy copies into intervals and check them against the worn IMU.

Corrected 8 December 2026. ../method1/stage8 multiplied every interval by one factor fitted on the
development people. The factor came out at 983, because the copies were not centred on the estimate and
because camera noise is not the main error. One multiplier cannot repair that: an interval of zero width
stays zero, and an error that has nothing to do with camera noise (the size error of the route) is not a
multiple of it.

Now the two errors are added, as variances:
    half-width = t x sqrt(camera part + unseen part)
- camera part: mean squared distance of a person's noisy copies from the person's estimate (part 1).
- unseen part: one number per feature. It is what is left of the development people's squared error against
  the worn IMU after their camera part is taken away (never below zero).
- t: Student's t for the number of development people behind the unseen part (5 people: 2.02 for 90 %).
Every person with an estimate gets an interval. Four versions are scored:
  camera_only   the copies alone (what the plan drew first)
  one_factor    the plan's repair, on the centred copies: one multiplier fitted on the development people
  unseen_error  the rule above (main)
  leave_one_out the same rule with the unseen part taken from every other person (what a paired
                calibration group would give; not available without worn IMUs on the cohort)
Check, as in the plan: the worn value inside the 90 % interval for 80-97 % of the evaluation people, and
calibration error below 0.1.

Added 8 December 2026: the four Stage 4 standing features (signal_source 'stage4'; copies from
stage4_features.py) get intervals by the same rule. They are not in the frozen 578-feature atlas, so they
stay out of summary.csv, of the pooled coverage and of the one-factor fit. Their scores are in
stage4_features.csv.
"""

import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *
from scipy.stats import norm, t as student
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location(
    "stage4", STAGE_CODE[4] / "evaluate_standing_features.py"
)
stage4 = module_from_spec(spec)
spec.loader.exec_module(stage4)
DIR = STAGES[8]
LEVELS = (50, 70, 80, 90, 95)
MODES = ("camera_only", "one_factor", "unseen_error", "leave_one_out")
UNIT = ["subject", "cohort", "task", "condition"]


def aggregate():
    rows = []
    inventory = []
    for keys, group in catalog().groupby(UNIT):
        estimates = {}
        for row in group.to_dict("records"):
            names, real, point, draws, imputed, mismatch = read(cache(8, row))
            inventory.append(
                dict(
                    clip_id=row["clip_id"],
                    samples=len(draws),
                    features=len(names),
                    fallback_site_bands=len(imputed),
                    route_rebuild_error=mismatch,
                )
            )
            for i, k in enumerate(names):
                estimates.setdefault(k, []).append(
                    (real.get(k, np.nan), point.get(k, np.nan), draws[:, i])
                )
            if row["task"] == "sway":
                # The four Stage 4 features, measured on the same 200 copies (stage4_features.py).
                names, real, point, draws, _ = read(
                    DIR / "stage4_clips" / (row["clip_id"] + ".pkl")
                )
                assert len(draws) == 200
                for i, k in enumerate(names):
                    estimates.setdefault(k, []).append(
                        (real.get(k, np.nan), point.get(k, np.nan), draws[:, i])
                    )
        meta = dict(zip(UNIT, keys))
        for k, records in estimates.items():
            # The worn value, the estimate and its copies come from the same clips. A clip with an estimate
            # and no worn value is left out when the person has another clip with both (the first version
            # lost the whole person there); a person with no worn value keeps an estimate-only interval.
            estimated = [r for r in records if np.isfinite(r[1])]
            target = [r for r in estimated if np.isfinite(r[0])] or estimated
            item = (
                meta
                | dict(zip(FEATURE_KEYS, k))
                | dict(
                    clips=len(target),
                    clips_with_estimate=len(estimated),
                    real=np.nan,
                    point=np.nan,
                    draws=0,
                    camera_var=np.nan,
                )
            )
            if target:
                point = np.mean([r[1] for r in target])
                d = np.mean([r[2] for r in target], axis=0)
                d = d[np.isfinite(d)]
                item.update(
                    real=np.mean([r[0] for r in target]), point=point, draws=len(d)
                )
                if len(d) >= 20:
                    # Distance from the estimate, not from the copies' own mean: a shift of the copies counts as error.
                    item.update(
                        camera_var=np.mean((d - point) ** 2),
                        copies_shift=np.mean(d) - point,
                    )
            rows.append(item)
    pd.DataFrame(inventory).to_csv(DIR / "coverage.csv", index=False)
    return pd.DataFrame(rows)


def main():
    a = aggregate()
    atlas = csv(OLD / "feature_agreement.csv").query(
        "cohort=='all' and support=='common' and method=='lk' and atlas_eligible"
    )
    atlas = atlas[pd.to_numeric(atlas.icc, errors="coerce").notna()]
    units = catalog()[UNIT].drop_duplicates()
    # Every person gets a row for every atlas feature of the task, and every standing person for the four Stage 4 features.
    four = pd.DataFrame([dict(zip(FEATURE_KEYS, k)) for k in stage4.MAP_KEYS.values()])
    wanted = pd.concat(
        [
            atlas[KEYS],
            units.query("task=='sway'")[["task", "condition"]]
            .drop_duplicates()
            .merge(four, how="cross"),
        ],
        ignore_index=True,
    )
    a = a.merge(
        units.merge(wanted, on=["task", "condition"]),
        on=["subject", "cohort", *KEYS],
        how="outer",
        validate="one_to_one",
    )
    a[["clips", "draws"]] = a[["clips", "draws"]].fillna(0).astype(int)
    a["error"] = a.real - a.point
    added = a.signal_source.eq("stage4")
    a["camera"] = a.camera_var.fillna(0.0)
    paired = a.error.notna()
    # Unseen part, main version: the development people only.
    dev = (
        a[paired & (a.cohort == "development")]
        .groupby(KEYS)
        .agg(
            dev_people=("error", "size"),
            dev_mse=("error", lambda e: np.mean(e**2)),
            dev_camera=("camera", "mean"),
        )
        .reset_index()
    )
    dev["unseen_var"] = (dev.dev_mse - dev.dev_camera).clip(lower=0)
    a = a.merge(dev, on=KEYS, how="left")
    a["dev_people"] = a.dev_people.fillna(0).astype(int)
    # Unseen part, leave-one-out version: every other person with a worn value.
    square = (a.error**2).where(paired)
    own = a.camera.where(paired)
    g = a.assign(square=square, own=own).groupby(KEYS)
    count = g.square.transform("count") - paired
    others = (g.square.transform("sum") - square.fillna(0)) / count.where(count > 0)
    a["loo_people"] = count
    a["loo_unseen_var"] = (
        others - (g.own.transform("sum") - own.fillna(0)) / count.where(count > 0)
    ).clip(lower=0)
    # The plan's one factor, fitted on the development people, each person weighing the same.
    z90 = norm.ppf(0.95)
    sd = np.sqrt(a.camera)
    needed = np.divide(
        a.error.abs(), z90 * sd, out=np.full(len(a), np.inf), where=sd.to_numpy() > 0
    )
    needed[a.error.eq(0).to_numpy()] = 0
    fit = a.assign(needed=needed)[
        paired & (a.cohort == "development") & a.camera_var.notna() & ~added
    ]
    weights = 1 / fit.groupby("subject").subject.transform("size")
    order = np.argsort(fit.needed.to_numpy())
    share = (weights.iloc[order].cumsum() / weights.sum()).to_numpy()
    factor = float(max(1.0, fit.needed.iloc[order[np.searchsorted(share, 0.9)]]))
    finite = bool(np.isfinite(factor))
    if not finite:
        factor = float(max(1.0, fit.needed[np.isfinite(fit.needed)].max()))

    def half(mode, level):
        p = 0.5 + level / 200
        if mode == "camera_only":
            return norm.ppf(p) * sd
        if mode == "one_factor":
            return factor * norm.ppf(p) * sd
        if mode == "unseen_error":
            return pd.Series(
                student.ppf(p, a.dev_people.where(a.dev_people >= 2)), index=a.index
            ) * np.sqrt(a.unseen_var + a.camera)
        return pd.Series(
            student.ppf(p, a.loo_people.where(a.loo_people >= 2)), index=a.index
        ) * np.sqrt(a.loo_unseen_var + a.camera)

    a["status"] = np.select(
        [a.point.isna(), a.dev_people.lt(2), a.real.isna()],
        [
            "no_virtual_point",
            "too_few_development_people",
            "interval_without_worn_reference",
        ],
        default="paired_interval",
    )
    a["camera_part_measured"] = a.camera_var.notna()
    for mode, tag in [
        ("unseen_error", ""),
        ("leave_one_out", "_loo"),
        ("one_factor", "_factor"),
        ("camera_only", "_camera"),
    ]:
        width = half(mode, 90).where(a.point.notna())
        a["lower90" + tag] = a.point - width
        a["upper90" + tag] = a.point + width
    a.drop(columns=["camera"]).to_csv(DIR / "participant_intervals.csv.gz", index=False)
    (DIR / "calibration.json").write_text(
        json.dumps(
            dict(
                main="unseen_error",
                rule="half-width = t x sqrt(unseen part + camera part); unseen part per feature from the development people",
                one_factor=factor,
                one_factor_finite=finite,
                training=sorted(a[a.cohort == "development"].subject.unique()),
                draws=200,
                minimum_valid_draws_for_camera_part=20,
            ),
            indent=2,
        )
        + "\n"
    )
    scores = []
    spread = a[paired].groupby(["cohort", *KEYS]).real.std()
    for cohort in ["development", "evaluation", "all"]:
        inside = paired if cohort == "all" else paired & (a.cohort == cohort)
        for mode in MODES:
            widths = {q: half(mode, q) for q in LEVELS}
            frame = a[inside].assign(
                **{
                    f"hit{q}": (a.error.abs() <= widths[q]).where(widths[q].notna())
                    for q in LEVELS
                },
                half90=widths[90],
            )
            frame = frame[frame.hit90.notna()]
            for key, g in frame.groupby(KEYS):
                hit = np.array([g[f"hit{q}"].astype(float).mean() for q in LEVELS])
                between = (
                    spread.get((cohort, *key), np.nan)
                    if cohort != "all"
                    else a[paired].groupby(KEYS).real.std().get(key, np.nan)
                )
                scores.append(
                    dict(zip(KEYS, key))
                    | dict(
                        cohort=cohort,
                        mode=mode,
                        n=len(g),
                        coverage90=hit[3],
                        calibration_error=np.mean(abs(hit - np.array(LEVELS) / 100)),
                        median_half_width=g.half90.median(),
                        width_over_spread=g.half90.median() / between
                        if between and between > 0
                        else np.nan,
                    )
                )
    out = pd.DataFrame(scores)
    out["passed"] = (
        (out.n >= 3) & out.coverage90.between(0.8, 0.97) & (out.calibration_error < 0.1)
    )
    # 1.645 x the spread between people is the 90 % interval of someone who knows only the group. Wider than that says nothing about the person.
    out["narrower_than_group"] = out.width_over_spread < norm.ppf(0.95)
    out.to_csv(DIR / "calibration_by_feature.csv", index=False)
    out[out.signal_source.eq("stage4")].to_csv(DIR / "stage4_features.csv", index=False)
    scored = out.merge(atlas[KEYS], on=KEYS).query("n>=3")

    def table(frame, by):
        return (
            frame.assign(useful=frame.passed & frame.narrower_than_group)
            .groupby(by)
            .agg(
                features=("passed", "size"),
                passing=("passed", "sum"),
                coverage=("coverage90", "median"),
                calibration_error=("calibration_error", "median"),
                people=("n", "median"),
                width_over_spread=("width_over_spread", "median"),
                narrower_than_group=("narrower_than_group", "sum"),
                passing_and_narrower=("useful", "sum"),
            )
            .reset_index()
        )

    summary = pd.concat(
        [
            table(scored, ["cohort", "mode"]).assign(task="all", condition="all"),
            table(scored, ["cohort", "mode", "task", "condition"]),
        ],
        ignore_index=True,
    )
    # Share of all person-feature pairs inside the 90 % interval, every pair weighing the same.
    pooled = []
    for mode in MODES:
        width = half(mode, 90)
        ok = paired & width.notna() & ~added
        for cohort in ["development", "evaluation"]:
            block = ok & (a.cohort == cohort)
            pooled.append(
                dict(
                    cohort=cohort,
                    mode=mode,
                    pairs=int(block.sum()),
                    pooled_coverage=float((a.error.abs() <= width)[block].mean()),
                )
            )
    summary = summary.merge(pd.DataFrame(pooled), on=["cohort", "mode"], how="left")
    summary.to_csv(DIR / "summary.csv", index=False)
    listed = a.merge(atlas[KEYS], on=KEYS)
    people = (
        listed.assign(
            estimate=listed.point.notna(),
            interval=listed.lower90.notna(),
            paired=listed.lower90.notna() & listed.real.notna(),
        )
        .groupby(["task", "condition", *FEATURE_KEYS])
        .agg(
            people=("subject", "nunique"),
            with_estimate=("estimate", "sum"),
            with_interval=("interval", "sum"),
            with_interval_and_worn_value=("paired", "sum"),
        )
        .groupby(["task", "condition"])
        .median()
    )
    people.to_csv(DIR / "people_with_interval.csv")
    print(
        summary.query("cohort=='evaluation' and task=='all'")
        .round(3)
        .to_string(index=False)
    )
    print(
        summary.query(
            "cohort=='evaluation' and task!='all' and mode in ['unseen_error','leave_one_out']"
        )
        .round(3)
        .to_string(index=False)
    )
    print(people.to_string())
    print("one factor:", round(factor, 2))


if __name__ == "__main__":
    main()
