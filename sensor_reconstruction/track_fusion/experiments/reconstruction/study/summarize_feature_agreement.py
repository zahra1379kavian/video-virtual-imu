"""Participant-level movement features, coverage, Table 1 and Figure 2."""

from study_paths import REPORT_RESULTS

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd
import reconstruct_virtual_imus as m

METHODS = ["worn", "body", "tracks", "frozen", "tilt", "routed"]
PLOT = ["worn", "body", "tracks", "routed"]
LABEL = {
    "body": "3D body alone",
    "tracks": "AllTracker correcting the body",
    "routed": "Router",
    "frozen": "AllTracker on a fixed body",
    "tilt": "Gravity from tilt",
}
KEY = ["task", "condition", *m.p.FEATURE_KEYS]
PERSON = ["subject", *KEY]
FIG = m.HERE.parent / "figures"
MEASURES = next(
    ast.literal_eval(n.value)
    for n in ast.parse((FIG / "summarize_baseline_experiments.py").read_text()).body
    if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == "MEASURES" for t in n.targets)
)
TASKS = [
    ("walk", "6min"),
    ("turn_360", "1x"),
    ("sit_to_stand", "5x"),
    ("tug", "3m_walkway"),
    ("sway", "eyes_open"),
    ("sway", "eyes_closed"),
]
SEED = 20261210


def icc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return m.p.icc(a, b)


def bootstrap(a, b, idx):
    x, y = a[idx], b[idx]
    n = x.shape[1]
    ca, cb = x.mean(1), y.mean(1)
    between = 2 * ((x + y) / 2).var(axis=1, ddof=1)
    source = n * (ca - cb) ** 2 / 2
    residual = ((x - y) ** 2).sum(1) / 2 - n * (ca - cb) ** 2 / 2
    residual = residual / (n - 1)
    denominator = between + residual + 2 * (source - residual) / n
    valid = (denominator > 1.0e-15) & (np.ptp(x, axis=1) > 0) & (np.ptp(y, axis=1) > 0)
    return np.divide(
        between - residual, denominator, out=np.full(len(idx), np.nan), where=valid
    )


def primary_rows(paired, dims):
    selected = []
    for label, task, cond, feature, side in MEASURES:
        keep = dims[
            (dims.task == task)
            & (dims.condition == cond)
            & (dims.feature == feature)
            & (dims.side == side)
        ]
        if feature in ("gait_speed", "stride_time"):
            keep = keep[keep.measure == "mean"]
        assert len(keep) == 1, (label, keep)
        selected.append(keep.assign(label=label))
    return paired.merge(
        pd.concat(selected, ignore_index=True), on=KEY, validate="many_to_one"
    )


def named_table(people):
    table = []
    for j, (label, *_) in enumerate(MEASURES):
        g = people[people.label == label].dropna(subset=PLOT).sort_values("subject")
        n = len(g)
        if n < 3:
            raise ValueError((label, n))
        a = g.worn.to_numpy(float)
        idx = np.random.default_rng(SEED + j).integers(0, n, (2000, n))
        body = bootstrap(a, g.body.to_numpy(float), idx)
        for method in PLOT[1:]:
            b = g[method].to_numpy(float)
            value = icc(a, b)
            boot = bootstrap(a, b, idx)
            lo, hi = np.nanquantile(boot, [0.025, 0.975])
            dl, dh = np.nanquantile(boot - body, [0.025, 0.975])
            err = np.abs(a - b).mean()
            table.append(
                dict(
                    measure=label,
                    unit=g.unit.iloc[0],
                    people=n,
                    method=LABEL[method],
                    icc=value,
                    icc_lower=lo,
                    icc_upper=hi,
                    icc_minus_body=value - icc(a, g.body),
                    diff_lower=dl,
                    diff_upper=dh,
                    worn_mean=a.mean(),
                    worn_sd=a.std(ddof=1),
                    mean_abs_error=err,
                    relative_abs_error=err / np.mean(np.abs(a))
                    if np.any(a)
                    else np.nan,
                    bootstrap_replicates=np.isfinite(boot).sum(),
                )
            )
    return pd.DataFrame(table)


def plot(table, out):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
        }
    )
    order = [v[0] for v in MEASURES]
    y = np.arange(len(order))[::-1]
    fig, ax = plt.subplots(figsize=(8.1, 6.1), layout="constrained")
    for j, (method, color, marker) in enumerate(
        [
            ("body", "#606060", "o"),
            ("tracks", "#b85516", "s"),
            ("routed", "#155ba0", "D"),
        ]
    ):
        t = table[table.method == LABEL[method]].set_index("measure").loc[order]
        yy = y + (1 - j) * 0.22
        ax.hlines(yy, t.icc_lower, t.icc_upper, color=color, lw=1.25)
        ax.plot(
            t.icc, yy, ls="none", marker=marker, color=color, ms=5, label=LABEL[method]
        )
    lower = min(-0.25, np.floor(table.icc_lower.min() * 4) / 4)
    ax.set_xlim(lower, 1.02)
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.axvline(0, color="#aaaaaa", lw=0.7, zorder=0)
    ax.set_yticks(y, labels=order)
    ax.tick_params(axis="y", length=0)
    for yi, n in zip(y, t.people):
        ax.text(
            1.018,
            yi,
            str(n),
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
        )
    ax.text(
        1.018,
        max(y) + 0.62,
        "n",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        style="italic",
    )
    ax.set_ylim(-0.6, max(y) + 0.95)
    for height in (7.5, 3.5, 2.5, 1.5):
        ax.axhline(height, color="#dedede", lw=0.7, zorder=0)
    ax.set_xlabel(
        "Agreement with the worn IMU, ICC(A,1) with 95% interval", fontsize=13
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.33, -0.12),
        ncol=3,
        frameon=False,
        fontsize=11,
        columnspacing=1.0,
    )
    fig.savefig(
        out / "fig2_named_measures_agreement.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(fig)


def load_clips(catalog, source):
    data, events = [], []
    for r in catalog.itertuples():
        raw, ev = m.p.read(source / "clips" / (r.clip_id + ".pkl"))
        agg = raw.groupby(["method", *m.p.FEATURE_KEYS], as_index=False).agg(
            value=("value", "mean"), note=("notes", "first"), status=("status", "first")
        )
        data.append(
            agg.assign(
                clip_id=r.clip_id,
                subject=r.subject,
                task=r.task,
                condition=r.condition,
                cohort=r.cohort,
            )
        )
        if len(ev):
            events.append(ev)
    return pd.concat(data, ignore_index=True), pd.concat(events, ignore_index=True)


def worn_duration(path):
    with h5py.File(path) as h:
        dt = np.median(np.diff(h["t"][:]))
        valid_samples = int(h["valid"][:].sum()) if "valid" in h else len(h["Time"])
    return valid_samples * dt


def pooled_walking(events, out):
    # Each accepted step, cycle or stride belongs to one continuous video bout.
    rows = []
    for (person, method), g in events.groupby(["subject", "method"]):
        t = g[g.event_table == "temporal"]
        s = g[(g.event_table == "strides") & g.straight.eq(True)]
        for label, _, _, feature, side in MEASURES[:5]:
            if feature == "cadence":
                a = t[t.feature == "step_time"].value.dropna()
                value = 60 / a.mean() if len(a) else np.nan
            elif feature == "gait_speed":
                a = s[s.side == side].speed_m_s.dropna()
                value = a.mean()
            else:
                a = t[(t.feature == "stride_time") & (t.side == side)].value.dropna()
                value = (
                    100 * a.std(ddof=1) / a.mean()
                    if feature == "stride_time_cv"
                    else a.mean()
                )
            rows.append(
                dict(
                    subject=person,
                    method=method,
                    measure=label,
                    events=len(a),
                    value=value,
                )
            )
    pd.DataFrame(rows).to_csv(out / "walking_pooled_events.csv.gz", index=False)


def publish(initial=False):
    source = m.OUT / "recording_windows" if initial else m.OUT
    out = source / "figures" if initial else REPORT_RESULTS
    out.mkdir(exist_ok=True)
    catalog = pd.read_csv(source / "virtual_imu_catalog.csv")
    assert catalog.clip_id.is_unique and (catalog.sensors == 15).all()
    assert set(catalog.clip_id) == set(m.catalog(not initial).clip_id)
    data, events = load_clips(catalog, source)
    data.to_csv(source / "clip_features.csv.gz", index=False)
    events.to_pickle(source / "walking_events.pkl")
    rows = data.query("cohort=='evaluation'").copy()
    cc = catalog[catalog.cohort == "evaluation"]
    subjects = sorted(cc.subject.unique())
    assert len(subjects) == 35 and set(subjects).isdisjoint(
        catalog[catalog.cohort == "development"].subject
    )
    full = pd.read_csv(
        m.OUT / "full_recording_worn_features.csv.gz",
        dtype={k: str for k in m.p.FEATURE_KEYS},
        keep_default_na=False,
    )
    full.worn_full = pd.to_numeric(full.worn_full, errors="coerce")
    definitions = pd.concat([data[KEY], full[KEY]]).drop_duplicates().sort_values(KEY)
    dims = definitions.merge(pd.DataFrame({"subject": subjects}), how="cross")
    raw = rows.pivot(
        index=["clip_id", *PERSON], columns="method", values="value"
    ).reindex(columns=METHODS)
    loose = raw.groupby(PERSON).mean().reset_index()
    comparison = raw.dropna(subset=PLOT).groupby(PERSON)
    common = (
        comparison[PLOT]
        .mean()
        .join(comparison.size().rename("figure_clips"))
        .reset_index()
    )
    # Every paired mean uses identical clips for the two sources, or all plotted methods for Figure 2.
    pyr = raw[["worn", "routed"]].dropna().groupby(PERSON)
    pair = (
        pyr.mean()
        .rename(columns={"worn": "paired_worn", "routed": "paired_routed"})
        .join(pyr.size().rename("paired_clips"))
        .reset_index()
    )
    people = dims.merge(loose, how="left", on=PERSON, validate="one_to_one").merge(
        pair, how="left", on=PERSON, validate="one_to_one"
    )
    people = people.merge(
        full[PERSON + ["worn_full"]], how="left", on=PERSON, validate="one_to_one"
    )
    visits = cc.groupby(["subject", "task", "condition"]).size().rename("clips")
    people = people.join(visits, on=["subject", "task", "condition"])
    people[["clips", "paired_clips"]] = (
        people[["clips", "paired_clips"]].fillna(0).astype(int)
    )
    people["paired_status"] = np.select(
        [
            people.clips.eq(0),
            people.worn.isna() & people.routed.isna(),
            people.worn.isna(),
            people.routed.isna(),
            people.paired_clips.eq(0),
        ],
        [
            "no task video",
            "unavailable in both on these clips",
            "worn feature unavailable on these clips",
            "virtual feature unavailable on these clips",
            "values on different clips",
        ],
        default="paired",
    )
    people.to_csv(out / "participant_features.csv.gz", index=False)
    if not initial:
        from compare_feature_families import publish_families

        publish_families(raw, people, KEY, out)
    grouped = people.groupby(KEY)
    summary = (
        grouped[["worn_full", "worn", "routed", "paired_worn"]]
        .count()
        .rename(
            columns={
                "worn_full": "full_worn_people",
                "worn": "clip_worn_people",
                "routed": "virtual_people",
                "paired_worn": "paired_people",
            }
        )
        .reset_index()
    )
    summary["icc_routed"] = [icc(g.paired_worn, g.paired_routed) for _, g in grouped]
    summary["mae_routed"] = [
        np.abs(g.paired_worn - g.paired_routed).mean() for _, g in grouped
    ]
    summary.to_csv(out / "feature_coverage_and_agreement.csv", index=False)
    from compare_feature_families import is_feature

    motion = (
        summary.feature.map(is_feature)
        & ~summary.feature.str.contains("observed_continuous_standing_duration")
        & summary.feature.ne("sit_to_stand_chair_height")
    )
    features = summary[motion].copy()
    totals = cc.groupby(["task", "condition"]).subject.nunique()
    counts = features.join(totals.rename("recorded_people"), on=["task", "condition"])
    for field in ("full_worn_people", "virtual_people", "paired_people"):
        counts[field + "_any"] = counts[field].gt(0)
        counts[field + "_all35"] = counts[field].eq(len(subjects))
    counts["paired_all_recorded"] = counts.paired_people.eq(counts.recorded_people)
    counts["icc_at_least_10_pairs"] = (
        counts.paired_people.ge(10) & counts.icc_routed.notna()
    )
    cols = [
        "full_worn_people_any",
        "virtual_people_any",
        "paired_people_any",
        "icc_at_least_10_pairs",
        "virtual_people_all35",
        "paired_people_all35",
        "paired_all_recorded",
    ]
    task_counts = (
        counts.groupby(["task", "condition"])[cols]
        .sum()
        .join(totals.rename("recorded_people"))
    )
    task_counts.to_csv(out / "movement_feature_counts_by_task.csv")
    v = (
        pd.DataFrame(
            [(s, *task) for s in subjects for task in TASKS],
            columns=["subject", "task", "condition"],
        )
        .join(visits, on=["subject", "task", "condition"])
        .fillna({"clips": 0})
    )
    v["clips"] = v.clips.astype(int)
    measured = people.groupby(["subject", "task", "condition"])[
        ["worn_full", "routed", "paired_worn"]
    ].count()
    v = v.join(measured, on=["subject", "task", "condition"]).rename(
        columns={
            "worn_full": "full_worn_features",
            "routed": "virtual_features",
            "paired_worn": "paired_features",
        }
    )
    v["sensors_per_clip"] = np.where(v.clips > 0, 15, 0)
    v["video_status"] = np.where(
        v.clips > 0, "reconstructed", "no task video in the recorder inventory"
    )
    reference = (
        full[["subject", "task", "condition", "real_aligned_imu"]]
        .drop_duplicates()
        .rename(columns={"real_aligned_imu": "full_worn_recording"})
    )
    with ThreadPoolExecutor(6) as pool:
        reference["full_worn_valid_seconds"] = list(
            pool.map(worn_duration, reference.full_worn_recording)
        )
    v = v.merge(reference, on=["subject", "task", "condition"], validate="one_to_one")
    durations = (cc.paired_end_s - cc.paired_start_s) * cc.samples / (cc.samples - 1)
    seconds = (
        cc.assign(paired_native_seconds=durations)
        .groupby(["subject", "task", "condition"])
        .paired_native_seconds.sum()
    )
    v = v.join(seconds, on=["subject", "task", "condition"]).fillna(
        {"paired_native_seconds": 0}
    )
    v["fraction_worn_time_reconstructed"] = (
        v.paired_native_seconds / v.full_worn_valid_seconds
    )
    assert len(v) == 210
    v.to_csv(out / "subject_task_coverage.csv", index=False)
    support = people[
        PERSON
        + [
            "worn_full",
            "clips",
            "paired_worn",
            "paired_routed",
            "paired_clips",
            "paired_status",
        ]
    ]
    named = primary_rows(
        support.merge(common, how="left", on=PERSON, validate="one_to_one"), definitions
    )
    named["figure_clips"] = named.figure_clips.fillna(0).astype(int)
    named["figure_status"] = np.where(
        named.figure_clips.gt(0),
        "included",
        np.where(
            named.paired_clips.eq(0),
            named.paired_status,
            "worn and routed values available, no clip shared by all plotted methods",
        ),
    )
    named.to_csv(out / "fig2_participant_values.csv", index=False)
    table = named_table(named)
    named_counts = named.groupby("label").agg(
        full_worn_people=("worn_full", "count"),
        video_people=("clips", lambda g: g.gt(0).sum()),
        worn_router_people=("paired_routed", "count"),
    )
    table = table.join(named_counts, on="measure")
    table.to_csv(out / "table1_named_measures.csv", index=False)
    plot(table, out)
    pooled_walking(events[events.cohort == "evaluation"], out)
    print(
        v.groupby(["task", "condition"])
        .agg(people=("clips", lambda s: (s > 0).sum()), clips=("clips", "sum"))
        .to_string()
    )
    print(
        table[table.method == "Router"][
            ["measure", "people", "icc", "icc_lower", "icc_upper"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", action="store_true")
    publish(parser.parse_args().initial)
