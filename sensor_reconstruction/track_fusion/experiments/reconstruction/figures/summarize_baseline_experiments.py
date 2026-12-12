"""Paper figures drawn from the stored results of the routed model (stage11/four_sized_sensor).

Nothing is re-estimated here except bootstrap intervals. Every agreement value is computed with the
pipeline's own `icc`, on the people and clips that all compared methods share (the rule of
stage11/experiment.py `feature_table`), and is checked against stage11/four_sized_sensor/features_by_method.csv.

Run from method1_fixed/ (about 2 minutes; the waveform figure reads the worn and virtual IMU files):

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ../../../../.venv/bin/python -B main_figures/summarize_baseline_experiments.py

    ... summarize_baseline_experiments.py measures families ranked router scatter waveforms copies     (any subset)

People: the 34 evaluation people only. Features: only those with at least MIN_PEOPLE paired people.
"""

from study_paths import FIGURE_OUTPUT

from study_paths import FIGURE_OUTPUT

from study_paths import FUSION_CACHE

import sys, shutil, warnings
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[2]  # reconstruct_sensors_by_camera
WANT = [a for a in sys.argv[1:] if not a.startswith("-")] or [
    "measures",
    "families",
    "ranked",
    "router",
    "scatter",
    "waveforms",
    "copies",
]
sys.argv = [
    "experiment.py",
    "--four",
    "--sized",
    "--sensor",
]  # the recommended design, as its own run was called
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
_spec = spec_from_file_location("experiment", ROOT / "expected_loss/evaluate_router.py")
ex = module_from_spec(_spec)
_spec.loader.exec_module(ex)

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
from feature_families import PLOT_STYLE, icc_columns, plot_family_agreement

DESIGN = ex.DIR
KEYS, FEATURE_KEYS = ex.KEYS, ex.FEATURE_KEYS
SUPP = HERE / "supplement"
MIN_PEOPLE = 10
DRAWS = 2000
SEED = 20261210

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BODY, ROUTER, TRACKS, TILT = (
    "#8c8c8c",
    "#257de0",
    "#f47230",
    "#00b894",
)  # validated: dataviz validate_palette, light, all pairs
plt.rcParams.update(PLOT_STYLE)
TASKS = [
    ("walk", "6min", "Walking"),
    ("turn_360", "1x", "360° turn"),
    ("sit_to_stand", "5x", "Chair rise"),
    ("tug", "3m_walkway", "Timed Up and Go"),
    ("sway", "eyes_open", "Standing, eyes open"),
    ("sway", "eyes_closed", "Standing, eyes closed"),
]
METHODS = [
    "baseline",
    "fine_lk",
    "join_lk",
    "exported",
    "routed",
]  # the common support of the report tables
NAMES = {
    "baseline": "3D body alone",
    "fine_lk": "Tracks correcting the body, alone",
    "tracks_frozen": "Tracks on a fixed body, alone",
    "join_lk": "Noise-weighted combination",
    "exported": "Per-task selection",
    "routed": "Router",
}


def save(fig, name, folder=HERE):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}")
    plt.close(fig)
    print("saved", (folder / name), flush=True)


def clip_values():
    """Per-clip feature values of the worn sensor and of every method (evaluation people)."""
    raw = ex.gate.clip_features()
    routed = pd.read_pickle(DESIGN / "features.pkl")
    raw = pd.concat(
        [
            raw,
            routed.merge(raw[KEYS].drop_duplicates(), on=KEYS, validate="many_to_one"),
        ],
        ignore_index=True,
    )
    return raw[raw.cohort == "evaluation"]


def people_table(raw, task, cond, methods=METHODS):
    """One row per person and feature: the mean over the clips that have the worn value and every method."""
    g = raw[(raw.task == task) & (raw.condition == cond)]
    wide = g.pivot(
        index=["subject", "clip_id", *FEATURE_KEYS], columns="method", values="value"
    ).rename(columns={"standing_cal" if task == "sway" else "lk": "exported"})
    return (
        wide.reindex(columns=["real", *methods])
        .dropna()
        .reset_index()
        .groupby(["subject", *FEATURE_KEYS])[["real", *methods]]
        .mean()
        .reset_index()
    )


def icc_one(a, b):
    """The pipeline's ICC(A,1), with its two rules: fewer than 3 people or no spread in one rater is not estimable."""
    if len(a) < 3 or min(np.ptp(a), np.ptp(b)) == 0:
        return np.nan
    return ex.icc(a, b)


def feature_types():
    atlas = ex.csv(ex.OLD / "feature_agreement.csv").query(
        "cohort=='all' and support=='common' and atlas_eligible and method=='lk'"
    )
    return atlas[KEYS + ["feature_type"]].drop_duplicates(KEYS)


def check_against_report(raw):
    """The point estimates drawn here must be the ones in the stored report table."""
    stored = ex.csv(DESIGN / "features_by_method.csv").query("cohort=='evaluation'")
    stored = (
        stored.assign(icc=pd.to_numeric(stored.icc, errors="coerce"))
        .set_index(["task", "condition", *FEATURE_KEYS, "method"])
        .icc
    )
    worst = 0.0
    for task, cond, _ in TASKS:
        p = people_table(raw, task, cond)
        for key, f in p.groupby(FEATURE_KEYS):
            for m in METHODS:
                mine, theirs = (
                    icc_one(f["real"].to_numpy(float), f[m].to_numpy(float)),
                    stored.get((task, cond, *key, m), np.nan),
                )
                assert np.isnan(mine) == np.isnan(theirs), (task, cond, key, m)
                if np.isfinite(mine):
                    worst = max(worst, abs(mine - theirs))
    assert worst < 1e-9, worst
    print(
        f"check: every ICC equals features_by_method.csv (largest difference {worst:.1e})",
        flush=True,
    )


MEASURES = [  # (label, task, condition, feature, side)
    ("Cadence", "walk", "6min", "cadence", ""),
    ("Stride time, left", "walk", "6min", "stride_time", "left"),
    ("Stride time, right", "walk", "6min", "stride_time", "right"),
    ("Gait speed, left", "walk", "6min", "gait_speed", "left"),
    ("Stride-time variability, left", "walk", "6min", "stride_time_cv", "left"),
    ("Turn duration, left turn", "turn_360", "1x", "turn_duration", "left"),
    ("Turn duration, right turn", "turn_360", "1x", "turn_duration", "right"),
    ("Peak turn speed, left turn", "turn_360", "1x", "turn_peak_angular_speed", "left"),
    (
        "Peak turn speed, right turn",
        "turn_360",
        "1x",
        "turn_peak_angular_speed",
        "right",
    ),
    ("Five-rise duration", "sit_to_stand", "5x", "five_rise_duration", ""),
    ("TUG turn duration", "tug", "3m_walkway", "tug_180_turn_duration", ""),
    (
        "Sway size, eyes open",
        "sway",
        "eyes_open",
        "sway_acceleration_rms_horizontal",
        "",
    ),
    (
        "Sway size, eyes closed",
        "sway",
        "eyes_closed",
        "sway_acceleration_rms_horizontal",
        "",
    ),
]


def named_measures(raw):
    folder = (
        HERE / "course_report"
        if (HERE / "table1_named_measures.csv").is_symlink()
        else HERE
    )
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for label, task, cond, feature, side in MEASURES:
        p = people_table(raw, task, cond)
        f = p[(p.feature == feature) & (p.side == side)]
        if feature == "stride_time":
            f = f[f.measure == "mean"]
        if feature == "gait_speed":
            f = f[f.measure == "mean"]
        assert f[FEATURE_KEYS].drop_duplicates().shape[0] == 1, (
            label,
            f[FEATURE_KEYS].drop_duplicates(),
        )
        a = f["real"].to_numpy(float)
        n = len(a)
        idx = rng.integers(0, n, (DRAWS, n))
        boot = {
            m: np.array([icc_one(a[i], f[m].to_numpy(float)[i]) for i in idx])
            for m in METHODS
        }
        for m in METHODS:
            b = f[m].to_numpy(float)
            d = boot[m] - boot["baseline"]
            rows.append(
                dict(
                    measure=label,
                    unit=f.unit.iloc[0],
                    people=n,
                    method=NAMES[m],
                    icc=icc_one(a, b),
                    icc_lower=np.nanquantile(boot[m], 0.025),
                    icc_upper=np.nanquantile(boot[m], 0.975),
                    mean_abs_error=np.mean(np.abs(a - b)),
                    worn_mean=a.mean(),
                    worn_sd=a.std(ddof=1),
                    icc_minus_body=icc_one(a, b)
                    - icc_one(a, f["baseline"].to_numpy(float)),
                    diff_lower=np.nanquantile(d, 0.025),
                    diff_upper=np.nanquantile(d, 0.975),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(folder / "table1_named_measures.csv", index=False)
    shown = [
        ("3D body alone", BODY, "o"),
        ("Tracks correcting the body, alone", TRACKS, "s"),
        ("Router", ROUTER, "D"),
    ]
    fig, ax = plt.subplots(figsize=(5.5, 4.3))
    labels = [m[0] for m in MEASURES]
    y0 = np.arange(len(labels))[::-1]
    ax.axvspan(0.75, 1.02, color="#f1f1f1", lw=0, zorder=0)
    ax.axvline(0, color=GRID, lw=0.6, zorder=0)
    for k in (4.5, 8.5, 9.5, 10.5):  # separators between tasks (counted from the top)
        ax.axhline(len(labels) - 1 - k, color=GRID, lw=0.6, zorder=0)
    for j, (name, colour, marker) in enumerate(shown):
        t = table[table.method == name].set_index("measure").loc[labels]
        y = y0 + (1 - j) * 0.24
        ax.hlines(
            y, t.icc_lower.clip(-0.5), t.icc_upper, color=colour, lw=1.1, zorder=2
        )
        ax.plot(
            t.icc,
            y,
            marker,
            color=colour,
            ms=4.2,
            mec="white",
            mew=0.5,
            ls="none",
            zorder=3,
            label=name,
        )
    people = table.drop_duplicates("measure").set_index("measure").people.loc[labels]
    for y, n in zip(y0, people):
        ax.text(1.06, y, f"{n}", va="center", ha="left", fontsize=8, color=MUTED)
    ax.text(
        1.06,
        len(labels) - 0.25,
        "people",
        va="center",
        ha="left",
        fontsize=8,
        color=MUTED,
    )
    ax.set_yticks(y0)
    ax.set_yticklabels(labels, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.5, 1.02)
    ax.set_ylim(-0.6, len(labels) + 0.05)
    ax.set_xticks([-0.5, 0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("Agreement with the worn IMU, ICC(A,1), 95% interval")
    ax.spines["left"].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.42, -0.13),
        ncol=3,
        handletextpad=0.3,
        columnspacing=1.2,
    )
    save(fig, "fig2_named_measures_agreement", folder)
    return table


GROUPS = [
    ("Walking, turning, chair rise, TUG", [t[:2] for t in TASKS[:4]]),
    ("Standing, eyes open", [TASKS[4][:2]]),
    ("Standing, eyes closed", [TASKS[5][:2]]),
]


def matrices(raw):
    """Per task: people x features arrays of the worn value and of every method, on all 34 people (NaN where absent)."""
    people = sorted(raw.subject.unique())
    types = feature_types()
    out = {}
    for task, cond, _ in TASKS:
        p = people_table(raw, task, cond)
        wide = {
            m: p.pivot(index="subject", columns=FEATURE_KEYS, values=m).reindex(people)
            for m in ["real", *METHODS]
        }
        cols = wide["real"].columns
        n = wide["real"].notna().sum(0).to_numpy()
        info = (
            cols.to_frame(index=False)
            .assign(task=task, condition=cond)
            .merge(types, on=KEYS, how="left", validate="one_to_one")
        )
        assert info.feature_type.notna().all()
        out[(task, cond)] = dict(
            values={m: w.to_numpy(float) for m, w in wide.items()}, people=n, info=info
        )
    return people, out


def per_feature(mats):
    rows = []
    for (task, cond), d in mats.items():
        frame = d["info"].assign(people=d["people"])
        for m in METHODS:
            frame[m] = icc_columns(d["values"]["real"], d["values"][m])
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def family_agreement(raw):
    people, mats = matrices(raw)
    feats = per_feature(mats)
    feats.to_csv(HERE / "feature_agreement_evaluation.csv", index=False)
    keep = feats[(feats.people >= MIN_PEOPLE) & feats[METHODS].notna().all(1)].copy()
    keep["group"] = [
        next(g for g, members in GROUPS if (t, c) in members)
        for t, c in zip(keep.task, keep.condition)
    ]
    cells = keep.groupby(["group", "feature_type"]).size()
    # Participant bootstrap: the same resampled people in every task; the median ICC of each family is recomputed.
    rng = np.random.default_rng(SEED)
    draws = np.full((DRAWS, len(keep), len(METHODS)), np.nan)
    position = {
        (t, c): np.flatnonzero(((keep.task == t) & (keep.condition == c)).to_numpy())
        for t, c, _ in TASKS
    }
    column = {
        (t, c): keep.index[(keep.task == t) & (keep.condition == c)].to_numpy()
        - feats.index[(feats.task == t) & (feats.condition == c)][0]
        for t, c, _ in TASKS
    }
    for b in range(DRAWS):
        i = rng.integers(0, len(people), len(people))
        for key, d in mats.items():
            real = d["values"]["real"][i][:, column[key]]
            for j, m in enumerate(METHODS):
                draws[b, position[key], j] = icc_columns(
                    real, d["values"][m][i][:, column[key]]
                )
    rows = []
    for (group, family), size in cells.items():
        sel = ((keep.group == group) & (keep.feature_type == family)).to_numpy()
        med = np.nanmedian(draws[:, sel, :], axis=1)  # draws x methods
        now = keep.loc[sel, METHODS].median()
        for j, m in enumerate(METHODS):
            d = med[:, j] - med[:, 0]
            rows.append(
                dict(
                    group=group,
                    family=family,
                    features=size,
                    method=NAMES[m],
                    median_icc=now[m],
                    lower=np.nanquantile(med[:, j], 0.025),
                    upper=np.nanquantile(med[:, j], 0.975),
                    share_icc_075=(keep.loc[sel, m] >= 0.75).mean(),
                    median_minus_body=now[m] - now["baseline"],
                    diff_lower=np.nanquantile(d, 0.025),
                    diff_upper=np.nanquantile(d, 0.975),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "table_agreement_by_family.csv", index=False)
    plot_family_agreement(
        table,
        HERE / "fig3_agreement_by_measure_family.png",
        NAMES["baseline"],
        NAMES["routed"],
        "Lucas–Kanade",
    )
    return feats, table


def ranked(feats):
    keep = feats[(feats.people >= MIN_PEOPLE) & feats[METHODS].notna().all(1)]
    fig, axes = plt.subplots(
        1,
        6,
        figsize=(7.2, 1.9),
        sharey=True,
        gridspec_kw=dict(width_ratios=[1, 0.75, 0.65, 0.7, 1.6, 1.6], wspace=0.12),
    )
    for ax, (task, cond, title) in zip(axes, TASKS):
        g = keep[(keep.task == task) & (keep.condition == cond)].sort_values(
            "baseline", ascending=False
        )
        x = np.arange(len(g))
        ax.axhspan(0.75, 1.02, color="#f1f1f1", lw=0, zorder=0)
        ax.axhline(0, color=GRID, lw=0.6, zorder=0)
        changed = (g.routed - g.baseline).abs().to_numpy() > 1e-9
        ax.plot(x, g.baseline, "-", color=BODY, lw=1.4, zorder=2, label="3D body alone")
        ax.plot(
            x[changed],
            g.routed[changed],
            "o",
            color=ROUTER,
            ms=2.1,
            mew=0,
            zorder=3,
            label="Router (where it differs)",
        )
        ax.set_title(
            f"{title.replace('Timed Up and Go', 'TUG')}\n{len(g)} features",
            fontsize=8.5,
            pad=3,
        )
        ax.set_xticks([])
        ax.set_xlim(-1.5, len(g) + 0.5)
        ax.set_ylim(-0.5, 1.02)
        ax.spines["bottom"].set_visible(False)
        if ax is not axes[0]:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
        if task == "sway":
            ax.text(
                0.97,
                0.04,
                f"median {g.baseline.median():.2f} → {g.routed.median():.2f}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                color=INK,
            )
    axes[0].set_ylabel("ICC(A,1) with the worn IMU")
    axes[0].set_yticks([-0.5, 0, 0.5, 0.75, 1])
    fig.text(
        0.13,
        0.03,
        "Features of each task, ranked by the 3D body alone",
        ha="left",
        va="top",
        fontsize=9,
        color=INK,
    )
    handles, names = axes[4].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="upper right",
        bbox_to_anchor=(0.9, 0.075),
        ncol=2,
        handletextpad=0.4,
        columnspacing=1.5,
        markerscale=2,
        borderpad=0,
    )
    save(fig, "figS_all_features_ranked", SUPP)


def router_choices():
    routes = pd.read_csv(DESIGN / "routes.csv.gz", dtype={"sensor": str})
    units = pd.read_csv(
        DESIGN / "units.csv.gz",
        dtype={"sensor": str},
        usecols=[
            "clip_id",
            "subject",
            "task",
            "condition",
            "cohort",
            "sensor",
            "signal",
            "band",
            "mv",
        ],
    )
    u = units.merge(routes, on=ex.UNIT, validate="one_to_one").query(
        "cohort=='evaluation' and signal=='Accelerometer'"
    )
    paths = [
        ("3D body alone", BODY),
        ("Tracks correcting the body", ROUTER),
        ("Tracks on a fixed body", TRACKS),
        ("Gravity from tilt", TILT),
    ]
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(5.5, 2.15), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.34)
    )
    shares = pd.DataFrame(
        {
            title: [(g.route == j).mean() for j in range(4)]
            for task, cond, title in TASKS
            for g in [u[(u.task == task) & (u.condition == cond)]]
        }
    ).T
    counts = [len(u[(u.task == t) & (u.condition == c)]) for t, c, _ in TASKS]
    y = np.arange(len(shares))[::-1]
    left = np.zeros(len(shares))
    for j, (name, colour) in enumerate(paths):
        w = shares[j].to_numpy()
        a.barh(
            y,
            w,
            left=left,
            height=0.62,
            color=colour,
            edgecolor="white",
            linewidth=1.2,
            label=name,
        )
        for yi, li, wi in zip(y, left, w):
            if wi >= 0.09:
                a.text(
                    li + wi / 2,
                    yi,
                    f"{100 * wi:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=INK,
                )
        left += w
    a.set_yticks(y)
    a.set_yticklabels(
        [t.replace("Timed Up and Go", "TUG") for t in shares.index], color=INK
    )
    a.tick_params(axis="y", length=0)
    a.set_xlim(0, 1)
    a.set_xticks([0, 0.5, 1])
    a.set_xticklabels(["0", "50", "100"])
    a.set_xlabel("Sensors routed to each candidate (%)")
    a.spines["left"].set_visible(False)
    a.legend(
        loc="upper center",
        bbox_to_anchor=(0.33, -0.3),
        ncol=2,
        handlelength=1,
        handletextpad=0.4,
        columnspacing=1.1,
    )
    edges = np.array(
        [1e-5, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 10]
    )
    labels = [
        "<1",
        "1–2",
        "2–4",
        "4–8",
        "8–16",
        "16–32",
        "32–64",
        "64–128",
        "128–256",
        ">256",
    ]
    u = u.assign(
        bin=pd.cut(u.mv, np.log10(edges), labels=labels)
    )  # `mv` is log10 of the movement in metres
    g = u.groupby("bin", observed=False).agg(
        units=("route", "size"),
        off=("route", lambda r: (r != 0).mean()),
        best=("route_perfect", lambda r: (r != 0).mean()),
    )
    x = np.arange(len(g))
    b.plot(
        x,
        100 * g.best,
        "-o",
        color=BODY,
        lw=1.4,
        ms=3.6,
        mec="white",
        mew=0.5,
        zorder=2,
    )
    b.plot(
        x,
        100 * g.off,
        "-D",
        color=ROUTER,
        lw=1.6,
        ms=3.8,
        mec="white",
        mew=0.5,
        zorder=3,
    )
    b.legend(
        handles=b.lines[::-1],
        labels=["Router leaves the 3D body", "Another candidate is truly better"],
        loc="upper center",
        bbox_to_anchor=(0.45, -0.52),
        ncol=1,
        handlelength=1.6,
        labelspacing=0.3,
    )
    b.set_xticks(x)
    b.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    b.set_ylim(0, 104)
    b.set_yticks([0, 50, 100])
    b.set_xlabel("Sensor movement in the clip (mm)")
    b.set_ylabel("Sensors (%)")
    b.yaxis.grid(True, color=GRID, lw=0.6)
    b.set_axisbelow(True)
    save(fig, "fig4_router_choices")
    pd.concat(
        [shares.set_axis([p[0] for p in paths], axis=1).assign(sensors=counts)]
    ).to_csv(HERE / "fig4_candidate_shares.csv")
    g.to_csv(HERE / "fig4_leaving_by_movement.csv")


def scatter(raw):
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.45), gridspec_kw=dict(wspace=0.32))
    for ax, (cond, title) in zip(
        axes,
        [
            ("eyes_closed", "Standing, eyes closed"),
            ("eyes_open", "Standing, eyes open"),
        ],
    ):
        p = people_table(raw, "sway", cond)
        f = p[p.feature == "sway_acceleration_rms_horizontal"]
        a = f["real"].to_numpy(float) * 100
        hi = 1.08 * max(a.max(), 100 * f[["baseline", "routed"]].to_numpy().max())
        ax.plot([0, hi], [0, hi], color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
        for m, colour, marker in [("baseline", BODY, "o"), ("routed", ROUTER, "D")]:
            b = f[m].to_numpy(float) * 100
            ax.plot(
                a,
                b,
                marker,
                color=colour,
                ms=4,
                mec="white",
                mew=0.5,
                ls="none",
                zorder=3 if m == "routed" else 2,
                label=f"{NAMES[m]}, ICC {icc_one(a, b):.2f}",
            )
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        ax.set_title(f"{title} ({len(a)} people)", loc="left", pad=4)
        ax.set_xlabel("Worn IMU (cm/s²)")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.24),
            handletextpad=0.1,
            borderpad=0,
            labelspacing=0.25,
        )
        ax.set_xticks(ax.get_yticks())
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
    axes[0].set_ylabel("From video (cm/s²)")
    save(fig, "figS_sway_size_video_vs_worn", SUPP)


def band_pass(x, fs, lo, hi):
    return sosfiltfilt(
        butter(4, [lo, hi], btype="band", fs=fs, output="sos"), x, axis=0
    )


def rotate_to(virtual, worn):
    """The virtual signal turned by the one rotation that brings it closest to the worn axes. No gain is fitted."""
    u, _, vt = np.linalg.svd(virtual.T @ worn)
    d = np.sign(np.linalg.det(u @ vt))
    u[:, -1] *= d
    return virtual @ (u @ vt)


def waveforms():
    scores = pd.read_pickle(DESIGN / "signals.pkl")
    scores = scores[
        (scores.cohort == "evaluation")
        & (scores.sensor.astype(str) == "6360")
        & (scores.signal == "Accelerometer")
    ]
    stand = (
        scores[
            (scores.task == "sway")
            & (scores.condition == "eyes_closed")
            & (scores.band == "slow")
            & (scores.method == "routed")
        ]
        .dropna(subset=["waveform_share"])
        .sort_values("waveform_share")
    )
    walk = (
        scores[
            (scores.task == "walk")
            & (scores.band == "mid")
            & (scores.method == "routed")
        ]
        .dropna(subset=["waveform_share"])
        .sort_values("waveform_share")
    )
    picks = [
        ("Standing, eyes closed: best person", stand.iloc[-1], (0.1, 1.0), 20.0),
        (
            "Standing, eyes closed: median person",
            stand.iloc[len(stand) // 2],
            (0.1, 1.0),
            20.0,
        ),
        ("Standing, eyes closed: worst person", stand.iloc[0], (0.1, 1.0), 20.0),
        ("Walking: median clip", walk.iloc[len(walk) // 2], (1.0, 3.0), 6.0),
    ]
    rows = {r["clip_id"]: r for r in ex.catalog().to_dict("records")}
    routes = pd.read_csv(DESIGN / "routes.csv.gz", dtype={"sensor": str})
    fig, axes = plt.subplots(
        len(picks), 1, figsize=(5.5, 4.6), gridspec_kw=dict(hspace=0.62)
    )
    record = []
    for ax, (title, pick, (lo, hi), seconds) in zip(axes, picks):
        row = rows[pick.clip_id]
        g = routes[routes.clip_id == pick.clip_id]
        chosen = dict(zip(zip(g.sensor, g.signal, g.band), g.pathway))
        ts, paths, routed, _ = ex.routed_trial(row, chosen)
        trials = dict(worn=ts["real"], body=paths["body"], router=routed)
        fs = ts["real"]["fs"]
        values = {
            k: t["sensors"]["6360"]["values"]["Accelerometer"]
            for k, t in trials.items()
        }
        valid = np.logical_and.reduce(
            [
                t["valid"] & t["sensors"]["6360"]["valid"] & np.isfinite(v).all(1)
                for t, v in zip(trials.values(), values.values())
            ]
        )
        sl = ex.longest(valid)
        x = {k: band_pass(v[sl], fs, lo, hi) for k, v in values.items()}
        x["body"], x["router"] = (
            rotate_to(x["body"], x["worn"]),
            rotate_to(x["router"], x["worn"]),
        )
        axis = int(np.argmax(x["worn"].var(0)))
        n = len(x["worn"])
        w = int(seconds * fs)
        start = max(0, (n - w) // 2)
        t = np.arange(min(w, n)) / fs
        same = bool(np.allclose(x["body"], x["router"]))
        for k, colour, lw in [
            ("body", BODY, 1.1),
            ("router", ROUTER, 1.3),
            ("worn", INK, 1.0),
        ]:
            if same and k == "body":
                continue
            ax.plot(
                t,
                100 * x[k][start : start + w, axis],
                color=colour,
                lw=lw,
                zorder={"worn": 4, "router": 3, "body": 2}[k],
            )
        way = (
            g[(g.sensor == "6360") & (g.signal == "Accelerometer")].pathway.iloc[0]
            if len(g)
            else "body"
        )
        ax.set_title(
            f"{title} (score {pick.waveform_share:.2f}"
            + ("; the router keeps the 3D body)" if same else ")"),
            loc="left",
            pad=3,
        )
        ax.set_xlim(0, t[-1])
        ax.axhline(0, color=GRID, lw=0.6, zorder=0)
        ax.set_ylabel("cm/s²")
        record.append(
            dict(
                panel=title,
                clip_id=pick.clip_id,
                band_hz=f"{lo}-{hi}",
                worn_axis=axis,
                router_candidate=way,
                router_score=pick.waveform_share,
                body_score=scores[
                    (scores.clip_id == pick.clip_id)
                    & (scores.band == pick.band)
                    & (scores.method == "body")
                ].waveform_share.iloc[0],
                worn_rms=100 * x["worn"][:, axis].std(),
                body_rms=100 * x["body"][:, axis].std(),
                router_rms=100 * x["router"][:, axis].std(),
                body_equals_router=same,
            )
        )
    axes[-1].set_xlabel("Time (s)")
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[
            Line2D([], [], color=INK, lw=1.2, label="Worn IMU"),
            Line2D([], [], color=BODY, lw=1.2, label="3D body alone"),
            Line2D([], [], color=ROUTER, lw=1.4, label="Router"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=3,
        handlelength=1.6,
        columnspacing=1.6,
    )
    save(fig, "fig5_example_waveforms")
    pd.DataFrame(record).to_csv(HERE / "fig5_example_waveforms_clips.csv", index=False)
    print(pd.DataFrame(record).round(3).to_string(index=False), flush=True)


COPIES = [  # (source, target folder, new name)
    (FIGURE_OUTPUT / "expected_loss_routing.png", HERE, "fig1_method_overview.png"),
    (FUSION_CACHE / "tracker_comparison.png", HERE, "fig6_tracker_comparison.png"),
    (
        REPO / "presentation/dataset/camera_views.png",
        SUPP,
        "figS_dataset_camera_views.png",
    ),
    (
        REPO / "presentation/dataset/imu_placements.png",
        SUPP,
        "figS_dataset_imu_placements.png",
    ),
    (
        REPO / "presentation/dataset/mobility_tasks.png",
        SUPP,
        "figS_dataset_mobility_tasks.png",
    ),
    (
        REPO
        / "Results/VSMP_IMU_and_POSE2IMU/figures/eval_primary_feature_icc_by_route.png",
        SUPP,
        "figS_generative_methods_named_measures.png",
    ),
    (
        REPO
        / "Results/VSMP_IMU_and_POSE2IMU/figures/eval_person_vs_seed_variance_share.png",
        SUPP,
        "figS_generative_methods_person_vs_seed.png",
    ),
    (
        REPO / "Results/main/signal_detectability.png",
        SUPP,
        "figS_signal_size_needed_by_the_3d_body.png",
    ),
    (
        FUSION_CACHE / "stage7/weights.png",
        SUPP,
        "figS_noise_weighted_combination_weights.png",
    ),
]


def copies():
    SUPP.mkdir(parents=True, exist_ok=True)
    for source, folder, name in COPIES:
        shutil.copyfile(source, folder / name)
        print("copied", (folder / name), flush=True)
    # The first two panels of the four-panel figure (the last panel uses another fall label).
    from PIL import Image

    image = Image.open(REPO / "Results/main/direct_pose_vs_simulated_imu_features.png")
    image.crop((0, 0, int(0.452 * image.width), image.height)).save(
        SUPP / "figS_sway_in_2d_image_vs_3d_body.png"
    )
    print("cropped supplement/figS_sway_in_2d_image_vs_3d_body.png", flush=True)


if __name__ == "__main__":
    if "copies" in WANT:
        copies()
    if "router" in WANT:
        router_choices()
    if set(WANT) & {"measures", "families", "ranked", "scatter"}:
        raw = clip_values()
        check_against_report(raw)
        if "measures" in WANT:
            named_measures(raw)
        if set(WANT) & {"families", "ranked"}:
            feats, _ = family_agreement(raw)
            if "ranked" in WANT:
                ranked(feats)
        if "scatter" in WANT:
            scatter(raw)
    if "waveforms" in WANT:
        waveforms()
