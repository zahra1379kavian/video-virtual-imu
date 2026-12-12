"""Figures and tables of evaluate_signal_reconstruction.py (its `draw` step). Reads main_figures/signal_tables/ and the stored
feature tables only; see the definitions at the top of evaluate_signal_reconstruction.py."""

from fall_labels import recurrent_fallers

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import findfont
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
from feature_families import PLOT_STYLE

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BODY, ROUTER, POSE, VSMP = (
    "#8c8c8c",
    "#257de0",
    "#ec4647",
    "#008a17",
)  # grey = the reference method; blue, red, green pass dataviz validate_palette (light, all pairs)
plt.rcParams.update(PLOT_STYLE)
TASKS = [
    ("walk", "6min", "Walking"),
    ("turn_360", "1x", "360° turn"),
    ("sit_to_stand", "5x", "Chair rise"),
    ("tug", "3m_walkway", "TUG"),
    ("sway", "eyes_open", "Standing, eyes open"),
    ("sway", "eyes_closed", "Standing, eyes closed"),
]
SHORT = ["Walk", "Turn", "Chair", "TUG", "Stand,\nopen", "Stand,\nclosed"]
NAMES = {
    "worn": "Worn IMU",
    "body": "3D body alone",
    "tracks": "Tracks correcting the body, alone",
    "frozen": "Tracks on a fixed body, alone",
    "standing": "Gravity from tilt, alone",
    "join": "Noise-weighted combination",
    "exported": "Per-task selection",
    "routed": "Router",
    "pose2imu_camera": "POSE2IMU, camera only",
    "pose2imu_published": "POSE2IMU, as published",
    "vsmp_camera": "VSMP-IMU, camera only",
    "vsmp_published": "VSMP-IMU, as published",
}
UNIT = {"Accelerometer": "m/s²", "Gyroscope": "°/s"}
PARTS = [
    ("lumbar", "Lumbar"),
    ("sternum", "Sternum"),
    ("forehead", "Forehead"),
    ("upper_arm", "Upper arm"),
    ("forearm", "Forearm"),
    ("hand", "Hand"),
    ("thigh", "Thigh"),
    ("shank", "Shank"),
    ("foot", "Foot"),
]
FALL_FEATURES = [
    "sway_acceleration_rms_AP",
    "sway_acceleration_rms_ML",
    "sway_acceleration_rms_horizontal",
    "sway_power_AP",
    "sway_power_ML",
]  # extension/downstream.py
WORN_TO_SOURCE = "trained on worn, tested on source"
SOURCE_TO_WORN = "trained on source, tested on worn"
WITHIN_SOURCE = "trained and tested on source"


def main(S):
    global ex, TABLES, FIGS, SUPP, SEED, DRAWS
    ex, TABLES, FIGS, DRAWS, SEED = S.ex, S.TABLES, S.FIGS, S.DRAWS, S.SEED
    SUPP = FIGS / "supplement"
    FIGS.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(TABLES / "rmse_units.csv.gz", dtype={"sensor": str})
    gyro = t.signal == "Gyroscope"
    t.loc[
        gyro, ["worn_size", "virtual_size", "rmse", "rmse_shift", "rmse_nominal"]
    ] *= 180 / np.pi  # gyroscope in degrees per second
    t["relative"] = t.rmse / t.worn_size
    t["relative_shift"] = t.rmse_shift / t.worn_size
    t["part"] = t.sensor.map(ex.PART)
    people = sorted(t.subject.unique())
    table = rmse_table(t, people)
    fig_rmse(table, compact=ex.TRACKER == "alltracker")
    fig_placement(t, people)
    fresh(9)
    task = recognise(pd.read_csv(TABLES / "activity_clips.csv"), people)
    falls = past_falls()
    task.to_csv(FIGS / "fig9_task_recognition.csv", index=False)
    falls.to_csv(FIGS / "fig9_past_falls.csv", index=False)
    fig_information(task, falls)
    fig_distribution(S, people)


def fresh(k):
    """Each figure has its own random numbers, so that redrawing one does not move the intervals of another."""
    global RNG
    RNG = np.random.default_rng([SEED, k])


def save(fig, name, folder=None):
    folder = folder or FIGS
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}")
    plt.close(fig)
    print("saved", folder.name + "/" + name, flush=True)


def over_people(wide):
    """wide: rows x people (NaN where a person has no value). Median over people and its 95 % interval; the same
    resampled people are used for every row."""
    a = wide.to_numpy(float)
    n = a.shape[1]
    idx = RNG.integers(0, n, (DRAWS, n))
    lo, hi = np.full(len(a), np.nan), np.full(len(a), np.nan)
    for i in range(len(a)):
        if np.isfinite(a[i]).sum() >= 3:
            lo[i], hi[i] = np.nanquantile(
                np.nanmedian(a[i][idx], axis=1), [0.025, 0.975]
            )
    return pd.DataFrame(
        dict(
            people=np.isfinite(a).sum(1),
            median=np.nanmedian(a, axis=1),
            lower=lo,
            upper=hi,
        ),
        index=wide.index,
    )


def rmse_table(t, people):
    fresh(7)
    by = ["signal", "band", "task", "condition", "method"]
    out = []
    for value in [
        "rmse",
        "relative",
        "rmse_shift",
        "relative_shift",
        "shift_s",
        "rmse_nominal",
        "worn_size",
        "virtual_size",
    ]:
        wide = (
            t.groupby([*by, "subject"])[value]
            .median()
            .unstack("subject")
            .reindex(columns=people)
        )
        s = over_people(wide)
        out.append(
            s.rename(
                columns={
                    "median": value,
                    "lower": value + "_lower",
                    "upper": value + "_upper",
                }
            ).drop(columns=[] if value == "rmse" else ["people"])
        )
        if value == "rmse":
            # Paired differences on the people both methods have: router minus the 3D body and minus POSE2IMU.
            for other in ["body", "pose2imu_camera"]:
                a = wide.xs("routed", level="method")
                b = wide.xs(other, level="method").reindex(a.index)
                d = (
                    over_people(a - b)
                    .rename(
                        columns={
                            "median": f"router_minus_{other}",
                            "lower": f"router_minus_{other}_lower",
                            "upper": f"router_minus_{other}_upper",
                        }
                    )
                    .drop(columns="people")
                )
                d["method"] = "routed"
                out.append(d.set_index("method", append=True).reorder_levels(by))
    table = pd.concat(out, axis=1).reset_index()
    table.insert(5, "name", table.method.map(NAMES))
    table.insert(1, "unit", table.signal.map(UNIT))
    table.to_csv(FIGS / "table2_signal_rmse.csv", index=False)
    return table


def fig_rmse(table, compact=False):
    shown = [
        ("body", BODY, "o", True),
        ("pose2imu_published", POSE, "s", False),
        ("routed", ROUTER, "D", True),
    ]
    g = table[table.band == "size"]
    fig, axes = plt.subplots(
        1, 2, figsize=(6.2, 2.73 if compact else 3.75), sharey=True
    )
    fig.subplots_adjust(
        left=0.12,
        right=0.995,
        bottom=0.286 if compact else 0.257,
        top=0.93 if compact else 0.938,
        wspace=0.045,
    )
    standing_labels = {
        "eyes_open": "Standing\neye open",
        "eyes_closed": "Standing\neye close",
    }
    task_labels = [standing_labels.get(cond, label) for _, cond, label in TASKS]
    y0 = np.arange(len(TASKS))[::-1].astype(float)
    if compact:  # Leave room around the two multiline standing labels.
        y0[:-1] += 0.53
        y0[:-2] += 0.18
    marker_size, method_offset = (4.4, 0.32) if compact else (5.3, 0.24)
    for ax, signal in zip(axes, ["Accelerometer", "Gyroscope"]):
        s = g[g.signal == signal].set_index(["task", "condition", "method"])
        if not compact:
            ax.axhspan(-0.5, 1.5, color="#f1f1f1", lw=0, zorder=0)
        for y, (task, cond, _) in zip(y0, TASKS):
            worn = s.loc[(task, cond, "routed"), "worn_size"]
            ax.plot(
                [worn, worn],
                [y - 0.4, y + 0.4],
                color=INK,
                lw=1.3,
                zorder=2,
                solid_capstyle="butt",
            )
            for j, (m, colour, marker, filled) in enumerate(shown):
                if (task, cond, m) not in s.index:
                    continue
                r = s.loc[(task, cond, m)]
                yy = y + (1 - j) * method_offset
                ax.plot(
                    [r.rmse_lower, r.rmse_upper],
                    [yy, yy],
                    color=colour,
                    lw=1.1,
                    zorder=3,
                )
                ax.plot(
                    r.rmse,
                    yy,
                    marker,
                    color=colour,
                    mfc=colour if filled else "white",
                    mec=colour,
                    mew=1.1,
                    ms=marker_size,
                    zorder=4,
                )
        ax.set_xscale("log")
        ax.set_title(f"{signal} ({UNIT[signal]})", loc="left", pad=3, fontsize=14)
        ax.set_yticks(y0, labels=task_labels, color=INK, va="center", linespacing=0.98)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.81 if compact else -0.55, y0[0] + 0.55)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(labelsize=12, pad=3)
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 5)))
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
        )
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    panel_center = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    handles = {
        m: Line2D(
            [],
            [],
            color=c,
            marker=k,
            mfc=c if f else "white",
            mec=c,
            mew=1.1,
            ms=marker_size,
            lw=1.1,
        )
        for m, c, k, f in shown
    }
    reference = Line2D([], [], color=INK, marker="|", ms=10, mew=1.3, ls="none")
    legend_handles = [
        handles["body"],
        handles["routed"],
        handles["pose2imu_published"],
        reference,
    ]
    if compact:
        fig.text(
            panel_center,
            0.172,
            "RMSE (measured, virtual IMU)",
            ha="center",
            va="top",
            fontsize=14,
        )
        labels = [
            TextArea(label, textprops={"fontsize": 11.5})
            for label in ("Baseline", "Current pipline", "POSE2IMU", "RMS")
        ]
        baseline_detail = TextArea("(GVHMR_WIMUSim)", textprops={"fontsize": 9.5})
        labels[0] = HPacker(
            children=[labels[0], baseline_detail], pad=0, sep=2.5, align="baseline"
        )
        rms_detail = TextArea("(measured IMU)", textprops={"fontsize": 9.5})
        labels[-1] = HPacker(
            children=[labels[-1], rms_detail], pad=0, sep=0, align="baseline"
        )
        entries = []
        for handle, label, width in zip(legend_handles, labels, (9.2, 9.2, 9.2, 3.6)):
            symbol = DrawingArea(width, 8)
            handle.set_data([0, width / 2, width], [4, 4, 4])
            handle.set_markevery([1])
            symbol.add_artist(handle)
            entries.append(
                HPacker(children=[symbol, label], pad=0, sep=2.5, align="baseline")
            )
        legend = HPacker(children=entries, pad=0, sep=5.3, align="baseline")
        fig.add_artist(
            AnchoredOffsetbox(
                "lower center",
                child=legend,
                pad=0,
                borderpad=0,
                frameon=False,
                bbox_to_anchor=(0.5, 0.012),
                bbox_transform=fig.transFigure,
            )
        )
    else:
        fig.text(
            panel_center,
            0.151,
            "RMSE(virtual, worn), 0.1–6 Hz",
            ha="center",
            va="center",
            fontsize=14,
        )
        labels = [
            "GVHMR + WIMUSim",
            "Expected-loss routing",
            "POSE2IMU (per-clip IMU calibration)",
            "Worn IMU RMS",
        ]
        fig.legend(
            legend_handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=2,
            fontsize=12,
            handlelength=1.45,
            handletextpad=0.4,
            columnspacing=1.2,
            labelspacing=0.15,
            borderpad=0,
            borderaxespad=0,
        )
    formats = ("png", "pdf") if compact else ("png",)
    for ext in formats:
        fig.savefig(
            FIGS / f"signal_rmse_by_task.{ext}", bbox_inches="tight", pad_inches=0.015
        )
    plt.close(fig)


def fig_placement(t, people):
    fresh(8)
    g = t[(t.band == "size") & t.method.isin(["body", "routed"])]
    by_part = g.groupby(["signal", "method", "part", "task", "condition", "subject"])[
        ["relative", "rmse"]
    ].median()
    rows = []
    for value in ["relative", "rmse"]:
        s = over_people(by_part[value].unstack("subject").reindex(columns=people))
        rows.append(
            s.rename(
                columns={
                    "median": value,
                    "lower": value + "_lower",
                    "upper": value + "_upper",
                }
            ).drop(columns=[] if value == "relative" else ["people"])
        )
    place = pd.concat(rows, axis=1).reset_index()
    place.to_csv(FIGS / "fig8_rmse_by_placement.csv", index=False)
    person = (
        g.groupby(["signal", "method", "task", "condition", "subject"])[
            ["relative", "rmse", "worn_size"]
        ]
        .median()
        .reset_index()
    )
    person.to_csv(FIGS / "fig8_rmse_by_person.csv", index=False)

    cmap = LinearSegmentedColormap.from_list(
        "good_bad", [ROUTER, "#f4f4f4", POSE]
    )  # blue: better than a flat line; red: worse
    fig = plt.figure(figsize=(5.5, 4.55))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.55, 1], hspace=0.66, wspace=0.08)
    tops, bottoms = [], []
    for k, signal in enumerate(["Accelerometer", "Gyroscope"]):
        ax = fig.add_subplot(grid[0, k])
        m = (
            place[(place.signal == signal) & (place.method == "routed")]
            .set_index(["part", "task", "condition"])
            .relative
        )
        z = np.array(
            [
                [m.get((p, task, cond), np.nan) for task, cond, _ in TASKS]
                for p, _ in PARTS
            ]
        )
        ax.imshow(z, cmap=cmap, vmin=0.4, vmax=1.6, aspect="auto")
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                if np.isfinite(z[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{z[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color=INK,
                    )
        ax.set_xticks(range(len(TASKS)))
        ax.set_xticklabels(SHORT, fontsize=7.5, color=INK)
        ax.set_yticks(range(len(PARTS)))
        ax.set_yticklabels([n for _, n in PARTS] if k == 0 else [], color=INK)
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, len(TASKS)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(PARTS)), minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="minor", length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{signal}, by sensor placement", loc="left", pad=4)
        tops.append(ax)
        # Per person: one dot per person, the router beside the 3D body.
        bx = fig.add_subplot(grid[1, k])
        p = person[person.signal == signal]
        bx.axhline(1, color=INK, lw=0.7, ls=(0, (4, 3)), zorder=1)
        for j, (task, cond, _) in enumerate(TASKS):
            for m, colour, dx in [("body", BODY, -0.19), ("routed", ROUTER, 0.19)]:
                v = p[
                    (p.task == task) & (p.condition == cond) & (p.method == m)
                ].relative.to_numpy()
                jitter = RNG.uniform(-0.12, 0.12, len(v))
                bx.plot(
                    j + dx + jitter,
                    np.clip(v, None, 2.05),
                    "o",
                    color=colour,
                    ms=2.3,
                    mew=0,
                    alpha=0.75,
                    zorder=2,
                )
                bx.plot(
                    [j + dx - 0.16, j + dx + 0.16],
                    [np.median(v)] * 2,
                    color=INK,
                    lw=1.3,
                    zorder=3,
                    solid_capstyle="butt",
                )
        bx.set_xticks(range(len(TASKS)))
        bx.set_xticklabels(SHORT, fontsize=7.5, color=INK)
        bx.tick_params(axis="x", length=0)
        bx.set_ylim(0.2, 2.1)
        bx.set_yticks([0.5, 1, 1.5, 2])
        bx.yaxis.grid(True, color=GRID, lw=0.6)
        bx.set_axisbelow(True)
        bx.set_title(f"{signal}, by person", loc="left", pad=4)
        bottoms.append(bx)
        if k == 0:
            bx.set_ylabel("RMSE / worn size")
        else:
            bx.set_yticklabels([])
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            color=BODY,
            ms=4,
            mew=0,
            ls="none",
            label="3D body alone",
        ),
        Line2D(
            [], [], marker="o", color=ROUTER, ms=4, mew=0, ls="none", label="Router"
        ),
        Line2D([], [], color=INK, lw=1.3, label="Median of people"),
        Line2D([], [], color=INK, lw=0.7, ls=(0, (4, 3)), label="A flat line scores 1"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.045),
        ncol=4,
        handletextpad=0.4,
        columnspacing=1.3,
    )
    fig.text(
        0.5,
        bottoms[0].get_position().y1 + 0.068,
        "Cells: router, RMSE / worn size, 0.1–6 Hz. Below 1 (blue): better than a flat line. Above 1 (red): worse.",
        ha="center",
        va="center",
        fontsize=8,
        color=MUTED,
    )
    save(fig, "fig8_rmse_by_placement_and_person")


def recognise(act, people):
    """Recognise five activities from lumbar IMU features with one participant held out per fold.

    Train and test within each source, and test transfer between each virtual source and the worn IMU."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    feats = [c for c in act.columns if c.endswith(("_rms", "_p95"))]

    def fit(train):
        w = 1 / (
            train.groupby(["subject", "task"]).clip_id.transform("size")
            * train.groupby("task").subject.transform("nunique")
        )
        w = (w / w.mean()).to_numpy()
        x = np.log1p(train[feats].to_numpy())
        scaler = StandardScaler().fit(x, sample_weight=w)
        model = LogisticRegression(C=1, max_iter=2000).fit(
            scaler.transform(x), train.task, sample_weight=w
        )
        return lambda test: model.predict(
            scaler.transform(np.log1p(test[feats].to_numpy()))
        )

    by = {m: g for m, g in act.groupby("method")}
    worn = by["worn"]
    rows = []
    for subject in people:
        on_worn = fit(worn[worn.subject != subject])
        for m, g in by.items():
            mine = g[g.subject == subject]
            if not len(mine):
                continue
            rows.append(
                mine[["subject", "task", "clip_id"]].assign(
                    method=m,
                    direction=WORN_TO_SOURCE,
                    correct=on_worn(mine) == mine.task,
                )
            )
            if m != "worn":
                target = worn[
                    (worn.subject == subject) & worn.clip_id.isin(mine.clip_id)
                ]
                on_source = fit(g[g.subject != subject])
                rows.append(
                    target[["subject", "task", "clip_id"]].assign(
                        method=m,
                        direction=SOURCE_TO_WORN,
                        correct=on_source(target) == target.task,
                    )
                )
                rows.append(
                    mine[["subject", "task", "clip_id"]].assign(
                        method=m,
                        direction=WITHIN_SOURCE,
                        correct=on_source(mine) == mine.task,
                    )
                )
    out = pd.concat(rows, ignore_index=True)
    cell = out.groupby(["method", "direction", "task", "subject"]).correct.mean()
    summary = []
    within_rng = np.random.default_rng([SEED, 92])
    for (m, d), c in cell.groupby(level=["method", "direction"]):
        a = (
            c.droplevel(["method", "direction"])
            .unstack("subject")
            .reindex(columns=people)
            .to_numpy(float)
        )  # tasks x people
        rng = within_rng if d == WITHIN_SOURCE else RNG
        idx = rng.integers(0, len(people), (DRAWS, len(people)))
        boot = np.nanmean(np.nanmean(a[:, idx], axis=2), axis=0)
        summary.append(
            dict(
                method=m,
                name=NAMES[m],
                direction=d,
                people=int(np.isfinite(a).any(0).sum()),
                clips=int(
                    out[(out.method == m) & (out.direction == d)].clip_id.nunique()
                ),
                accuracy=np.nanmean(np.nanmean(a, axis=1)),
                lower=np.quantile(boot, 0.025),
                upper=np.quantile(boot, 0.975),
            )
            | {
                "recall_" + task: v
                for task, v in zip(
                    c.droplevel(["method", "direction"]).unstack("subject").index,
                    np.nanmean(a, axis=1),
                )
            }
        )
    return pd.DataFrame(summary)


def pair_auc(train, test, labels, movement=False):
    """Train outside each case/control pair and score the pair in the test source. Movement features can be signed
    and incomplete. Scale using observed training values and fill missing values with the training mean."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x_train, x_test = train.to_numpy(float), test.to_numpy(float)
    if movement:
        x_train, x_test = [np.sign(x) * np.log1p(np.abs(x)) for x in (x_train, x_test)]
    else:
        x_train, x_test = [np.log1p(x.clip(min=0)) for x in (x_train, x_test)]
    pos, neg = np.flatnonzero(labels), np.flatnonzero(~labels)
    wins = np.zeros((len(pos), len(neg)))
    for a, i in enumerate(pos):
        for b, j in enumerate(neg):
            keep = np.ones(len(labels), bool)
            keep[[i, j]] = False
            fit, held = x_train[keep], x_test[[i, j]]
            if movement:
                columns = np.isfinite(fit).sum(axis=0) >= 2
                fit, held = fit[:, columns], held[:, columns]
            scaler = StandardScaler().fit(fit)
            fit, held = scaler.transform(fit), scaler.transform(held)
            if movement:
                fit[np.isnan(fit)] = 0
                held[np.isnan(held)] = 0
            model = LogisticRegression(C=1, class_weight="balanced", max_iter=1000).fit(
                fit, labels[keep]
            )
            si, sj = model.decision_function(held)
            wins[a, b] = 1.0 if si > sj else 0.5 if si == sj else 0.0
    return wins.mean(), wins


def auc_interval(wins):
    i = RNG.integers(0, wins.shape[0], (DRAWS, wins.shape[0]))
    j = RNG.integers(0, wins.shape[1], (DRAWS, wins.shape[1]))
    boot = np.array([wins[np.ix_(a, b)].mean() for a, b in zip(i, j)])
    return np.quantile(boot, [0.025, 0.975])


def past_falls(raw=None):
    """Two or more falls in the year before, from five lumbar sway measures. All 39 people (the label has 6 people
    with falls, 3 of them among the 5 development people), so this is descriptive."""
    from sklearn.metrics import roc_auc_score

    fallers = recurrent_fallers()
    if raw is None:
        raw = ex.clip_features(pd.read_pickle(ex.DIR / "features.pkl"))
    raw = raw[(raw.task == "sway") & raw.feature.isin(FALL_FEATURES)]
    methods = {
        "worn": "real",
        "body": "baseline",
        "exported": "standing_cal",
        "routed": "routed",
    }
    rows = []
    kept = {}
    for cond in ["eyes_closed", "eyes_open"]:
        for m in methods:
            # People with all five measures from the worn IMU, the 3D body, the router and this source (the
            # per-task selection lacks two measures for one person with falls, so it gets its own, smaller group).
            need = sorted({"worn", "body", "routed", m})
            wide = (
                raw[raw.condition == cond]
                .pivot(
                    index=["subject", "clip_id", "feature"],
                    columns="method",
                    values="value",
                )
                .reindex(columns=[methods[k] for k in need])
                .dropna()
            )
            person = wide.groupby(["subject", "feature"]).mean()
            x = {
                k: person[methods[k]]
                .unstack("feature")
                .reindex(columns=FALL_FEATURES)
                .dropna()
                for k in need
            }
            names = sorted(set.intersection(*[set(v.index) for v in x.values()]))
            x = {k: v.loc[names] for k, v in x.items()}
            labels = np.array([n in fallers for n in names])
            for direction, train, test in [
                (WITHIN_SOURCE, m, m),
                (WORN_TO_SOURCE, "worn", m),
                (SOURCE_TO_WORN, m, "worn"),
            ]:
                if m == "worn" and direction != WITHIN_SOURCE:
                    continue
                auc, wins = pair_auc(x[train], x[test], labels)
                lo, hi = auc_interval(wins)
                kept[cond, m, direction] = wins
                rows.append(
                    dict(
                        condition=cond,
                        method=m,
                        name=NAMES[m],
                        direction=direction,
                        people=len(names),
                        with_falls=int(labels.sum()),
                        auc=auc,
                        lower=lo,
                        upper=hi,
                        sway_size_alone_auc=roc_auc_score(
                            labels, x[test]["sway_acceleration_rms_horizontal"]
                        )
                        if train == test
                        else np.nan,
                    )
                )
    # Paired differences on the same pairs of people (worn, 3D body and router share one group of people): the
    # same resample of people is used for both sources. Own random numbers, so the intervals above do not move.
    table = pd.DataFrame(rows)
    rng = np.random.default_rng([SEED, 91])
    test = WORN_TO_SOURCE
    for cond in ["eyes_closed", "eyes_open"]:
        for m, other, column in [
            ("routed", "body", "minus_body"),
            ("routed", "worn", "minus_worn"),
            ("body", "worn", "minus_worn"),
        ]:
            d = (
                kept[cond, m, test]
                - kept[cond, other, test if other != "worn" else WITHIN_SOURCE]
            )
            i = rng.integers(0, d.shape[0], (DRAWS, d.shape[0]))
            j = rng.integers(0, d.shape[1], (DRAWS, d.shape[1]))
            lo, hi = np.quantile(
                [d[np.ix_(a, b)].mean() for a, b in zip(i, j)], [0.025, 0.975]
            )
            row = (
                (table.condition == cond)
                & (table.method == m)
                & (table.direction == test)
            )
            table.loc[row, [column, column + "_lower", column + "_upper"]] = [
                d.mean(),
                lo,
                hi,
            ]
    return table


INFORMATION_METHODS = {
    "worn": ("Worn IMU", INK),
    "body": ("GVHMR + WIMUSim", BODY),
    "routed": ("Expected-loss routing", ROUTER),
    "pose2imu_camera": ("POSE2IMU (video only)", POSE),
    "vsmp_camera": ("VSMP-IMU (video only)", VSMP),
}
INFORMATION_MARKERS = {
    WORN_TO_SOURCE: ("o", "full", 0.24),
    SOURCE_TO_WORN: ("o", "none", 0),
    WITHIN_SOURCE: ("x", "none", -0.24),
}


def information_panel(
    ax, table, value, rows, chance, show_names=True, markers=INFORMATION_MARKERS
):
    y0 = np.arange(len(rows))[::-1].astype(float)
    table = table.set_index(["method", "direction"])
    ax.axvline(chance, color=MUTED, lw=0.9, ls=(0, (3, 3)), zorder=1)
    for y, (m, (_, colour)) in zip(y0, rows.items()):
        style = (
            markers
            if m != "worn"
            else {
                WORN_TO_SOURCE if value == "accuracy" else WITHIN_SOURCE: (
                    "s",
                    "full",
                    0,
                )
            }
        )
        for direction, (marker, fill, offset) in style.items():
            r = table.loc[(m, direction)]
            yy = y + offset
            ax.plot([r.lower, r.upper], [yy, yy], color=colour, lw=1.15, zorder=3)
            face = colour if fill == "full" else "white"
            ax.plot(
                r[value], yy, marker, color=colour, mfc=face, mew=1.15, ms=5.7, zorder=4
            )
    ax.set_yticks(y0, [name for name, _ in rows.values()] if show_names else [])
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.tick_params(axis="both", labelsize=12)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def information_handles(labels, markers=INFORMATION_MARKERS):
    handles = [
        Line2D(
            [],
            [],
            marker=marker,
            color=MUTED,
            mfc=MUTED if fill == "full" else "white",
            mew=1.15,
            ms=5.7,
            lw=1.15,
            label=label,
        )
        for (marker, fill, _), label in zip(markers.values(), labels[:-1])
    ]
    handles.append(
        Line2D([], [], marker="s", color=INK, ms=5.7, lw=1.15, label=labels[-1])
    )
    handles.append(Line2D([], [], color=MUTED, lw=0.9, ls=(0, (3, 3)), label="Chance"))
    return handles


def fig_information(task, falls):
    findfont("Times New Roman", fallback_to_default=False)
    fig = plt.figure(figsize=(11, 4.35))
    grid = fig.add_gridspec(
        1,
        4,
        left=0.168,
        right=0.988,
        top=0.765,
        bottom=0.36,
        width_ratios=[1.18, 0.83, 1, 1],
        wspace=0.10,
    )
    activity, closed, opened = [fig.add_subplot(grid[0, k]) for k in (0, 2, 3)]

    information_panel(activity, task, "accuracy", INFORMATION_METHODS, 0.2)
    n_activity = task.loc[task.method.eq("worn"), "people"].iat[0]
    activity.set_title(
        "Walking, turning, chair rise,\nTimed Up and Go, and standing",
        fontsize=12,
        pad=8,
    )
    activity.set_xlabel(f"Balanced accuracy\n{n_activity} participants", fontsize=13)
    methods = {m: INFORMATION_METHODS[m] for m in ("worn", "body", "routed")}
    for ax, cond, title in [
        (closed, "eyes_closed", "Eyes closed"),
        (opened, "eyes_open", "Eyes open"),
    ]:
        subset = falls[falls.condition == cond]
        information_panel(ax, subset, "auc", methods, 0.5, show_names=ax is closed)
        cohort = subset[subset.method == "worn"].iloc[0]
        ax.set_title(title, fontsize=14, pad=8)
        ax.set_xlabel(
            f"AUC\n{cohort.people} participants\n{cohort.with_falls} with ≥2 falls",
            fontsize=13,
        )
    fig.text(
        (activity.get_position().x0 + activity.get_position().x1) / 2,
        0.94,
        "Activity recognition",
        ha="center",
        fontsize=16,
    )
    fig.text(
        (closed.get_position().x0 + opened.get_position().x1) / 2,
        0.94,
        "Past fall history",
        ha="center",
        fontsize=16,
    )
    labels = [
        "Train on worn IMU, test on video-derived IMU",
        "Train on video-derived IMU, test on worn IMU",
        "Train and test on video-derived IMU features",
        "Train and test on worn IMU",
    ]
    handles = information_handles(labels)
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=3,
        fontsize=12,
        handletextpad=0.5,
        columnspacing=1.4,
    )
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "fig9_task_information.png")
    plt.close(fig)


FALL_PANELS = TASKS[:4] + [
    ("sway", "eyes_closed", "Sway, eyes closed"),
    ("sway", "eyes_open", "Sway, eyes open"),
    ("all", "all", "All movement features"),
]


def movement_fall_results(S):
    """Compare the three IMU sources on paired clips. The pooled panel requires data from every task condition."""
    global ex, DRAWS, SEED
    ex, DRAWS, SEED = S.ex, S.DRAWS, S.SEED
    raw = ex.clip_features(pd.read_pickle(ex.DIR / "features.pkl"))
    reference = S.DEFAULT_FIGS / "fig9_past_falls.csv"
    if reference.exists():
        sway = pd.read_csv(reference)
    else:
        fresh(9)
        sway = past_falls(raw)
    fallers = recurrent_fallers()
    sources = {"worn": "real", "body": "baseline", "routed": "routed"}
    matched = raw[raw.method.isin(sources.values())].pivot(
        index=["subject", "clip_id", *ex.KEYS], columns="method", values="value"
    )
    matched = (
        matched.reindex(columns=list(sources.values()))
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )
    people = matched.groupby(["subject", *ex.KEYS]).mean()
    units = [
        people.xs((task, condition), level=["task", "condition"])
        for task, condition, _ in FALL_PANELS[:-1]
    ]
    common = sorted(
        set.intersection(
            *(set(unit.index.get_level_values("subject")) for unit in units)
        )
    )
    all_features = people.loc[common].unstack(ex.KEYS)
    panels = [unit.unstack(ex.FEATURE_KEYS) for unit in units[:4]] + [all_features]
    rows = []
    for k, ((task, condition, _), panel) in enumerate(
        zip(FALL_PANELS[:4] + FALL_PANELS[-1:], panels)
    ):
        fresh(910 + k)
        labels = panel.index.isin(fallers)
        for method, source in sources.items():
            comparisons = [(WITHIN_SOURCE, source, source)]
            if method != "worn":
                comparisons += [
                    (WORN_TO_SOURCE, "real", source),
                    (SOURCE_TO_WORN, source, "real"),
                ]
            for direction, train, test in comparisons:
                auc, wins = pair_auc(panel[train], panel[test], labels, movement=True)
                lo, hi = auc_interval(wins)
                rows.append(
                    dict(
                        task=task,
                        condition=condition,
                        method=method,
                        direction=direction,
                        people=len(labels),
                        with_falls=int(labels.sum()),
                        auc=auc,
                        lower=lo,
                        upper=hi,
                    )
                )
    return pd.concat(
        [pd.DataFrame(rows), sway[sway.method.isin(sources)].assign(task="sway")],
        ignore_index=True,
    )


def fig_falls_by_task(falls, folder):
    findfont("Times New Roman", fallback_to_default=False)
    methods = {
        "worn": ("Real IMU features", INK),
        "body": ("Baseline model", BODY),
        "routed": ("Current pipeline", POSE),
    }
    markers = {d: INFORMATION_MARKERS[d] for d in (WORN_TO_SOURCE, WITHIN_SOURCE)}
    fig, axes = plt.subplots(2, 4, figsize=(10.8, 3.65))
    fig.subplots_adjust(
        left=0.165, right=0.985, bottom=0.15, top=0.93, wspace=0.16, hspace=0.46
    )
    for i, (task, condition, title) in enumerate(FALL_PANELS):
        ax = axes.flat[i]
        subset = falls[(falls.task == task) & (falls.condition == condition)]
        show_names = i % 4 == 0
        information_panel(
            ax, subset, "auc", methods, 0.5, show_names=show_names, markers=markers
        )
        if show_names:
            labels = ax.get_yticklabels()
            for label in labels:
                label.set_va("center")
            baseline = labels[1]
            baseline.set_va("bottom")
            ax.annotate(
                "(GVHMR_WIMUSIM)",
                baseline.get_position(),
                xycoords=baseline.get_transform(),
                xytext=(0, -1),
                textcoords="offset points",
                ha="right",
                va="top",
                fontsize=9.5,
                color=MUTED,
                annotation_clip=False,
            )
        ax.set_title(title, fontsize=14, pad=4)
    fig.supxlabel("ROC AUC", fontsize=13, y=0.02)
    labels = [
        "Real IMU → Virtual IMU",
        "Virtual IMU → Virtual IMU",
        "Real IMU → Real IMU",
    ]
    legend = axes.flat[-1]
    legend.set_axis_off()
    legend.legend(
        handles=information_handles(labels, markers),
        title="Train → Test",
        title_fontsize=12,
        loc="center left",
        fontsize=11.5,
        borderaxespad=0,
        handletextpad=0.5,
    )
    folder.mkdir(parents=True, exist_ok=True)
    falls.to_csv(folder / "recurrent_fall_classification.csv", index=False)
    save(fig, "recurrent_fall_classification", folder)


def distances(p, q):
    """Jensen-Shannon distance (base 2: 0 the same, 1 no overlap) and the shift of the distribution in decades
    (first Wasserstein distance on the log10 magnitude), rows of p against rows of q."""
    p, q = p / p.sum(-1, keepdims=True), q / q.sum(-1, keepdims=True)
    m = (p + q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = lambda a: np.where(a > 0, a * np.log2(a / m), 0.0).sum(-1)
        js = np.sqrt(np.clip((kl(p) + kl(q)) / 2, 0, 1))
    return js, np.abs(np.cumsum(p, -1) - np.cumsum(q, -1)).sum(-1) * 0.1


def fig_distribution(S, people):
    fresh(10)
    units = pd.read_csv(TABLES / "units.csv", dtype={"sensor": str})
    with np.load(TABLES / "distributions.npz") as z:
        hist, psd, edges, freq, sources = (
            z["histogram"].astype(float),
            z["spectrum"].astype(float),
            z["edges"],
            z["frequency"],
            [str(s) for s in z["sources"]],
        )
    assert len(units) == len(hist) and sources == S.SOURCES
    # One distribution per person, task, sensor and signal: the person's clips added up.
    keys = ["signal", "task", "condition", "sensor", "subject"]
    group = units.groupby(keys).ngroup().to_numpy()
    index = units.groupby(keys).size().index.to_frame(index=False)
    total = np.zeros((len(index), *hist.shape[1:]))
    has = np.zeros((len(index), len(sources)), bool)
    for u in range(len(units)):
        ok = np.isfinite(hist[u]).all(1)
        total[group[u], ok] += hist[u, ok]
        has[group[u]] |= ok
    methods = [s for s in sources if s != "worn"]
    rows = []
    for j, m in enumerate(sources):
        if m == "worn":
            continue
        js, shift = distances(total[:, 0], total[:, j])
        rows.append(
            index.assign(
                method=m,
                js=np.where(has[:, j], js, np.nan),
                shift_decades=np.where(has[:, j], shift, np.nan),
            )
        )
    # Reference: the worn IMU of another person in the same task, sensor and signal (median over the others).
    ref = np.full(len(index), np.nan)
    ref_shift = np.full(len(index), np.nan)
    for _, g in index.groupby(["signal", "task", "condition", "sensor"]):
        i = g.index.to_numpy()
        if len(i) > 1:
            js, shift = distances(total[i, 0][:, None, :], total[i, 0][None, :, :])
            off = ~np.eye(len(i), dtype=bool)
            ref[i] = [np.median(js[a][off[a]]) for a in range(len(i))]
            ref_shift[i] = [np.median(shift[a][off[a]]) for a in range(len(i))]
    rows.append(index.assign(method="another_person", js=ref, shift_decades=ref_shift))
    d = pd.concat(rows, ignore_index=True)
    out = []
    for value in ["js", "shift_decades"]:
        wide = (
            d.groupby(["signal", "task", "condition", "method", "subject"])[value]
            .median()
            .unstack("subject")
            .reindex(columns=people)
        )
        out.append(
            over_people(wide)
            .rename(
                columns={
                    "median": value,
                    "lower": value + "_lower",
                    "upper": value + "_upper",
                }
            )
            .drop(columns=[] if value == "js" else ["people"])
        )
    table = pd.concat(out, axis=1).reset_index()
    table["size_factor"] = 10**table.shift_decades
    table.insert(
        4,
        "name",
        table.method.map(NAMES | {"another_person": "Worn IMU of another person"}),
    )
    table.to_csv(FIGS / "fig10_distribution_distance.csv", index=False)

    look = [
        ("body", BODY, "o"),
        ("pose2imu_camera", POSE, "s"),
        ("vsmp_camera", VSMP, "^"),
        ("routed", ROUTER, "D"),
    ]
    centre = (edges[:-1] + edges[1:]) / 2

    def density(signal, task, cond, sensor, source):
        """Mean over people of each person's distribution (share of samples per decade)."""
        sel = (
            (index.signal == signal)
            & (index.task == task)
            & (index.condition == cond)
            & (index.sensor == sensor)
        ).to_numpy() & has[:, sources.index(source)]
        h = total[sel, sources.index(source)]
        return (h / h.sum(1, keepdims=True)).mean(0) / 0.1

    fig = plt.figure(figsize=(5.5, 4.0))
    grid = fig.add_gridspec(2, 6, height_ratios=[1, 1.25], hspace=0.62, wspace=0.5)
    for k, (task, cond, title, lim) in enumerate(
        [
            ("walk", "6min", "Walking", (-1.6, 1.4)),
            ("sit_to_stand", "5x", "Chair rise", (-2.2, 1.2)),
            ("sway", "eyes_closed", "Standing, eyes closed", (-3.3, 0.2)),
        ]
    ):
        ax = fig.add_subplot(grid[0, 2 * k : 2 * k + 2])
        for source, colour, lw in [
            ("body", BODY, 1.2),
            ("pose2imu_camera", POSE, 1.2),
            ("vsmp_camera", VSMP, 1.2),
            ("routed", ROUTER, 1.4),
            ("worn", INK, 1.5),
        ]:
            ax.plot(
                centre,
                density("Accelerometer", task, cond, "6360", source),
                color=colour,
                lw=lw,
                zorder={"worn": 5, "routed": 4}.get(source, 3),
            )
        ax.set_xlim(*lim)
        ax.set_ylim(0)
        ax.set_title(title, loc="left", pad=4)
        ax.set_yticks([])
        ticks = [v for v in (-3, -2, -1, 0, 1) if lim[0] <= v <= lim[1]]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{10.0**v:g}" for v in ticks])
        ax.spines["left"].set_visible(False)
        if k == 0:
            ax.set_ylabel("Share of samples")
        if k == 1:
            ax.set_xlabel(
                "Lumbar accelerometer, size of a sample (m/s², 0.1–6 Hz, log scale)"
            )
    y0 = np.arange(len(TASKS))[::-1].astype(float)
    lower = []
    for k, signal in enumerate(["Accelerometer", "Gyroscope"]):
        ax = fig.add_subplot(grid[1, 3 * k : 3 * k + 3])
        s = table[table.signal == signal].set_index(["task", "condition", "method"])
        ax.axhspan(-0.5, 1.5, color="#f1f1f1", lw=0, zorder=0)
        for y, (task, cond, _) in zip(y0, TASKS):
            r = s.loc[(task, cond, "another_person")]
            ax.plot(
                [r.js, r.js],
                [y - 0.4, y + 0.4],
                color=INK,
                lw=1.3,
                zorder=2,
                solid_capstyle="butt",
            )
            for j, (m, colour, marker) in enumerate(look):
                if (task, cond, m) in s.index and np.isfinite(
                    s.loc[(task, cond, m), "js"]
                ):
                    r = s.loc[(task, cond, m)]
                    yy = y + (1.5 - j) * 0.2
                    ax.plot(
                        [r.js_lower, r.js_upper],
                        [yy, yy],
                        color=colour,
                        lw=1.1,
                        zorder=3,
                    )
                    ax.plot(
                        r.js,
                        yy,
                        marker,
                        color=colour,
                        ms=4.2,
                        mec="white",
                        mew=0.5,
                        zorder=4,
                    )
        ax.set_yticks(y0)
        ax.set_yticklabels([n for *_, n in TASKS] if k == 0 else [], color=INK)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.55, len(TASKS) - 0.45)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_title(f"{signal}, all 15 sensors", loc="left", pad=4)
        lower.append(ax)
    handles = [
        Line2D([], [], color=INK, lw=1.5, label="Worn IMU"),
        *[
            Line2D(
                [],
                [],
                color=c,
                marker=k,
                ms=4.2,
                mec="white",
                mew=0.5,
                lw=1.2,
                label=NAMES[m],
            )
            for m, c, k in look
        ],
        Line2D(
            [],
            [],
            color=INK,
            lw=1.3,
            marker="|",
            ms=7,
            mew=1.3,
            ls="none",
            label="Worn IMU of another person",
        ),
    ]
    fig.text(
        (lower[0].get_position().x0 + lower[1].get_position().x1) / 2,
        lower[0].get_position().y0 - 0.062,
        "Distance to the worn distribution of sample sizes (Jensen–Shannon; 0 = the same, 1 = no overlap)",
        ha="center",
        va="top",
        fontsize=9,
        color=INK,
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        handletextpad=0.4,
        columnspacing=1.4,
        labelspacing=0.3,
    )
    save(fig, "fig10_distribution_match")

    # Supplement: where in frequency the virtual signal is wrong (lumbar sensor, median of people).
    gkeys = units[keys].apply(tuple, axis=1)
    fig, axes = plt.subplots(
        2, 2, figsize=(5.5, 3.5), sharex=True, gridspec_kw=dict(hspace=0.32, wspace=0.3)
    )
    record = []
    for i, signal in enumerate(["Accelerometer", "Gyroscope"]):
        for j, (task, cond, title) in enumerate(
            [
                ("walk", "6min", "Walking"),
                ("sway", "eyes_closed", "Standing, eyes closed"),
            ]
        ):
            ax = axes[i, j]
            sel = (
                (units.signal == signal)
                & (units.task == task)
                & (units.condition == cond)
                & (units.sensor == "6360")
            ).to_numpy()
            scale = 1.0 if signal == "Accelerometer" else (180 / np.pi) ** 2
            for source, colour, lw in [
                ("body", BODY, 1.2),
                ("pose2imu_camera", POSE, 1.2),
                ("vsmp_camera", VSMP, 1.2),
                ("routed", ROUTER, 1.4),
                ("worn", INK, 1.5),
            ]:
                p = (
                    pd.DataFrame(psd[sel, sources.index(source)] * scale)
                    .assign(subject=units.subject[sel].to_numpy())
                    .groupby("subject")
                    .mean()
                    .dropna()
                )
                line = p.median(0).to_numpy()
                if source == "worn":
                    floor = (
                        line[1:].min() / 1e3
                    )  # drawn last: three decades under the worn signal's lowest point
                ax.plot(
                    freq[1:],
                    line[1:],
                    color=colour,
                    lw=lw,
                    zorder={"worn": 5, "routed": 4}.get(source, 3),
                )
                record += [
                    dict(
                        signal=signal,
                        task=task,
                        condition=cond,
                        source=NAMES[source],
                        people=len(p),
                        frequency_hz=f,
                        power=v,
                    )
                    for f, v in zip(freq[1:], line[1:])
                ]
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(0.25, 16)
            ax.set_ylim(floor, None)
            ax.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16])
            ax.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8", "16"])
            ax.minorticks_off()
            ax.yaxis.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.axvline(6, color=MUTED, lw=0.6, ls=(0, (4, 3)), zorder=1)
            ax.set_title(f"{title}: lumbar {signal.lower()}", loc="left", pad=4)
            if j == 0:
                ax.set_ylabel(
                    "Power (m/s²)²/Hz"
                    if signal == "Accelerometer"
                    else "Power (°/s)²/Hz"
                )
            if i == 1:
                ax.set_xlabel("Frequency (Hz)")
    handles = [
        Line2D([], [], color=c, lw=1.4, label=n)
        for n, c in [
            ("Worn IMU", INK),
            ("3D body alone", BODY),
            ("POSE2IMU, camera only", POSE),
            ("VSMP-IMU, camera only", VSMP),
            ("Router", ROUTER),
        ]
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=5,
        handletextpad=0.4,
        columnspacing=1.1,
        handlelength=1.4,
    )
    save(fig, "figS_spectrum_worn_vs_virtual", SUPP)
    pd.DataFrame(record).to_csv(SUPP / "figS_spectrum_worn_vs_virtual.csv", index=False)
