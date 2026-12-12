"""Supplementary figure: what the router chooses, from the PAPER run (paper_alltracker, the run the report describes).

The earlier Figure 4 (alltracker/fig4_router_choices_split, plot_tracker_route_choices.py) came from stage11/four_sized_sensor_alltracker:
one choice per sensor, waveform + size error, 237 clips, 34 people. The report describes the paper run instead:
one choice for the accelerometer and one for the gyroscope at each sensor (Eq. 1, r_{s,m}), trained on the waveform
error alone, 1,000 clips of 35 held-out people. This script draws the same figure from that run, with the report's words.

Inputs (read only; the paper session owns this folder):
  /Data/zkavian/reconstruct_sensors_by_camera/outputs/paper_alltracker/routes.csv.gz   the router's choices
  /Data/zkavian/reconstruct_sensors_by_camera/outputs/paper_alltracker/work/<clip>.pkl (signals, router inputs, errors)
    errors L_<method> = 1 - share of worn-signal energy explained, 0.1-6 Hz, held-out half, clipped to [0, 2]
    (the router's training target, paper/model.py); `mv` = log10 of the sensor's movement on the 3D body in metres
    (RMS over the four 0.1-4 Hz bands, the router's "amount of body motion").

Panels
  left, two panels  share of the router's choices given to each method, per task, accelerometer and gyroscope
  right             each choice (sensor, signal, clip) with a worn-IMU error, against the amount of body motion:
                    switched away from body motion alone (error lower / higher than body motion alone), or kept it
                    (another method had a lower error / body motion alone had the lowest). Top: range holding the middle 95 % of each task's choices.
One choice = one signal type at one sensor in one clip. Evaluation people only (each routed by a model that never saw them).

Run from method1_fixed/:  ../../../../.venv/bin/python -B main_figures/plot_waveform_router_choices.py
Output: main_figures/paper_router_choices/ (figS_router_choices.png/.pdf + the numbers as CSV).
"""

from study_paths import FIGURE_OUTPUT

from study_paths import FIGURE_OUTPUT

from study_paths import PAPER_OUTPUT

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from feature_families import PLOT_STYLE

HERE = Path(__file__).resolve().parent
RUN = PAPER_OUTPUT
OUT = FIGURE_OUTPUT / "waveform_router_choices"
plt.rcParams.update(PLOT_STYLE)

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Same colours as every other report figure (validated set in summarize_baseline_experiments.py: BODY, ROUTER, TRACKS, TILT).
PATHS = [
    "body",
    "tracks",
    "frozen",
    "tilt",
]  # paper/model.py order = the report's methods 1-4
METHODS = [
    ("3D body alone", "#8c8c8c"),
    (
        "Tracks correcting the body",
        "#257de0",
    ),  # names as in alltracker/fig4 (user, 10 Dec)
    ("Tracks on a fixed body", "#f47230"),
    ("Gravity from tilt", "#00b894"),
]
TASKS = [
    ("walk", "6min", "Walking"),
    ("turn_360", "1x", "360° turn"),
    ("sit_to_stand", "5x", "Chair rise"),
    ("tug", "3m_walkway", "TUG"),
    ("sway", "eyes_open", "Standing, eyes open"),
    ("sway", "eyes_closed", "Standing, eyes closed"),
]
SIGNALS = ["Accelerometer", "Gyroscope"]
EDGES = np.array(
    [1e-5, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 10]
)  # metres
BINS = [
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
GROUPS = ["Standing", "Chair rise", "Walking, turn, TUG"]
SWITCH, SWITCH_LIGHT, SWITCH_EDGE = (
    "#f2a600",
    "#fbdc8e",
    "#c98a00",
)  # not a method colour: "left method 1" for any of 2-4
OUTCOMES = [
    ("Left the 3D body, it helped", SWITCH, None, None),
    ("Left the 3D body, it was worse", SWITCH_LIGHT, SWITCH_EDGE, "////"),
    ("Kept the 3D body, another was better", "#dcdcdc", "#8c8c8c", "\\\\\\\\"),
    ("Kept the 3D body, it was best", "#8c8c8c", None, None),
]


def load():
    routes = pd.read_csv(RUN / "routes.csv.gz", dtype={"sensor": str}).query(
        "cohort == 'evaluation'"
    )
    assert routes.subject.nunique() == 35 and routes.clip_id.nunique() == 1000
    assert routes.groupby(["clip_id", "sensor", "signal"]).size().eq(1).all(), (
        "one choice per signal type and sensor"
    )
    design, errors = [], []
    for clip in sorted(routes.clip_id.unique()):
        with open(RUN / "work" / f"{clip}.pkl", "rb") as f:
            _, x, losses = pickle.load(f)
        design.append(x[["sensor", "mv"]].assign(clip_id=clip))
        errors.append(losses.assign(clip_id=clip))
    design, errors = (
        pd.concat(design, ignore_index=True),
        pd.concat(errors, ignore_index=True),
    )
    c = routes.merge(
        errors, on=["clip_id", "sensor", "signal"], how="inner", validate="one_to_one"
    ).merge(design, on=["clip_id", "sensor"], how="left", validate="many_to_one")
    return routes, c


def outcomes(c):
    """Each choice with a worn-IMU error in one of four groups (adds to 100 % in every movement range)."""
    L = c[["L_" + q for q in PATHS]].to_numpy(float)
    chosen = c.pathway.map(PATHS.index).to_numpy()
    picked = L[np.arange(len(c)), chosen]
    switched = chosen != 0
    another_lower = L[:, 1:].min(1) < L[:, 0]
    kind = np.select(
        [switched & (picked < L[:, 0]), switched, another_lower], [0, 1, 2], 3
    )
    return c.assign(
        kind=kind,
        tie=switched & (picked == L[:, 0]),
        bin=pd.cut(c.mv, np.log10(EDGES), labels=BINS),
        group=c.task.map({"sway": "Standing", "sit_to_stand": "Chair rise"}).fillna(
            "Walking, turn, TUG"
        ),
    )


def shares(routes):
    rows = []
    for task, cond, title in TASKS:
        for sig in SIGNALS:
            g = routes[
                (routes.task == task)
                & (routes.condition == cond)
                & (routes.signal == sig)
            ]
            rows.append(
                dict(task=title, signal=sig, choices=len(g))
                | {m[0]: (g.pathway == q).mean() for q, m in zip(PATHS, METHODS)}
            )
    return pd.DataFrame(rows)


def middle_95(counts):
    c = np.cumsum(counts) / counts.sum()
    return int(np.argmax(c > 0.025)), int(np.argmax(c >= 0.975))


def draw(S, c):
    fig = plt.figure(figsize=(6.3, 2.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.25)
    left = outer[0].subgridspec(1, 2, wspace=0.1)
    right = outer[1].subgridspec(3, 1, height_ratios=[0.62, 0.72, 1.9], hspace=0.14)
    axes = [fig.add_subplot(left[0])]
    axes.append(fig.add_subplot(left[1], sharey=axes[0]))
    top, hist, bars = (
        fig.add_subplot(right[0]),
        fig.add_subplot(right[1]),
        fig.add_subplot(right[2]),
    )

    # Left: share of the router's choices per method, per task, one panel per signal type.
    y = np.arange(len(TASKS))[::-1]
    for ax, sig in zip(axes, SIGNALS):
        g = S[S.signal == sig].set_index("task").loc[[t[2] for t in TASKS]]
        start = np.zeros(len(g))
        for name, colour in METHODS:
            w = g[name].to_numpy()
            ax.barh(
                y,
                w,
                left=start,
                height=0.66,
                color=colour,
                edgecolor="white",
                linewidth=1,
            )
            for yi, s0, wi in zip(y, start, w):
                if wi >= 0.12:
                    ax.text(
                        s0 + wi / 2,
                        yi,
                        f"{100 * wi:.0f}",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color=INK,
                    )
            start += w
        ax.set_title(sig, pad=3)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(
            ["0", "50", "100"] if sig == SIGNALS[0] else ["", "50", "100"]
        )  # no '1000' where the panels meet
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([t[2] for t in TASKS], color=INK)
    plt.setp(axes[1].get_yticklabels(), visible=False)
    p0, p1 = axes[0].get_position(), axes[1].get_position()
    fig.text(
        (p0.x0 + p1.x1) / 2,
        p0.y0 - 0.12,
        "Sensors routed to each candidate (%)",
        ha="center",
        va="top",
    )

    # Right top: where the choices of each task lie on the body-motion axis.
    x = np.arange(len(BINS))
    table = pd.crosstab(c.bin, c.group).reindex(
        index=BINS, columns=GROUPS, fill_value=0
    )
    for row, group in enumerate(GROUPS):
        lo, hi = middle_95(table[group].to_numpy())
        top.plot(
            [lo - 0.35, hi + 0.35],
            [row, row],
            color=MUTED,
            lw=2.2,
            solid_capstyle="round",
        )
        if group == "Standing":
            top.text(
                hi + 0.6, row, group, ha="left", va="center", fontsize=7.5, color=INK
            )
        else:
            top.text(
                lo - 0.6, row, group, ha="right", va="center", fontsize=7.5, color=INK
            )
    top.set_ylim(len(GROUPS) - 0.4, -0.6)
    top.axis("off")
    # Right middle: share of all cases that fall in each range (as in the earlier figure).
    count = table.sum(1)
    percent = 100 * count / count.sum()
    hist.bar(x, percent, width=0.72, color="#c4c4c4", edgecolor="none")
    hist.set_ylabel(f"Cases (%,\nof {int(count.sum()):,})", fontsize=7.5)
    hist.set_ylim(0, 1.08 * percent.max())
    hist.set_yticks([0, 35, 70])
    hist.yaxis.grid(True, color=GRID, lw=0.6)
    hist.set_axisbelow(True)
    hist.tick_params(axis="x", labelbottom=False, length=0)
    # Right bottom: outcome of the choices in each range, against the worn IMU.
    split = pd.crosstab(c.bin, c.kind, normalize="index").reindex(
        index=BINS, columns=range(4), fill_value=0
    )
    base = np.zeros(len(x))
    for k, (name, colour, edge, hatch) in enumerate(OUTCOMES):
        w = 100 * split[k].to_numpy()
        bars.bar(
            x,
            w,
            bottom=base,
            width=0.72,
            color=colour,
            edgecolor=edge or "none",
            hatch=hatch,
            linewidth=0,
        )
        base += w
    for ax in (top, hist, bars):
        ax.set_xlim(-0.6, len(BINS) - 0.4)
    bars.set_xticks(x[:-1:2] + 0.5)
    bars.set_xticklabels([f"{1000 * e:g}" for e in EDGES[1:-1:2]])
    bars.set_xticks(x[1:-1:2] + 0.5, minor=True)
    bars.set_ylim(0, 104)
    bars.set_yticks([0, 50, 100])
    bars.yaxis.grid(True, color=GRID, lw=0.6)
    bars.set_axisbelow(True)
    bars.set_ylabel("Cases in the range (%)", fontsize=7.5)
    bars.set_xlabel("Sensor movement in the clip (mm)")
    fig.align_ylabels([hist, bars])

    # Legends as in the earlier figure: candidates in two columns, the four outcomes in one column.
    fig.legend(
        [Patch(color=col) for _, col in METHODS],
        [n for n, _ in METHODS],
        loc="upper left",
        bbox_to_anchor=(p0.x0 - 0.17, p0.y0 - 0.2),
        ncol=2,
        handlelength=1,
        handletextpad=0.4,
        columnspacing=1.1,
    )
    pb = bars.get_position()
    fig.legend(
        [
            Patch(facecolor=col, edgecolor=e or "none", hatch=h, linewidth=0)
            for _, col, e, h in OUTCOMES
        ],
        [o[0] for o in OUTCOMES],
        loc="upper left",
        bbox_to_anchor=(pb.x0 - 0.04, p0.y0 - 0.2),
        ncol=1,
        handlelength=1.6,
        labelspacing=0.3,
    )
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"figS_router_choices.{ext}")
    plt.close(fig)
    return table, split


routes, c = load()
c = outcomes(c)
S = shares(routes)
missing = int(c.mv.isna().sum())
print(
    f"{len(routes):,} choices of 35 evaluation people; {len(c):,} with a worn-IMU error; "
    f"{missing} of these without body-motion input (no track support, kept body motion alone) are not on the right; "
    f"{int(c.tie.sum())} switches with an error equal to body motion alone (counted as higher)",
    flush=True,
)
c = c[c.mv.notna()]
table, split = draw(S, c)
S.to_csv(OUT / "router_choice_shares.csv", index=False)
(
    split.set_axis([o[0] for o in OUTCOMES], axis=1)
    .mul(100)
    .round(1)
    .assign(choices=table.sum(1), **{f"choices_{g}": table[g] for g in GROUPS})
    .to_csv(OUT / "router_outcomes_by_body_motion.csv")
)
by_signal = (
    c.groupby(["signal", "bin"], observed=False)
    .kind.value_counts(normalize=True)
    .unstack(fill_value=0)
    .mul(100)
    .round(1)
)
by_signal.set_axis([o[0] for o in OUTCOMES][: by_signal.shape[1]], axis=1).to_csv(
    OUT / "router_outcomes_by_body_motion_per_signal.csv"
)
print(S.round(3).to_string(index=False))
print(
    split.mul(100)
    .round(1)
    .set_axis(["left_helped", "left_worse", "kept_another_better", "kept_best"], axis=1)
    .assign(n=table.sum(1))
    .to_string()
)
print("saved", OUT.relative_to(HERE), flush=True)
