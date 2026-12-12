"""Figure 4 (what the router does) from the AllTracker router run, stage11/four_sized_sensor_alltracker.

Same design as the LK figure (four candidates, one choice per sensor, error = waveform + size, the 34
evaluation people). One case = one sensor in one clip, ACCELEROMETER AND GYROSCOPE TOGETHER, as the router
decides: its error for a candidate is the accelerometer error plus the gyroscope error (a sensor with only one
scored signal type keeps that one), and "another candidate was better" compares these sums.
(The first drawings of 10 Dec used the accelerometer alone; see fig4_lk_vs_alltracker.csv for both trackers.)

  left    share of cases given to each candidate, per task
  top     where the cases of each task lie on the movement axis (line = the ranges holding 95 % of that task's cases)
  middle  share of all cases (%) that fall in each movement range
  bottom  lines version: share the router took off the 3D body, and share for which another candidate was really
          better (needs the worn IMU); shaded = gain the router leaves unused.
          split version: each case in one of four groups, stacked to 100 %.
Movement = RMS of the sensor's position on the 3D body, 0.1-4 Hz (the four Stage 7 bands together), in mm.

Output in main_figures/alltracker/: fig4_router_choices.png/.pdf (lines), router_choices_by_task_and_movement.png/.pdf,
fig4_candidate_shares.csv, fig4_leaving_by_movement.csv, fig4_decisions_by_movement.csv, and
fig4_lk_vs_alltracker.csv (both runs, computed here the same way).

Run from method1_fixed/ after stage11/experiment.py --four --sized --sensor --tracker=alltracker --tracks=...:

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ../../../../.venv/bin/python -B main_figures/plot_tracker_route_choices.py
"""

from study_paths import FIGURE_OUTPUT

from study_paths import FIGURE_OUTPUT

from study_paths import FUSION_CACHE

import json, sys
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

HERE = Path(__file__).resolve().parent
OUT = FIGURE_OUTPUT / "alltracker"
sys.argv = [
    sys.argv[0],
    "none",
]  # make_figures reads its figure list from the command line when loaded
spec = spec_from_file_location(
    "make_figures", HERE / "summarize_baseline_experiments.py"
)
mf = module_from_spec(spec)
spec.loader.exec_module(mf)
pd, np, plt = mf.pd, mf.np, mf.plt
INK, MUTED, GRID, BODY, ROUTER, TRACKS, TILT = (
    mf.INK,
    mf.MUTED,
    mf.GRID,
    mf.BODY,
    mf.ROUTER,
    mf.TRACKS,
    mf.TILT,
)

LK = FUSION_CACHE / "stage11/four_sized_sensor"
ALL = FUSION_CACHE / "stage11/four_sized_sensor_alltracker"
assert json.loads((ALL / "protocol.json").read_text())["tracker"] == "alltracker"
people = lambda d: sorted(
    pd.read_csv(d / "units.csv.gz", usecols=["subject", "cohort"])
    .query("cohort=='evaluation'")
    .subject.unique()
)
assert people(ALL) == people(LK), "the two runs must judge the same people"

EDGES = np.array(
    [1e-5, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 10]
)  # metres
LABELS = [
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
PATHS = [
    "body",
    "tracks",
    "frozen",
    "standing",
]  # route index -> candidate (stage11 PATHS)
NAMES = [
    ("3D body alone", BODY),
    ("Tracks correcting the body", ROUTER),
    ("Tracks on a fixed body", TRACKS),
    ("Gravity from tilt", TILT),
]
# Every case in exactly one group, so the four add up to 100 % in each range. 'Better' = smaller error against the worn
# sensor (the router's own error, waveform + size, summed over the sensor's accelerometer and gyroscope).
LEFT, LEFT_LIGHT, LEFT_HATCH = (
    "#f2a600",
    "#fbdc8e",
    "#c98a00",
)  # next free slot of the validated order (yellow): not a candidate colour
DECISIONS = [
    ("Left the 3D body, it helped", LEFT, None, None),
    ("Left the 3D body, it was worse", LEFT_LIGHT, LEFT_HATCH, "////"),
    ("Kept the 3D body, another was better", "#dcdcdc", BODY, "\\\\\\\\"),
    ("Kept the 3D body, it was best", BODY, None, None),
]


def cases(design):
    """One row per sensor and clip (evaluation people): the router's one choice, the summed error of each candidate."""
    routes = pd.read_csv(design / "routes.csv.gz", dtype={"sensor": str})
    units = pd.read_csv(
        design / "units.csv.gz",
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
            *["L_" + q for q in PATHS],
        ],
    )
    u = units.merge(
        routes[mf.ex.UNIT + ["route"]], on=mf.ex.UNIT, validate="one_to_one"
    ).query("cohort=='evaluation'")
    key = ["clip_id", "sensor"]
    assert (u.groupby(key).route.nunique() == 1).all(), (
        "the router makes one choice per sensor"
    )
    assert (u.groupby(key).mv.nunique() == 1).all(), (
        "movement is a property of the sensor in the clip"
    )
    c = (
        u.groupby(key)
        .agg(
            subject=("subject", "first"),
            task=("task", "first"),
            condition=("condition", "first"),
            mv=("mv", "first"),
            route=("route", "first"),
            signals=("signal", "size"),
            **{"L_" + q: ("L_" + q, "sum") for q in PATHS},
        )
        .reset_index()
    )
    c["route_perfect"] = c[["L_" + q for q in PATHS]].to_numpy(float).argmin(1)
    return c.assign(
        bin=pd.cut(
            c.mv, np.log10(EDGES), labels=LABELS
        ),  # `mv` is log10 of the movement in metres
        group=c.task.map({"sway": "Standing", "sit_to_stand": "Chair rise"}).fillna(
            "Walking, turn, TUG"
        ),
    )


def middle_95(counts):
    """First and last movement range of the ranges that hold the middle 95 % of a task group's cases."""
    c = np.cumsum(counts) / counts.sum()
    return int(np.argmax(c > 0.025)), int(np.argmax(c >= 0.975))


def summary(u):
    """The numbers of every panel: shares per task, cases per range, the two lines, the four groups."""
    shares = pd.DataFrame(
        {
            title: [(g.route == j).mean() for j in range(4)]
            for task, cond, title in mf.TASKS
            for g in [u[(u.task == task) & (u.condition == cond)]]
        }
    ).T
    shares = shares.set_axis([p[0] for p in NAMES], axis=1).assign(
        sensors=[len(u[(u.task == t) & (u.condition == c)]) for t, c, _ in mf.TASKS]
    )
    table = pd.crosstab(u.bin, u.group).reindex(
        index=LABELS, columns=GROUPS, fill_value=0
    )
    lines = u.groupby("bin", observed=False).agg(
        off=("route", lambda r: (r != 0).mean()),
        best=("route_perfect", lambda r: (r != 0).mean()),
    )
    L = u[["L_" + q for q in PATHS]].to_numpy(float)
    i = np.arange(len(u))
    left, picked = u.route.to_numpy() != 0, L[i, u.route.to_numpy(int)]
    kind = np.select(
        [left & (picked < L[:, 0]), left, u.route_perfect.to_numpy() != 0], [0, 1, 2], 3
    )
    split = (
        pd.crosstab(u.bin, kind, normalize="index")
        .reindex(index=LABELS, columns=range(4), fill_value=0)
        .set_axis([d[0] for d in DECISIONS], axis=1)
    )
    total = table.sum(1)
    assert np.allclose(split.sum(1), 1) and np.allclose(
        split.iloc[:, :2].sum(1), lines.off
    )
    return dict(
        shares=shares,
        table=table,
        lines=lines,
        split=split.assign(cases=total, cases_percent=100 * total / total.sum()),
    )


def draw(u, out, split=False):
    S = summary(u)
    fig = plt.figure(figsize=(5.5, 2.75))
    gs = fig.add_gridspec(
        3,
        2,
        width_ratios=[1.15, 1],
        height_ratios=[0.62, 0.72, 1.9],
        wspace=0.34,
        hspace=0.14,
    )
    a = fig.add_subplot(gs[:, 0])
    s = fig.add_subplot(gs[0, 1])
    n = fig.add_subplot(gs[1, 1], sharex=s)
    b = fig.add_subplot(gs[2, 1], sharex=s)

    # Left: share of cases given to each candidate, per task (as make_figures.router_choices).
    shares = S["shares"][[p[0] for p in NAMES]]
    y = np.arange(len(shares))[::-1]
    left = np.zeros(len(shares))
    for name, colour in NAMES:
        w = shares[name].to_numpy()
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
        bbox_to_anchor=(0.33, -0.2),
        ncol=2,
        handlelength=1,
        handletextpad=0.4,
        columnspacing=1.1,
    )

    x = np.arange(len(LABELS))
    table = S["table"]
    # Top: where each task group lies on the movement axis.
    for row, group in enumerate(GROUPS):
        lo, hi = middle_95(table[group].to_numpy())
        s.plot(
            [lo - 0.35, hi + 0.35],
            [row, row],
            color=MUTED,
            lw=2.2,
            solid_capstyle="round",
        )
        if group == "Standing":
            s.text(
                hi + 0.6, row, group, ha="left", va="center", fontsize=7.5, color=INK
            )
        else:
            s.text(
                lo - 0.6, row, group, ha="right", va="center", fontsize=7.5, color=INK
            )
    s.set_ylim(len(GROUPS) - 0.4, -0.6)
    s.axis("off")
    # Middle: share of all cases that fall in each range.
    percent = S["split"].cases_percent
    n.bar(x, percent, width=0.72, color="#c4c4c4", edgecolor="none")
    n.set_ylabel(f"Cases (%,\nof {len(u):,})", fontsize=7.5)
    n.set_ylim(0, 1.08 * percent.max())
    n.set_yticks([0, 20, 40])
    n.yaxis.grid(True, color=GRID, lw=0.6)
    n.set_axisbelow(True)
    n.tick_params(axis="x", labelbottom=False, length=0)
    # Bottom.
    g = S["lines"]
    if split:
        bottom = np.zeros(len(x))
        for name, colour, hatch_colour, hatch in DECISIONS:
            w = 100 * S["split"][name].to_numpy()
            b.bar(
                x,
                w,
                bottom=bottom,
                width=0.72,
                color=colour,
                edgecolor=hatch_colour or "none",
                hatch=hatch,
                linewidth=0,
                label=name,
            )
            bottom += w
    else:
        gap = (g.best > g.off).to_numpy()
        b.fill_between(
            x,
            100 * g.off,
            100 * g.best,
            where=gap,
            interpolate=True,
            color=ROUTER,
            alpha=0.12,
            lw=0,
            zorder=1,
        )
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
            label="Another candidate was better",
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
            label="Router left the 3D body",
        )
        b.text(
            8.0, 11, "Gain not used", ha="center", va="center", fontsize=7.5, color=INK
        )
    b.set_xticks(x[:-1:2] + 0.5)
    b.set_xticklabels([f"{1000 * e:g}" for e in EDGES[1:-1:2]])
    b.set_xticks(x[1:-1:2] + 0.5, minor=True)  # range edges: 1, 4, 16, 64, 256 mm
    b.set_ylim(0, 104)
    b.set_yticks([0, 50, 100])
    b.set_xlim(-0.6, len(LABELS) - 0.4)
    b.set_xlabel("Sensor movement in the clip (mm)")
    b.set_ylabel("Cases in the range (%)", fontsize=7.5)
    b.yaxis.grid(True, color=GRID, lw=0.6)
    b.set_axisbelow(True)
    handles, names = b.get_legend_handles_labels()
    pa, pb = (
        a.get_position(),
        b.get_position(),
    )  # the right legend's top level with the left legend's top
    if (
        split
    ):  # left-aligned under the right panel, so it never runs into the left legend
        b.legend(
            handles,
            names,
            loc="upper left",
            bbox_to_anchor=(pb.x0 - 0.04, pa.y0 - 0.2 * pa.height),
            bbox_transform=fig.transFigure,
            ncol=1,
            handlelength=1.6,
            labelspacing=0.3,
        )
    else:
        b.legend(
            handles[::-1],
            names[::-1],
            loc="upper center",
            bbox_to_anchor=((pb.x0 + pb.x1) / 2, pa.y0 - 0.2 * pa.height),
            bbox_transform=fig.transFigure,
            ncol=1,
            handlelength=1.6,
            labelspacing=0.3,
        )
    fig.align_ylabels([n, b])
    out.mkdir(exist_ok=True)
    mf.save(
        fig,
        "router_choices_by_task_and_movement" if split else "router_choices_by_task",
        out,
    )
    return S


u = cases(ALL)
print(
    f"{len(u):,} cases (sensor in a clip); {int((u.signals == 1).sum())} with only one scored signal type",
    flush=True,
)
S = draw(u, OUT)
draw(u, OUT, split=True)
S["shares"].to_csv(OUT / "fig4_candidate_shares.csv")
S["lines"].join(S["table"].add_prefix("cases_")).to_csv(
    OUT / "fig4_leaving_by_movement.csv"
)
S["split"].to_csv(OUT / "fig4_decisions_by_movement.csv")

# Both runs side by side, computed the same way here.
K = summary(cases(LK))
rows = []
for panel, key in [
    ("left", "shares"),
    ("right lines", "lines"),
    ("right split", "split"),
]:
    lk, at = K[key], S[key]
    rows += [
        dict(
            panel=panel,
            row=r,
            column=c,
            lucas_kanade=lk.loc[r, c],
            alltracker=at.loc[r, c],
        )
        for r in lk.index
        for c in lk.columns
    ]
pd.DataFrame(rows).to_csv(OUT / "fig4_lk_vs_alltracker.csv", index=False)
print("saved alltracker/fig4_lk_vs_alltracker.csv", flush=True)
