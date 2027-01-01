"""Typeset PNG figures from aggregate results. No participant files or model dependencies."""

import argparse
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from study import FIG, FOLLOW, OUT, PRINCIPAL, REF

sys.path.insert(0, str(FOLLOW / "paper_figures"))
import labels
from layout import (
    BLUE,
    GRID,
    INK,
    MUTED,
    TEAL,
    Cell,
    canvas,
    fmt,
    interval,
    save,
    shade,
    table,
)
from matplotlib.lines import Line2D

EX = [REF, *PRINCIPAL["external"]]
AB = [REF, *PRINCIPAL["ablation"]]
SWAY = [
    REF,
    "htdref",
    "gravity",
    "translation",
    "raw_views",
    "one_view",
    "lk2",
    "at2",
    "htd_uniform_quiet_dn",
]
GATE = [REF, "slow", "fast", "short", "long", "low", "high", "htd_quiet_cont"]
LABEL = {
    REF: "Full pipeline",
    "gs_q": "SmoothNet",
    "hi_q": "IMUSim",
    "wham_q": "WHAM",
    "ws_q": "WHAM + SmoothNet",
    "wsi_q": "WHAM + SmoothNet + IMUSim",
    "gv_q": "No HTD-Refine",
    "htdref": "No sway correction",
    "gv": "Neither component",
    "gravity": "Gravity term only",
    "translation": "Translation term only",
    "raw_views": "No noise attenuation",
    "one_view": "Main view only",
    "lk2": "Lucas–Kanade, 0.1–2 Hz",
    "at2": "AllTracker, 0.1–2 Hz",
    "htd_uniform_quiet_dn": "Also track moving segments",
    "slow": "Speed < 0.04 m/s",
    "fast": "Speed < 0.06 m/s",
    "short": "Hold for 5 s",
    "long": "Hold for 15 s",
    "low": "Lumbar height > 0.40 H",
    "high": "Lumbar height > 0.50 H",
    "htd_quiet_cont": "Continuous weight",
    "matched_q": "Jerk-matched filter",
    "rout": "Per-sensor selection",
}
BRIEF = {
    REF: "Full",
    "gs_q": "SmoothNet",
    "hi_q": "IMUSim",
    "wham_q": "WHAM",
    "ws_q": "WHAM +\nSmoothNet",
    "wsi_q": "All three\nreplaced",
    "gv_q": "No HTD-\nRefine",
    "htdref": "No sway\ncorrection",
    "gv": "Neither",
}
COMPONENTS = {
    REF: ("GVHMR", "HTD-Refine", "WIMUSim"),
    "gs_q": ("GVHMR", "SmoothNet", "WIMUSim"),
    "hi_q": ("GVHMR", "HTD-Refine", "IMUSim"),
    "wham_q": ("WHAM", "Native", "WIMUSim"),
    "ws_q": ("WHAM", "SmoothNet", "WIMUSim"),
    "wsi_q": ("WHAM", "SmoothNet", "IMUSim"),
}


@lru_cache(None)
def data(panel, name):
    return pd.read_csv(OUT / panel / (name + ".csv"))


def lookup(panel, name, *key):
    return data(panel, name).set_index(list(key), verify_integrity=True).sort_index()


def highlight(row, m):
    return [Cell(str(v), "#e3f2ef", "#005b56") for v in row] if m == REF else row


def main_table(panel):
    groups = lookup(panel, "groups", "method", "group")
    wave = lookup(panel, "waves", "method", "signal", "region", "band")
    external = panel == "external"
    methods = EX if external else AB
    rows = []
    for m in methods:
        if external:
            row = list(COMPONENTS[m])
        else:
            row = ["On" if m in [REF, "htdref"] else "Off", "On" if m in [REF, "gv_q"] else "Off"]
        for g in ("all", "moving", "standing"):
            row += [fmt(groups.loc[m, g][k]) for k in ("rho", "icc")]
        acc = wave.loc[m, "acc", "trunk", "mid"]
        gyr = wave.loc[m, "gyr", "trunk", "mid"]
        row.extend([fmt(acc.r), fmt(acc.ratio, 2), fmt(gyr.r)])
        rows.append(highlight(row, m))
    heads = ["Body", "Refinement", "Simulator"] if external else ["HTD-Refine", "Sway\ncorrection"]
    i = len(heads)
    spans = [
        (i + j * 2, i + j * 2 + 2, f"{label} ({int(groups.loc[REF, g].entries)})")
        for j, (g, label) in enumerate([("all", "All"), ("moving", "Other tests"), ("standing", "Sway")])
    ]
    title = "01_replacements" if external else "03_factorial_ablation"
    table(
        FIG / title,
        heads + ["ρ", "ICC"] * 3 + ["Acc. r", "RMS ratio", "Gyro r"],
        rows,
        spans=spans + [(i + 6, i + 9, "Trunk and head, 1–3 Hz")],
        breaks=[1, 3] if external else [1],
        left=(0, 1, 2) if external else (),
        equal=[range(i, i + 6)],
        pad=6,
        row=26,
    )


def paired_plot(panel):
    external = panel == "external"
    methods = PRINCIPAL[panel]
    s = lookup(panel, "principal", "method", "metric")
    # Paired, simultaneous intervals. Keep the direction explicit on both axes.
    fig = canvas(754, 39 * len(methods) + 93)
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(
        left=0.301 if external else 0.227,
        right=0.98,
        top=1 - 38 / (39 * len(methods) + 93),
        bottom=52 / (39 * len(methods) + 93),
        wspace=0.135,
    )
    for ax, metric, title, color in zip(
        axes, ("rho", "r"), ("Ranking accuracy (ρ)", "Trunk and head acceleration (r)"), (TEAL, BLUE)
    ):
        frame = s.xs(metric, level="metric").loc[methods]
        pos = np.arange(len(frame))
        labels = [LABEL[m] for m in frame.index]
        step = 0.1 if frame.sim_hi.max() - frame.sim_lo.min() > 0.32 else 0.05
        start = min(-step, np.floor(frame.sim_lo.min() / step) * step)
        stop = max(step, np.ceil(frame.sim_hi.max() / step) * step)
        ticks = np.arange(start, stop + step / 2, step)
        if len(ticks) > 7:
            ticks = ticks[np.isclose(ticks / (2 * step), np.round(ticks / (2 * step)))]
        ax.set_xticks(
            ticks, ["0" if abs(x) < 1.0e-6 else f"{x:.2f}".rstrip("0").replace("-", "−") for x in ticks]
        )
        ax.set_xlim(start - 0.09 * step, stop + 0.09 * step)
        ax.set_yticks(pos, labels, color=INK, fontsize=14)
        ax.set_ylim(len(frame) - 0.53, -0.65)
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=0.6, color=GRID)
        ax.axvline(0, color=MUTED, lw=1.05)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_title(title, fontsize=15, weight="bold", pad=10)
        for y, r in enumerate(frame.itertuples()):
            ax.hlines(y + 0.11, r.sim_lo, r.sim_hi, lw=1.9, color=color)
            ax.vlines([r.sim_lo, r.sim_hi], y + 0.04, y + 0.18, color=color, lw=1)
            ax.scatter(r.delta, y + 0.11, s=57, color=color, edgecolor="white", zorder=3)
            txt = fmt(r.delta, 3, True)
            xp = np.clip(r.delta, start + 0.10 * (stop - start), stop - 0.10 * (stop - start))
            ax.text(
                xp,
                y - 0.18,
                txt,
                color=color,
                ha="center",
                va="center",
                size=12.5,
                bbox={"facecolor": "white", "pad": 0.35, "edgecolor": "none"},
            )
    fig.supxlabel("Full pipeline minus alternative, simultaneous 95% intervals", fontsize=14.5, y=0.022)
    save(fig, FIG / ("02_replacement_effects" if external else "04_ablation_effects"), tight=True)


def stance_tables():
    panel = "ablation"
    groups = lookup(panel, "groups", "method", "group")
    tasks = lookup(panel, "waves_task", "method", "signal", "region", "task", "band")
    active = data(panel, "activation")
    counts = active.pivot(index="method", columns="task", values="opened")
    rows = []
    for m in SWAY:
        r = groups.loc[m, "standing"]
        row = [LABEL[m], fmt(r.rho), fmt(r.icc)]
        for band in ("slow", "mid", "high"):
            v = tasks.loc[m, "acc", "trunk", "sway", band]
            row.extend([fmt(v.r), fmt(v.ratio, 2)])
        rows.append(highlight(row, m))
    spans = [(1, 3, "Sway measures")] + [
        (3 + 2 * j, 5 + 2 * j, label + " Hz") for j, label in enumerate(("0.1–1", "1–3", "3–6"))
    ]
    table(
        FIG / "05_standing_mechanisms",
        ["Sway correction", "ρ", "ICC"] + ["Acc. r", "RMS ratio"] * 3,
        rows,
        spans=spans,
        breaks=[1, 2, 4, 6, 8],
        pad=6,
        row=24,
    )
    rows = []
    for m in GATE:
        r = groups.loc[m, "standing"]
        row = [
            LABEL[m],
            int(counts.loc[m, "sway"]),
            int(counts.loc[m].sum() - counts.loc[m, "sway"]),
            fmt(r.rho),
            fmt(r.icc),
            fmt(groups.loc[m, "moving"].rho),
            fmt(groups.loc[m, "moving"].icc),
            fmt(tasks.loc[m, "acc", "trunk", "sway", "mid"].r),
        ]
        rows.append(highlight(row, m))
    table(
        FIG / "06_gate_sensitivity",
        ["Rule", "Sway", "Other tests", "ρ", "ICC", "ρ", "ICC", "Sway acc. r\n1–3 Hz"],
        rows,
        spans=[(1, 3, "Activated clips"), (3, 5, "Sway"), (5, 7, "Other tests")],
        breaks=[1, 3, 5, 7],
        pad=8,
        row=23,
    )


def component_effects():
    """The two additions conditional on the other component being present."""
    tasks = {
        "walk": "Walking",
        "tug": "TUG",
        "sit_to_stand": "Chair rises",
        "turn_360": "360° turn",
        "sway": "Sway",
    }
    features = lookup("ablation", "tasks", "task", "method")
    acc = lookup("ablation", "trunk_task_contrasts", "task", "signal", "band", "first", "second")
    fig = canvas(708, 198)
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.106, right=0.982, top=0.887, bottom=0.18, wspace=0.133)
    specs = [
        ("gv_q", TEAL, "o", "HTD-Refine", -0.16),
        ("htdref", BLUE, "s", "Sway correction", 0.16),
    ]
    handles = [
        Line2D([], [], color=c, marker=marker, markersize=7, label=label, lw=1.8)
        for _, c, marker, label, _ in specs
    ]
    fig.legend(
        handles=handles, ncol=2, loc="lower center", borderaxespad=0,
        handlelength=1.8, handletextpad=0.6, borderpad=0.15,
    )
    for ax, metric, title in zip(
        axes,
        ("rho", "icc", "r"),
        ("Ranking accuracy (Δρ)", "Accuracy of mobility measures (ΔICC)", "Acceleration (Δr, 1–3 Hz)"),
    ):
        ax.set_title(title, fontsize=14.5, weight="bold", pad=6)
        ax.set_yticks(np.arange(len(tasks)), list(tasks.values()), color=INK, fontsize=14)
        ax.set_ylim(len(tasks) - 0.56, -0.44)
        ax.set_axisbelow(True)
        ax.set_xticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5], ["−0.1", "0", "0.1", "0.2", "0.3", "0.4", "0.5"])
        ax.set_xlim(-0.12, 0.52)
        ax.grid(axis="x", lw=0.65, color=GRID)
        ax.axvline(0, color=MUTED, lw=1.0)
        ax.spines[["left", "bottom"]].set_visible(False)
        ax.tick_params(length=0, pad=4)
        for k, task in enumerate(tasks):
            for method, c, marker, _, shift in specs:
                if metric == "r":
                    d = acc.loc[task, "acc", "mid", REF, method]
                    point, lo, hi = d.delta, d.lo, d.hi
                else:
                    d = features.loc["walking" if task == "walk" else task, method]
                    point, lo, hi = (d[metric + "_delta" + s] for s in ("", "_lo", "_hi"))
                assert -0.12 < lo <= hi < 0.52
                y = k + shift
                ax.hlines(y, lo, hi, color=c, lw=1.9)
                ax.vlines([lo, hi], y - 0.07, y + 0.07, color=c, lw=1)
                ax.scatter(
                    point, y, color=c, marker=marker, s=46, edgecolor="white", linewidth=0.65, zorder=3
                )
    save(fig, FIG / "08_effects_by_task", tight=True)


def controlled(panel):
    external = panel == "external"
    if external:
        rows = [
            ("No added refinement", "GVHMR", "WHAM", "gv_q", "wham_q"),
            ("SmoothNet", "GVHMR", "WHAM", "gs_q", "ws_q"),
            ("GVHMR", "SmoothNet", "Native", "gs_q", "gv_q"),
            ("WHAM", "Native", "SmoothNet", "wham_q", "ws_q"),
            ("WHAM + SmoothNet", "WIMUSim", "IMUSim", "ws_q", "wsi_q"),
        ]
        wave = lookup(panel, "wave_contrasts", "region", "signal", "band", "first", "second")
    else:
        rows = [
            ("Stance branch", "On", "Off", REF, "htdref"),
            ("Gravity", "Included", "Omitted", REF, "translation"),
            ("Translation", "Included", "Omitted", REF, "gravity"),
            ("Attenuation", "On", "Off", REF, "raw_views"),
            ("No attenuation", "All views", "Main view", "raw_views", "one_view"),
            ("Lucas–Kanade", "0.1–6 Hz", "0.1–2 Hz", REF, "lk2"),
            ("0.1–2 Hz", "Lucas–Kanade", "AllTracker", "lk2", "at2"),
        ]
        wave = lookup(panel, "trunk_task_contrasts", "task", "signal", "band", "first", "second")
    feature = lookup(panel, "feature_contrasts", "group", "metric", "first", "second")
    content = []
    for setting, name_a, name_b, a, b in rows:
        f = feature.loc["all" if external else "standing", "rho", a, b]
        w = wave.loc["trunk" if external else "sway", "acc", "mid", a, b]
        content.append(
            [setting, name_a, name_b, *[interval((d.delta, d.lo, d.hi), 3, True) for d in (f, w)]]
        )
    table(
        FIG / "supplement" / (panel + "_controls"),
        ["Setting", "First", "Second", "Feature ρ", "Acceleration r, 1–3 Hz"],
        content,
        spans=[(3, 5, ("All tasks" if external else "Standing") + ", first minus second [95% CI]")],
        left=(0, 1, 2),
        breaks=[2, 4] if external else [1, 3, 5],
        pad=7,
        row=25,
    )


def magnitude(panel):
    methods = EX if panel == "external" else AB
    wave = lookup(panel, "waves", "method", "signal", "region", "band")
    rows = []
    for m in methods:
        row = [LABEL[m]]
        for signal in ["acc", "gyr"]:
            r = wave.loc[m, signal, "trunk", "mid"]
            row.extend([fmt(r.r), fmt(r.fixed), fmt(r.ratio, 2), fmt(r.rmse)])
        rows.append(highlight(row, m))
    table(
        FIG / "supplement" / (panel + "_signal_scales"),
        ["Change"] + ["r", "Fixed r", "RMS ratio", "RMSE"] * 2,
        rows,
        pad=6,
        breaks=[1],
        spans=[(1, 5, "Acceleration (m/s²), 1–3 Hz"), (5, 9, "Angular velocity (rad/s), 1–3 Hz")],
    )


def support():
    panel = "external"
    paired = lookup(panel, "pairwise_support", "method", "group", "metric")
    counts = lookup(panel, "availability", "method", "task")
    rows = []
    for m in EX[1:] + ["gv_q", "matched_q", "rout", "gv"]:
        s = paired.loc[m, "all", "rho"]
        a = paired.loc[m, "all", "icc"]
        n = counts.loc[m, "all"]
        name = LABEL[m] if m != "gv" else "GVHMR alone"
        rows.append(
            [
                name,
                int(s.entries),
                f"{int(n.paired_clip_keys):,}",
                fmt(s.reference),
                fmt(s.alternative),
                interval((s.delta, s.lo, s.hi), 3, True),
                fmt(a.reference),
                fmt(a.alternative),
            ]
        )
    table(
        FIG / "07_paired_support",
        [
            "Change",
            "Entries",
            "Clip–key\npairs",
            "Full",
            "Other",
            "Full minus other [95% CI]",
            "Full",
            "Other",
        ],
        rows,
        spans=[(3, 6, "Mean Spearman ρ"), (6, 8, "Mean ICC")],
        breaks=[5],
        row=25,
        pad=6,
    )


def coverage():
    counts = lookup("external", "availability", "method", "task")
    wave = lookup("external", "waves_task", "method", "task", "signal", "region", "band")
    tasks = ["all", *list(labels.TASK)]
    rows = []
    for m in EX + ["joint"]:
        joint = m == "joint"
        row = ["Shared by all" if joint else LABEL[m]]
        for task in tasks:
            n = counts.loc[REF if joint else m, task]
            v = n.common_clip_keys if joint else n.paired_clip_keys
            row.append(shade(100 * v / n.paper_clip_keys, 1, 100.0))
        for band in ["mid", "high"]:
            row.append("—" if joint else fmt(wave.loc[m, "walk", "gyr", "foot", band].ratio, 2))
        rows.append(row)
    heads = ["All", "Walk", "TUG", "360° turn", "Chair rise", "Standing"]
    heads = [f"{label}\n({int(counts.loc[REF, t].paper_clip_keys):,})" for t, label in zip(tasks, heads)]
    table(
        FIG / "09_feature_retention",
        ["Change", *heads, "1–3 Hz", "3–6 Hz"],
        rows,
        spans=[(1, 7, "Paper clip–key pairs retained (%)"), (7, 9, "Foot gyro RMS ratio")],
        breaks=[1, 3, 6],
        row=24,
        pad=6,
    )


def detail(panel):
    methods = EX if panel == "external" else AB
    groups = lookup(panel, "groups", "method", "group")
    for metric in ["rho", "icc"]:
        rows = []
        for m in methods:
            row = [LABEL[m]]
            for g in ("all", "moving", "standing"):
                v = groups.loc[m, g]
                row.append(interval((v[metric], v[metric + "_lo"], v[metric + "_hi"])))
            rows.append(highlight(row, m))
        table(
            FIG / "supplement" / (panel + "_" + metric),
            ["Change", "All features", "Moving tasks", "Standing"],
            rows,
            spans=[(1, 4, "Mean " + labels.METRIC[metric] + " [95% CI]")],
            breaks=[1],
            row=25,
            pad=7,
        )
        entries = data(panel, "entries")
        for moving in (True, False):
            rows, breaks = [], []
            for g, condition in labels.CONDITION.items():
                if g.startswith("sway") == moving:
                    continue
                breaks.append(len(rows))
                for f, title in labels.FEATURE.items():
                    e = entries[(entries.group == g) & (entries.feature == f)].set_index("method")
                    if e.empty:
                        continue
                    first = e.loc[REF]
                    support = (
                        "—"
                        if first.n == 0
                        else str(int(first.n))
                        if first.n == first.n_max
                        else f"{int(first.n)}–{int(first.n_max)}"
                    )
                    rows.append(
                        [
                            condition if len(rows) == breaks[-1] else "",
                            title,
                            support,
                            *[shade(e.loc[m, metric]) for m in methods],
                        ]
                    )
            name = panel + "_" + ("moving" if moving else "standing") + "_" + metric
            table(
                FIG / "supplement" / name,
                ["Task" if moving else "Condition", "Feature", "n", *[BRIEF[m] for m in methods]],
                rows,
                spans=[(3, len(methods) + 3, labels.METRIC[metric])],
                left=(0, 1),
                group_col=0,
                breaks=breaks,
                size=13,
                row=21,
                pad=5.5,
            )


def spectra(panel):
    methods = EX if panel == "external" else AB
    w = lookup(panel, "waves", "signal", "region", "band", "method")
    t = lookup(panel, "waves_task", "signal", "task", "region", "band", "method")
    for sig, label in labels.SIGNAL.items():
        rows, breaks = [], []
        for key, group in [*labels.REGION.items(), *labels.TASK.items()]:
            breaks.append(len(rows))
            for band in ["slow", "mid", "high"]:
                cells = [group if band == "slow" else "", labels.BAND[band]]
                for m in methods:
                    point = (
                        w.loc[sig, key, band, m]
                        if key in labels.REGION
                        else t.loc[sig, key, "trunk", band, m]
                    )
                    cells.append(shade(point.r))
                rows.append(cells)
        table(
            FIG / "supplement" / (panel + "_" + sig + "_bands"),
            ["Region or task", "Hz", *[BRIEF[m] for m in methods]],
            rows,
            spans=[(2, len(methods) + 2, label + " correlation with worn IMUs (r)")],
            breaks=breaks,
            group_col=0,
            row=22,
            pad=7,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", choices=["external", "ablation"])
    args = parser.parse_args()
    for panel in [args.panel] if args.panel else ["external", "ablation"]:
        main_table(panel)
        paired_plot(panel)
        if panel == "ablation":
            stance_tables()
            component_effects()
        else:
            support()
            coverage()
        controlled(panel)
        magnitude(panel)
        spectra(panel)
        detail(panel)
