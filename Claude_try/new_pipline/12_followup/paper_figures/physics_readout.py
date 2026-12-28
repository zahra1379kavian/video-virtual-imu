"""Figures for the physics term and the pooled read-out (28 Dec 2026), from the aggregate CSVs in 12_followup.

From the repository root:
    python Claude_try/new_pipline/12_followup/paper_figures/physics_readout.py

Writes four PNGs to Claude_try/new_pipline/figures/followup_details. The tables come from physics_term.py,
cont_audit.py, score.py (panel "cont") and pooled_readout.py / pooled_reference.py. The ten single pauses of the
last panel are read from private/physics_pause_stretches.csv when it is present (no participant identifiers).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from layout import BLUE, GRID, HERE, INK, MUTED, RULE, RUST, TEAL, canvas, fmt

OUT = HERE.parent / "figures" / "followup_details"
DPI = 300
G = 9.80665
BANDS = ["0.1-0.5", "0.5-1", "1-2", "2-3", "3-6"]
EDGES = {"0.1-0.5": (0.1, 0.5), "0.5-1": (0.5, 1.0), "1-2": (1.0, 2.0), "2-3": (2.0, 3.0), "3-6": (3.0, 6.0)}
BAND_LABEL = ["0.1–0.5", "0.5–1", "1–2", "2–3", "3–6"]


def read(stem):
    return pd.read_csv(HERE / f"{stem}.csv")


class Page:
    """A page measured in points from its top-left corner, with the title block of the follow-up figures."""

    def __init__(self, width, height, title, subtitle, tag):
        self.w, self.h = width, height
        self.fig = canvas(width, height)
        self.bg = self.fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
        self.bg.set_axis_off()
        self.text(30, 34, title, size=25, bold=True)
        self.text(30, 62, subtitle, size=14.5, color=MUTED)
        self.text(width - 30, 36, tag, size=15.5, bold=True, color=TEAL, ha="right")
        self.bg.hlines(82, 30, width - 30, color=RULE, lw=1.0)

    def text(self, x, y, s, size=13.5, color=INK, bold=False, ha="left", va="center", **kw):
        return self.bg.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal", ha=ha, va=va, **kw)

    def axes(self, left, top, width, height, **kw):
        ax = self.fig.add_axes([left / self.w, 1 - (top + height) / self.h, width / self.w, height / self.h], **kw)
        ax.tick_params(length=0, pad=5)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(RULE)
        return ax

    def notes(self, lines):
        y = self.h - 16 - 19 * len(lines)
        self.bg.hlines(y, 30, self.w - 30, color=RULE, lw=1.0)
        for i, line in enumerate(lines):
            self.text(30, y + 20 + 19 * i, line, size=13, color=MUTED)

    def save(self, name):
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{name}.png"
        self.fig.savefig(path, dpi=DPI, facecolor="white", pil_kwargs={"compress_level": 5})
        self.fig.clear()
        print(path.relative_to(HERE.parent), flush=True)


def heading(page, x, y, title, detail=None):
    page.text(x, y, title, size=15.5, bold=True)
    if detail:
        page.text(x, y + 19, detail, size=13, color=MUTED)


def legend(page, x, y, items, gap=24):
    """items: (label, colour, marker, filled). Drawn in page points so it never sits on the data."""
    for label, color, marker, filled in items:
        page.bg.scatter([x + 6], [y], s=62, marker=marker, facecolor=color if filled else "white", edgecolor=color,
                        linewidth=1.8, zorder=3, clip_on=False)
        t = page.text(x + 18, y, label, size=13.5)
        page.fig.canvas.draw()
        x += 18 + t.get_window_extent().width * 72 / page.fig.dpi + gap
    return x


# ------------------------------------------------------------------------------------------- 1 error budget
def budget():
    b = read("physics_budget").set_index(["site", "band"])
    t = read("physics_terms").set_index(["band", "method"])
    page = Page(1180, 612, "Error budget of the virtual accelerometer in quiet standing",
                "A leaning sensor reads gravity. Below about 0.5 Hz the accelerometer is a lean meter; above it, a translation sensor.",
                "Standing · 34 people")
    top, hgt = 150, 290
    # (a) lean share of the worn accelerometer, from the worn gyroscope alone
    heading(page, 30, 108, "Lean share of the worn signal", "worn gyroscope against worn accelerometer, no video")
    ax = page.axes(74, top, 300, hgt)
    f = np.geomspace(0.1, 6, 200)
    share = lambda h: (G / h) / ((2 * np.pi * f) ** 2 + G / h)
    ax.fill_between(f, share(1.55), share(0.99), color="#c9d4d9", lw=0, zorder=1)
    ax.axvline(np.sqrt(G / 1.0) / (2 * np.pi), color=MUTED, lw=1.3, ls=(0, (5, 3)), zorder=1)
    marks = [("lumbar", "Lumbar", BLUE, "s"), ("sternum", "Sternum", TEAL, "o"), ("forehead", "Forehead", RUST, "D")]
    for site, _, color, marker in marks:
        x = [np.sqrt(np.prod(EDGES[k])) for k in BANDS]
        y, lo, hi = [b.loc[site].loc[BANDS, c].to_numpy() for c in ("ratio", "ratio_lo", "ratio_hi")]
        ax.plot(x, y, color=color, lw=2, zorder=3)
        ax.vlines(x, lo, hi, color=color, lw=1.6, zorder=3)
        ax.scatter(x, y, s=58, marker=marker, color=color, edgecolor="white", linewidth=1.4, zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 6)
    ax.set_ylim(0, 1)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5], ["0.1", "0.2", "0.5", "1", "2", "5"])
    ax.minorticks_off()
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Frequency (Hz)")
    ax.text(0.47, 0.965, "crossover", color=MUTED, fontsize=12.5, ha="right", va="top", rotation=90)
    ax.text(0.108, 0.70, "rigid stick", color=MUTED, fontsize=12.5, ha="left", va="center")
    ax.annotate("", xy=(0.15, 0.895), xytext=(0.15, 0.735), arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.9))
    legend(page, 74, top + hgt + 66, [(n, c, m, True) for _, n, c, m in marks], gap=20)

    # (b) which term agrees with the worn sensor, (c) which term supplies the amplitude
    series = [("body", "HTD-Refine body", MUTED, "s"), ("gravity", "Lean term", TEAL, "o"),
              ("translation", "Translation term", RUST, "D"), ("both", "Both terms", BLUE, "^")]
    x = np.arange(len(BANDS))
    for left, column, title, detail, ylim, ticks in (
            (470, "r", "Agreement with the worn sensor", "correlation of each virtual signal, trunk mean", (-0.05, 0.8), [0, 0.2, 0.4, 0.6, 0.8]),
            (850, "ratio", "Amplitude each term supplies", "virtual amplitude over worn amplitude", (0, 1.15), [0, 0.25, 0.5, 0.75, 1.0])):
        heading(page, left - 44, 108, title, detail)
        ax = page.axes(left, top, 300, hgt)
        if column == "ratio":
            ax.axhline(1.0, color=MUTED, lw=1.3, ls=(0, (5, 3)), zorder=1)
            ax.text(4.3, 1.03, "worn", color=MUTED, fontsize=12.5, ha="right", va="bottom")
        for method, _, color, marker in series:
            if column == "ratio" and method == "body":
                continue
            y = t.xs(method, level="method").loc[BANDS, column].to_numpy()
            lo, hi = [t.xs(method, level="method").loc[BANDS, column + s].to_numpy() for s in ("_lo", "_hi")]
            ax.plot(x, y, color=color, lw=2, zorder=3)
            ax.vlines(x, lo, hi, color=color, lw=1.4, zorder=3)
            ax.scatter(x, y, s=58, marker=marker, color=color, edgecolor="white", linewidth=1.4, zorder=4)
        ax.set_xlim(-0.35, 4.35)
        ax.set_ylim(*ylim)
        ax.set_xticks(x, BAND_LABEL)
        ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Frequency band (Hz)")
    legend(page, 470 - 44, top + hgt + 66, [(n, c, m, True) for _, n, c, m in series], gap=20)
    page.notes([
        "Left: lean is the integrated worn gyroscope; the share is the lean term's amplitude over the accelerometer's on the horizontal axes. The grey band is a rigid stick,",
        "sensor height 1.0 to 1.55 m; above 0.5 Hz the trunk leans more than a stick. Middle and right: tracked displacement of each quiet-stance stretch turned into the",
        "lean term, the translation term or both; rotation fitted on one half of the stretch, applied to the other. Bars are 95% intervals across people. Exploratory."])
    page.save("physics_term_error_budget")


# ------------------------------------------------------------------------------------------- 2 stillness weight
TASK = {"sway": "Standing", "turn_360": "360° turn", "sit_to_stand": "Chair rise", "tug": "Timed Up and Go", "walk": "Walking"}


def stillness():
    audit = read("cont_by_task").set_index("task")
    con = read("cont_contrasts").set_index(["group", "measure", "candidate", "comparator"])
    win = read("physics_windows").set_index(["band", "method", "length"]).sort_index()
    stretches = HERE / "private/physics_pause_stretches.csv"
    pauses = pd.read_csv(stretches) if stretches.exists() else None
    summary = read("physics_pauses").set_index("task")
    page = Page(1180, 620, "Quiet-stance term with a stillness weight",
                "The 10 s rule is replaced by a weight that grows as the body slows. Standing agreement is unchanged; the other tasks hold almost no pauses.",
                "Standing and moving tasks")
    top, hgt = 152, 300
    # (a) where it opens
    heading(page, 30, 108, "Where the weight opens", "clips with a still stretch of 2 s or more, all 40 people")
    order = ["sway", "turn_360", "sit_to_stand", "tug", "walk"]
    ax = page.axes(140, top, 150, hgt)
    share = [audit.loc[k, "open_clips"] / audit.loc[k, "clips"] for k in order]
    y = np.arange(len(order))
    ax.barh(y, share, height=0.42, color=TEAL, zorder=3)
    for yi, k, s in zip(y, order, share):
        ax.text(s + 0.03, yi, f"{int(audit.loc[k, 'open_clips'])} of {int(audit.loc[k, 'clips'])}", va="center", ha="left",
                fontsize=13, color=INK)
    ax.set_yticks(y, [TASK[k] for k in order])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=13.5)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of clips")

    # (b) change from the hard gate
    heading(page, 372, 108, "Features, change from the 10 s rule", "stillness weight minus hard gate, 35 people")
    ax = page.axes(482, top, 150, hgt)
    rows = [("Standing\nrank agreement", "standing", "rho"), ("Standing\nICC", "standing", "icc"), ("Moving tasks\nrank agreement", "moving", "rho")]
    for i, (label, group, measure) in enumerate(rows):
        d = con.loc[group, measure, "htd_quiet_cont", "htd_quiet_dn"]
        ax.hlines(i, d.lo, d.hi, color=TEAL, lw=1.8, zorder=3)
        ax.vlines([d.lo, d.hi], i - 0.09, i + 0.09, color=TEAL, lw=1.2, zorder=3)
        ax.scatter(d.delta, i, s=62, color=TEAL, edgecolor="white", linewidth=1.4, zorder=4)
        ax.text(0.022, i + 0.3, f"{fmt(d.delta, 3, True)}  [{fmt(d.lo)}, {fmt(d.hi)}]", ha="right", va="center", fontsize=12.5, color=MUTED,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
    ax.axvline(0, color=MUTED, lw=1.0, zorder=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=13.5)
    ax.set_ylim(len(rows) - 0.4, -0.5)
    ax.set_xlim(-0.06, 0.024)
    ax.set_xticks([-0.05, -0.025, 0], ["−0.05", "−0.025", "0"])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Change")

    # (c) short windows cut from standing
    heading(page, 668, 108, "Short windows of standing", "trunk agreement with worn, 1–3 Hz")
    ax = page.axes(712, top, 170, hgt)
    lengths = [2.0, 3.0, 5.0, 10.0]
    xs = np.arange(len(lengths))
    for method, color, marker in (("body", MUTED, "s"), ("term", TEAL, "o")):
        d = win.loc["1-3", method].loc[lengths]
        ax.plot(xs, d.r, color=color, lw=2, zorder=3)
        ax.vlines(xs, d.r_lo, d.r_hi, color=color, lw=1.4, zorder=3)
        ax.scatter(xs, d.r, s=58, marker=marker, color=color, edgecolor="white", linewidth=1.4, zorder=4)
    ax.text(3.0, win.loc[("1-3", "term", 10.0), "r_hi"] + 0.035, "quiet-stance term", color=INK, fontsize=13, ha="right", va="bottom")
    ax.text(3.0, win.loc[("1-3", "body", 10.0), "r_hi"] + 0.03, "HTD-Refine body", color=INK, fontsize=13, ha="right", va="bottom")
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(-0.02, 0.6)
    ax.set_xticks(xs, ["2", "3", "5", "10"])
    ax.set_yticks([0, 0.2, 0.4, 0.6], ["0", "0.2", "0.4", "0.6"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Window length (s)")

    # (d) the pauses found inside the other tasks
    n = int(summary.loc["all", "stretches"])
    better = int(summary.loc["all", "term_better"])
    heading(page, 930, 108, "Pauses inside the other tasks", f"{n} stretches; the term is better in {better}")
    ax = page.axes(1012, top, 138, hgt)
    if pauses is not None:
        pauses = pauses.assign(order=pauses.task.map({"sit_to_stand": 0, "tug": 1, "turn_360": 2, "walk": 3})).sort_values(["order", "length"])
        for i, r in enumerate(pauses.itertuples()):
            ax.hlines(i, min(r.body, r.term), max(r.body, r.term), color=RULE, lw=2.2, zorder=2)
            ax.scatter(r.body, i, s=56, marker="s", facecolor="white", edgecolor=BLUE, linewidth=1.8, zorder=3)
            ax.scatter(r.term, i, s=58, marker="o", color=TEAL, edgecolor="white", linewidth=1.2, zorder=4)
        ax.set_yticks(range(len(pauses)), [f"{TASK[r.task].replace('Timed Up and Go', 'TUG')}, {r.length:.0f} s" for r in pauses.itertuples()])
        ax.set_ylim(len(pauses) - 0.4, -0.6)
    ax.axvline(0, color=MUTED, lw=1.0, zorder=1)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=12.5)
    ax.set_xlim(-0.3, 1.0)
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Correlation with worn")
    legend(page, 930, top + hgt + 62, [("HTD-Refine body", BLUE, "s", False), ("with the term", TEAL, "o", True)], gap=16)
    page.notes([
        "Weight: 1 below 0.05 m/s of foot and lumbar speed, 0 at 0.10 m/s, upright body, stretches of 2 s or more; displacement band from one cycle per stretch to 6 Hz.",
        "Windows: each window of a standing stretch is treated as a separate pause; 34 people, 95% intervals. Pauses: every still stretch the weight found in the",
        "other four tasks that could be scored; too few to conclude, and no sign of a gain. Definition written before scoring. Exploratory: these people were used before."])
    page.save("physics_term_stillness_weight")


# ------------------------------------------------------------------------------------------- 3, 4 pooled read-out
def dumbbells(name, title, subtitle, tag, groups, notes, reference_title):
    """groups: (heading, people, rows); a row is (label, record, reference text)."""
    rows = sum(len(g[2]) for g in groups)
    row, gap = 27, 40
    top = 150
    height = top + rows * row + len(groups) * gap + 64 + 19 * len(notes) + 30
    page = Page(1180, height, title, subtitle, tag)
    x_label, x_plot, w_plot = 30, 318, 330
    cols = {"delta": 752, "icc": 890, "retest": 966, "ref": 1068}
    page.text(x_plot + w_plot / 2, 104, "Rank agreement with worn sensors, ρ", size=14.5, bold=True, ha="center")
    page.text(cols["delta"], 104, "HTD-Refine − GVHMR", size=14.5, bold=True, ha="center")
    page.text(cols["delta"], 122, "[95% CI]", size=13, color=MUTED, ha="center")
    page.text(cols["icc"], 104, "ICC", size=14.5, bold=True, ha="center")
    page.text(cols["icc"], 122, "GVHMR / refined", size=13, color=MUTED, ha="center")
    page.text(cols["retest"], 104, "Worn", size=14.5, bold=True, ha="center")
    page.text(cols["retest"], 122, "retest", size=13, color=MUTED, ha="center")
    page.text(cols["ref"], 104, reference_title, size=14.5, bold=True, ha="center")
    page.text(cols["ref"], 122, "GVHMR / refined (people)", size=13, color=MUTED, ha="center")
    lo, hi = -0.1, 1.0
    X = lambda v: x_plot + w_plot * (np.clip(v, lo, hi) - lo) / (hi - lo)
    y = top
    bottom = top + rows * row + len(groups) * gap - 10
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        page.bg.vlines(X(tick), top - 6, bottom, color=MUTED if tick == 0 else GRID, lw=0.9 if tick == 0 else 0.8, zorder=1)
        page.text(X(tick), bottom + 14, f"{tick:g}", size=13, color=MUTED, ha="center")
    for head, people, items in groups:
        page.text(x_label, y + 10, head, size=15, bold=True, color=TEAL)
        page.text(x_plot - 14, y + 10, people, size=13, color=MUTED, ha="right")
        y += gap - 8
        for i, (label, r, ref) in enumerate(items):
            yc = y + row / 2
            if i % 2 == 0:
                page.bg.add_patch(__import__("matplotlib").patches.Rectangle((x_label - 4, y), 1180 - 2 * x_label + 8, row, fc="#f1f5f7", ec="none", zorder=0))
            page.text(x_label + 4, yc, label, size=13.5)
            page.bg.hlines(yc, X(min(r.gv_rho, r.htd_lo)), X(max(r.gv_rho, r.htd_hi)), color=RULE, lw=2.0, zorder=2)
            page.bg.hlines(yc, X(r.htd_lo), X(r.htd_hi), color=TEAL, lw=1.8, zorder=3)
            if pd.notna(r.get("worn_retest")):
                page.bg.vlines(X(r.worn_retest), yc - 8, yc + 8, color=INK, lw=2.0, zorder=3)
            page.bg.scatter(X(r.gv_rho), yc, s=60, marker="s", facecolor="white", edgecolor=BLUE, linewidth=1.9, zorder=4)
            page.bg.scatter(X(r.htd_rho), yc, s=66, marker="o", color=TEAL, edgecolor="white", linewidth=1.3, zorder=5)
            clear = round(r.delta_lo, 2) > 0 or round(r.delta_hi, 2) < 0          # the printed interval excludes zero
            page.text(cols["delta"], yc, f"{fmt(r.delta, 2, True)}  [{fmt(r.delta_lo, 2)}, {fmt(r.delta_hi, 2)}]", size=13.5,
                      ha="center", bold=clear, color=INK if clear else MUTED)
            page.text(cols["icc"], yc, f"{fmt(r.gv_icc, 2)} / {fmt(r.htd_icc, 2)}", size=13.5, ha="center")
            page.text(cols["retest"], yc, fmt(r.get("worn_retest", np.nan), 2), size=13.5, ha="center")
            page.text(cols["ref"], yc, ref, size=13.5, ha="center", color=INK if ref != "—" else MUTED)
            y += row
        y += 8
    end = legend(page, x_plot, bottom + 44, [("GVHMR", BLUE, "s", False), ("HTD-Refine, with 95% interval", TEAL, "o", True)], gap=22)
    page.bg.vlines(end + 4, bottom + 36, bottom + 52, color=INK, lw=2.0)
    page.text(end + 14, bottom + 44, "worn against worn, two halves of the events", size=13.5)
    page.notes(notes)
    page.save(name)


def pick(table, feature, unit=""):
    t = table[table.feature.eq(feature) & (table.unit.fillna("").eq(unit))]
    assert len(t) == 1, (feature, unit)
    return t.iloc[0]


def reference(ref, feature, unit=""):
    t = ref[ref.feature.eq(feature) & ref.unit.fillna("").eq(unit)]
    if not len(t) or pd.isna(t.iloc[0].get("extractor_gv")):
        return "—"
    r = t.iloc[0]
    return f"{fmt(r.extractor_gv, 2)} / {fmt(r.extractor_htd, 2)} ({int(r.people)})"


def same(ref, feature, unit=""):
    r = ref[ref.feature.eq(feature) & ref.unit.fillna("").eq(unit)].iloc[0]
    return f"{fmt(r.pooled_gv, 2)} / {fmt(r.pooled_htd, 2)}"


def readout():
    walk, rise, turn, ref = read("pooled_walk"), read("pooled_rise"), read("pooled_turn"), read("pooled_reference")
    n = int(walk.people.iloc[0])
    dumbbells(
        "pooled_readout_walking", "Pooled read-out in walking: trunk acceleration amplitude",
        "A person's strides from all clips are pooled before measuring. The refined body then agrees with worn sensors where GVHMR does not.",
        f"Walking · {n} people",
        [("Lumbar", "seen before", [
            ("Amplitude over all strides", pick(walk, "lumbar_amp_all"), reference(ref, "lumbar_amp_all")),
            ("Amplitude of the repeating part", pick(walk, "lumbar_amp_rep"), reference(ref, "lumbar_amp_rep")),
            ("Share of power that repeats", pick(walk, "lumbar_rep_share"), "—"),
            ("Harmonic ratio, vertical", pick(walk, "lumbar_hr"), "—")]),
         ("Sternum", "defined before scoring", [
             ("Amplitude over all strides", pick(walk, "sternum_amp_all"), "—"),
             ("Amplitude of the repeating part", pick(walk, "sternum_amp_rep"), "—")]),
         ("Forehead", "defined before scoring", [
             ("Amplitude over all strides", pick(walk, "forehead_amp_all"), "—"),
             ("Amplitude of the repeating part", pick(walk, "forehead_amp_rep"), "—")])],
        ["Strides are the mid-swing events of each source's own shank gyroscope, about 70 per person and side. Amplitude is the three-axis RMS in the sensor's own frame.",
         "The repeating part is the mean product of two random halves of the strides, so single-stride noise does not inflate it. Study extractor: lumbar gait acceleration",
         f"RMS, which 15 people have; on those 15 the pooled rows give {same(ref, 'lumbar_amp_all')} and {same(ref, 'lumbar_amp_rep')}. Bold changes have a 95% interval that excludes zero.",
         "Exploratory: these people were used before, and the eight rows are not corrected for multiple comparisons."],
        "Study extractor")
    dumbbells(
        "pooled_readout_chair_rise_and_turns", "Pooled read-out in chair rise and turning",
        "Transitions and turning steps are found in each source's own signals and pooled over a person's clips.",
        "Chair rise · 360° turn · Timed Up and Go",
        [("Chair rise", f"{int(rise.people.iloc[0])} people", [
            ("Sternum peak angular speed", pick(rise, "sternum_speed"), reference(ref, "sternum_speed")),
            ("Transition time", pick(rise, "transition_time"), reference(ref, "transition_time")),
            ("Thigh peak angular speed", pick(rise, "thigh_speed"), "—"),
            ("Sternum amplitude, all transitions", pick(rise, "sternum_amp_all"), "—"),
            ("Sternum amplitude, repeating part", pick(rise, "sternum_amp_rep"), "—"),
            ("Lumbar amplitude, all transitions", pick(rise, "lumbar_amp_all"), "—"),
            ("Lumbar amplitude, repeating part", pick(rise, "lumbar_amp_rep"), "—")]),
         ("360° turn", f"{int(pick(turn, 'steps_per_turn', 'turn_360').people)} people", [
             ("Steps per full turn", pick(turn, "steps_per_turn", "turn_360"), reference(ref, "steps_per_turn", "turn_360")),
             ("Step time while turning", pick(turn, "step_time", "turn_360"), "—"),
             ("Turning rate", pick(turn, "turn_rate", "turn_360"), "—")]),
         ("Timed Up and Go turns", f"{int(pick(turn, 'steps_per_turn', 'tug').people)} people", [
             ("Steps per full turn", pick(turn, "steps_per_turn", "tug"), "—"),
             ("Step time while turning", pick(turn, "step_time", "tug"), "—"),
             ("Turning rate", pick(turn, "turn_rate", "tug"), "—")])],
        ["Chair rise: a transition is a peak of the thigh's angular speed, about nine per person and thigh. Turns: lumbar yaw rate above 15°/s for 90° or more; a step is a peak",
         "of a shank's angular speed of 1 rad/s or more. Study extractor: rising peak trunk angular speed, rising duration and turn step count, on the people who have both;",
         f"on them the pooled rows give {same(ref, 'sternum_speed')}, {same(ref, 'transition_time')} and {same(ref, 'steps_per_turn', 'turn_360')}. For Timed Up and Go the extractor counts steps for 16 people (0.35 / 0.34), 4 of them shared.",
         "Worn retest uses half the events, so it can fall below the agreement on all events. All definitions were written before scoring. Exploratory."],
        "Study extractor")


if __name__ == "__main__":
    budget()
    stillness()
    readout()
