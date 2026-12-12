"""Agreement atlas in two figures: what the 3D body alone measures, and what the router changes.

Requested 10 Dec 2026 to split agreement_atlas/fig_agreement_atlas.png, which answered both report questions at once:
  Figure A  fig_atlas_A_body_alone      Question 1. Every feature of the five tasks at its ICC(A,1) between the 3D body
                                        alone and the worn IMU. Same layout, people, clips and 10-person rule as the atlas.
  Figure B  fig_atlas_B_router_change   Question 2. Every standing feature at the router's change in ICC(A,1) against
                                        the 3D body alone. No feature names (user, 10 Dec): the families carry the message.

In the moving tasks the router keeps the 3D body for 98 to 100 % of sensor decisions (alltracker/fig4_candidate_shares.csv),
so the moving columns of Figure A are also the router's numbers, and Figure B leaves them out (the run prints the largest
moving-task change). Say this in the caption of Figure B.

Change = max(router ICC, 0) - max(3D body ICC, 0). A negative ICC(A,1) is an estimate of no agreement, so a fall from
0.15 to -0.49 counts as a loss of 0.15, not 0.64. Blue (red) = the change is at least +0.05 (at most -0.05) and its paired
95 % interval is above (below) zero; the interval uses the same 2,000 resamples of people as icc_agreement.py, floored
the same way. Grey = no clear change. Not corrected for the number of features: descriptive. Rows with fewer than 10
features are drawn at half height.

Run from method1_fixed/ (about 5 s):
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ../../../../.venv/bin/python -B main_figures/plot_icc_agreement.py
Add `draw` to redraw from the saved table without the bootstrap. Reads agreement_atlas/agreement_atlas_features.csv
(written by icc_agreement.py) and stops if its ICCs differ from the ones recomputed here.

Writes into main_figures/agreement_atlas/: icc_body_model.png/.pdf, icc_router_change.png/.pdf and
router_change_features.csv (every feature: floored change, its interval, effect).

Neither figure has an axis title or legend (user, 10 Dec); the caption must give them. Figure A: x = agreement of the 3D body
alone with the worn IMU, ICC(A,1); grey dot = feature, black bar = median, grey band = ICC >= 0.75, '<0' = every ICC below 0
(order kept, scale not). Figure B: x = change in ICC(A,1), router - 3D body alone; blue = router better, red = router worse,
light grey = no clear change, black bar = median.
"""

from pathlib import Path
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import icc_agreement as atlas
from icc_agreement import (
    COLUMNS,
    ROWS,
    KEYS,
    METHODS,
    INK,
    MUTED,
    GRID,
    BAND,
    BASE,
    GREY,
    STYLE,
    position,
    sina,
)
from feature_families import icc_columns

OUT = atlas.OUT
FEATURES = OUT / "agreement_atlas_features.csv"
CHANGES = OUT / "router_change_features.csv"
BLUE, RED, LIGHT, DARK = (
    "#257de0",
    "#ec4647",
    "#bdbdbd",
    "#6e6e6e",
)  # diverging pair + grey midpoint; colour-blind separation checked (OKLab dE >= 10)
STANDING = [c for c in COLUMNS if c[0] == "sway"]


def floor(icc):
    """ICC(A,1) below 0 counted as 0 (no agreement); NaN stays NaN."""
    return np.where(np.isnan(icc), np.nan, np.maximum(icc, 0))


def build():
    feat = pd.read_csv(FEATURES, dtype={k: str for k in KEYS}, keep_default_na=False)
    clips = pd.read_csv(
        atlas.CLIPS,
        dtype={k: str for k in KEYS},
        keep_default_na=False,
        low_memory=False,
    )
    clips = clips[(clips.cohort == "evaluation") & clips.method.isin(METHODS)]
    clips["value"] = pd.to_numeric(clips.value, errors="coerce")
    raw = clips.pivot(
        index=["clip_id", "subject", *KEYS], columns="method", values="value"
    )[METHODS]
    subjects = sorted(clips.subject.unique())
    paired = (
        raw.dropna().groupby(level=["subject", *KEYS]).mean()
    )  # the same clips for all three sources
    index = pd.MultiIndex.from_frame(feat[KEYS])
    values = {
        m: paired[m]
        .unstack("subject")
        .reindex(index=index, columns=subjects)
        .to_numpy(float)
        .T
        for m in METHODS
    }
    samples = np.random.default_rng(atlas.SEED).integers(
        0, len(subjects), (atlas.DRAWS, len(subjects))
    )  # the atlas's resamples
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        body, routed = (
            icc_columns(values["worn"], values["body"]),
            icc_columns(values["worn"], values["routed"]),
        )
        assert np.allclose(body, feat.icc_body.astype(float)) and np.allclose(
            routed, feat.icc_router.astype(float)
        ), "ICCs differ from agreement_atlas_features.csv"
        draws = np.array(
            [
                floor(icc_columns(values["worn"][i], values["routed"][i]))
                - floor(icc_columns(values["worn"][i], values["body"][i]))
                for i in samples
            ]
        )
        lower, upper = (
            np.nanquantile(draws, 0.025, axis=0),
            np.nanquantile(draws, 0.975, axis=0),
        )
    out = feat[KEYS + ["family", "paired_people", "icc_body", "icc_router"]].copy()
    out["change_floored"] = floor(routed) - floor(body)
    out["change_lower"], out["change_upper"] = lower, upper
    out["router_effect"] = np.select(
        [
            (out.change_floored >= atlas.MIN_CHANGE) & (lower > 0),
            (out.change_floored <= -atlas.MIN_CHANGE) & (upper < 0),
        ],
        ["higher", "lower"],
        "no clear change",
    )
    out.to_csv(CHANGES, index=False)
    moving = out[out.task != "sway"]
    big = moving.loc[moving.change_floored.abs().idxmax()]
    print(
        f"Moving tasks: {len(moving)} features, {(moving.change_floored.abs() >= atlas.MIN_CHANGE).sum()} change by 0.05 or more; "
        f"largest {big.change_floored:+.3f} ({big.task} {big.feature} {big.side} {big.sensors}, {big.router_effect})"
    )


def frame(ax, xlim, rows):
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlim(*xlim)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks([])
    for r in range(len(rows) - 1):
        ax.axhline(r + 0.5, color=GRID, lw=0.5, zorder=0.5)
    ax.tick_params(
        axis="x",
        length=2,
        width=0.5,
        color=MUTED,
        labelcolor=MUTED,
        labelsize=7,
        pad=1.5,
    )


def draw_body(
    feat, value="icc_body", band=0.75, filled=None, path=OUT / "icc_body_model"
):
    """Figure A: the atlas layout at the 3D body alone's value (column `value`, on a 0-1 scale with a '<0' bin).
    band = lower edge of the grey band; filled = optional boolean per feature (test significant: filled dot, else open)."""
    W, LEFT, RIGHT, GAP, GAP_STANDING = (
        7.1,
        1.33,
        0.04,
        0.07,
        0.16,
    )  # inches, as in the atlas
    HEAD, ROW, AXIS_H, LEGEND = (
        0.36,
        0.27,
        0.17,
        0,
    )  # no axis title or legend (user, 10 Dec): the caption carries them
    H = HEAD + len(ROWS) * ROW + AXIS_H + LEGEND
    width = (W - LEFT - RIGHT - 4 * GAP - GAP_STANDING) / len(COLUMNS)
    bottom, height = LEGEND + AXIS_H, len(ROWS) * ROW
    rng = np.random.default_rng(atlas.SEED)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(W, H))
        lefts = []
        for c, (task, cond, title) in enumerate(COLUMNS):
            x = LEFT + c * (width + GAP) + (GAP_STANDING - GAP if c >= 4 else 0)
            lefts.append(x)
            ax = fig.add_axes([x / W, bottom / H, width / W, height / H])
            frame(ax, (atlas.STUB[0] - 0.03, 1.03), ROWS)
            ax.axvspan(band, 1.03, color=BAND, lw=0, zorder=0)
            for tick in (0, 0.5):
                ax.axvline(tick, color=GRID, lw=0.5, zorder=0.5)
            for r, family in enumerate(ROWS):
                g = feat[
                    (feat.task == task)
                    & (feat.condition == cond)
                    & (feat.family == family)
                ]
                if g.empty:
                    continue
                xs = position(g[value])
                y = r + sina(xs, rng)
                if filled is None:
                    ax.scatter(xs, y, s=3.2, color=GREY, alpha=0.75, lw=0, zorder=2)
                else:
                    f = filled[g.index].to_numpy(bool)
                    ax.scatter(xs[f], y[f], s=4.2, color=DARK, lw=0, zorder=2)
                    ax.scatter(
                        xs[~f],
                        y[~f],
                        s=4.2,
                        facecolors="white",
                        edgecolors=GREY,
                        lw=0.45,
                        zorder=2,
                    )
                if len(g) >= 3:
                    m = position(g[value].median())
                    ax.plot(
                        [m, m],
                        [r - 0.36, r + 0.36],
                        color=INK,
                        lw=1.1,
                        solid_capstyle="butt",
                        zorder=5,
                    )
            ax.set_xticks([sum(atlas.STUB) / 2, 0, 0.5, 1], ["<0", "0", "0.5", "1"])
            for a, b in (
                (atlas.STUB[0], atlas.STUB[1]),
                (0, 1),
            ):  # broken baseline: the <0 bin is not on the ICC scale
                ax.plot(
                    [a, b],
                    [len(ROWS) - 0.5] * 2,
                    color=BASE,
                    lw=0.6,
                    clip_on=False,
                    zorder=6,
                )
            fig.text(
                (x + width / 2) / W,
                (bottom + height + 0.04) / H,
                title,
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=INK,
            )
        for r, family in enumerate(ROWS):
            fig.text(
                (LEFT - 0.07) / W,
                (bottom + (len(ROWS) - r - 0.5) * ROW) / H,
                family,
                ha="right",
                va="center",
                fontsize=7.8,
                color=INK,
            )
        for label, a, b in (("Moving tasks", 0, 3), ("Standing", 4, 5)):
            xa, xb, yb = lefts[a], lefts[b] + width, bottom + height + 0.21
            fig.add_artist(Line2D([xa / W, xb / W], [yb / H] * 2, color=MUTED, lw=0.6))
            fig.text(
                (xa + xb) / 2 / W,
                (yb + 0.025) / H,
                label,
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=INK,
            )
        for suffix in ("png", "pdf"):
            fig.savefig(f"{path}.{suffix}")
        plt.close(fig)
    print(f"Saved {path}.png ({W} x {H:.2f} in)")


def draw_change(feat, path=OUT / "icc_router_change"):
    """Figure B: every standing feature at the router's floored change (columns change_floored, router_effect higher / lower);
    same row labels and left margin as Figure A."""
    standing = feat[feat.task == "sway"]
    rows = [f for f in ROWS if (standing.family == f).any()]
    size = [
        1
        if standing[standing.family == f].groupby("condition").size().max() >= 10
        else 0.5
        for f in rows
    ]  # row heights
    top = np.concatenate([[0], np.cumsum(size)])  # row edges
    W, LEFT, RIGHT, GAP = (
        7.1,
        1.33,
        0.04,
        0.16,
    )  # inches; LEFT as in Figure A so the row labels line up
    HEAD, ROW, AXIS_H, LEGEND = (
        0.22,
        0.30,
        0.17,
        0,
    )  # no axis title or legend (user, 10 Dec): the caption carries them
    H = HEAD + top[-1] * ROW + AXIS_H + LEGEND
    width = (W - LEFT - RIGHT - GAP) / 2
    bottom, height = LEGEND + AXIS_H, top[-1] * ROW
    edge = np.ceil(standing.change_floored.abs().max() * 20) / 20 + 0.02
    rng = np.random.default_rng(atlas.SEED)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(W, H))
        lefts = []
        for c, (task, cond, title) in enumerate(STANDING):
            x = LEFT + c * (width + GAP)
            lefts.append(x)
            ax = fig.add_axes([x / W, bottom / H, width / W, height / H])
            for side in ("left", "right", "top", "bottom"):
                ax.spines[side].set_visible(False)
            ax.set_xlim(-edge, edge)
            ax.set_ylim(top[-1], 0)
            ax.set_yticks([])
            ax.tick_params(
                axis="x",
                length=2,
                width=0.5,
                color=MUTED,
                labelcolor=MUTED,
                labelsize=7,
                pad=1.5,
            )
            ax.set_xticks([-0.5, 0, 0.5], ["−0.5", "0", "+0.5"])
            for y in top[1:-1]:
                ax.axhline(y, color=GRID, lw=0.5, zorder=0.5)
            ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
            ax.plot(
                [-edge, edge],
                [top[-1]] * 2,
                color=BASE,
                lw=0.6,
                clip_on=False,
                zorder=6,
            )
            for r, family in enumerate(rows):
                g = feat[
                    (feat.task == task)
                    & (feat.condition == cond)
                    & (feat.family == family)
                ]
                if g.empty:
                    continue
                xs, centre = g.change_floored.to_numpy(float), (top[r] + top[r + 1]) / 2
                y = centre + size[r] * sina(xs, rng)
                for effect, colour, s, z in (
                    ("no clear change", LIGHT, 3.2, 2),
                    ("higher", BLUE, 4.5, 3),
                    ("lower", RED, 4.5, 3),
                ):
                    m = (g.router_effect == effect).to_numpy()
                    ax.scatter(xs[m], y[m], s=s, color=colour, lw=0, zorder=z)
                if len(g) >= 3:
                    md = np.nanmedian(xs)
                    ax.plot(
                        [md, md],
                        [centre - 0.4 * size[r], centre + 0.4 * size[r]],
                        color=INK,
                        lw=1.1,
                        solid_capstyle="butt",
                        zorder=5,
                    )
            fig.text(
                (x + width / 2) / W,
                (bottom + height + 0.04) / H,
                title,
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=INK,
            )
        for r, family in enumerate(rows):
            fig.text(
                (LEFT - 0.07) / W,
                (bottom + height - (top[r] + top[r + 1]) / 2 * ROW) / H,
                family,
                ha="right",
                va="center",
                fontsize=7.8,
                color=INK,
            )
        for suffix in ("png", "pdf"):
            fig.savefig(f"{path}.{suffix}")
        plt.close(fig)
    print(f"Saved {path}.png ({W} x {H:.2f} in)")


def draw():
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    feat = pd.read_csv(CHANGES, keep_default_na=False, dtype={k: str for k in KEYS})
    draw_body(feat)
    draw_change(feat)


if __name__ == "__main__":
    if "draw" not in sys.argv[1:]:
        build()
    draw()
