"""Agreement atlas: every movement feature of the five tasks in one figure.

Columns are the tasks (standing split into eyes open and eyes closed), rows the measure families of Figure 3.
One dot per feature at its ICC(A,1) between the router's virtual IMU and the worn IMU; dots are spread
vertically where they crowd (sina plot). Black bar = median of the cell (3 or more features). A red dot is a
feature the router improves; its line starts at the ICC of the 3D body alone. Every ICC below 0 is drawn in the
"<0" bin left of the axis break (order kept, scale not): a negative ICC(A,1) means no agreement, not reversed
agreement. No feature is left out and no threshold is counted.

Same people, clips, families and inclusion rule as paper_alltracker/fig3_agreement_by_measure_family.png:
35 evaluation participants, participant means over the clips where worn, 3D-body and routed values all exist,
features with at least 10 paired participants. The script stops if its ICCs differ from the stored table.

Red = the router raises the ICC by at least MIN_CHANGE and the paired 95 % interval of the change
(2,000 resamples of participants) is above zero. Features the router lowers stay grey; they are marked
'lower' in agreement_atlas_features.csv.

Run from method1_fixed/ (under a minute):
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ../../../../.venv/bin/python -B main_figures/icc_agreement.py
Add `draw` to redraw from the saved tables without the bootstrap.

Writes into main_figures/agreement_atlas/: fig_agreement_atlas.png and .pdf, agreement_atlas_features.csv
(one row per feature) and agreement_atlas_cells.csv (one row per task and family).
"""

from study_paths import REPORT_RESULTS

from study_paths import FIGURE_OUTPUT

from study_paths import FIGURE_OUTPUT

from study_paths import PAPER_OUTPUT

from pathlib import Path
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from feature_families import icc_columns

CLIPS = PAPER_OUTPUT / "clip_features.csv.gz"
STORED = REPORT_RESULTS / "fig3_feature_coverage.csv"
OUT = FIGURE_OUTPUT / "agreement_atlas"
KEYS = [
    "task",
    "condition",
    "feature",
    "measure",
    "side",
    "axis",
    "unit",
    "sensors",
    "signal_source",
    "sway_feature_id",
]
METHODS = ["worn", "body", "routed"]
SEED, DRAWS, MIN_CHANGE = 20261210, 2000, 0.05
# Figure 3 calls the pairwise rotation-speed correlations between body sites, the chest-to-lumbar rotation ratio and
# arm-leg swing timing 'Sensor coordination'; they describe how limbs and trunk move together (clinical: coordination), so the atlas renames them.
RENAME = {"Sensor coordination": "Limb & trunk coordination", "Count": "Counting"}

# The 13 named measures of Table 1 (task, feature, side) -> label; left and right versions share one label.
NAMED = {
    ("walk", "cadence", ""): "cadence",
    ("walk", "stride_time", "left"): "stride time",
    ("walk", "stride_time", "right"): "stride time",
    ("walk", "gait_speed", "left"): "gait speed",
    ("walk", "stride_time_cv", "left"): "stride-time variability",
    ("turn_360", "turn_duration", "left"): "turn duration",
    ("turn_360", "turn_duration", "right"): "turn duration",
    ("turn_360", "turn_peak_angular_speed", "left"): "peak turn speed",
    ("turn_360", "turn_peak_angular_speed", "right"): "peak turn speed",
    ("sit_to_stand", "five_rise_duration", ""): "five-rise duration",
    ("tug", "tug_180_turn_duration", ""): "turn duration",
    ("sway", "sway_acceleration_rms_horizontal", ""): "sway size",
}


def build():
    stored = pd.read_csv(STORED, dtype={k: str for k in KEYS}, keep_default_na=False)
    feat = stored[stored.figure3_status == "included"].reset_index(drop=True)
    clips = pd.read_csv(
        CLIPS, dtype={k: str for k in KEYS}, keep_default_na=False, low_memory=False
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
    samples = np.random.default_rng(SEED).integers(
        0, len(subjects), (DRAWS, len(subjects))
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        body, routed = (
            icc_columns(values["worn"], values["body"]),
            icc_columns(values["worn"], values["routed"]),
        )
        draws = np.array(
            [
                [
                    icc_columns(values["worn"][i], values[m][i])
                    for m in ("body", "routed")
                ]
                for i in samples
            ]
        )
        assert np.allclose(body, feat.icc_body.astype(float)) and np.allclose(
            routed, feat.icc_routed.astype(float)
        ), "ICCs differ from the stored Figure 3 table"
        assert (
            np.isfinite(values["worn"]).sum(0) == feat.paired_people.astype(int)
        ).all()
        change = draws[:, 1] - draws[:, 0]
        out = feat[KEYS + ["family", "paired_people"]].copy()
        out["family"] = out.family.replace(RENAME)
        out["icc_body"], out["icc_router"], out["change"] = body, routed, routed - body
        out["change_lower"], out["change_upper"] = (
            np.nanquantile(change, 0.025, axis=0),
            np.nanquantile(change, 0.975, axis=0),
        )
        out["router_lower"], out["router_upper"] = (
            np.nanquantile(draws[:, 1], 0.025, axis=0),
            np.nanquantile(draws[:, 1], 0.975, axis=0),
        )
        out["router_effect"] = np.select(
            [
                (out.change >= MIN_CHANGE) & (out.change_lower > 0),
                (out.change <= -MIN_CHANGE) & (out.change_upper < 0),
            ],
            ["higher", "lower"],
            "no clear change",
        )
        out["named"] = [
            NAMED.get((t, f, s), "") if m in ("", "mean") else ""
            for t, f, s, m in out[["task", "feature", "side", "measure"]].itertuples(
                index=False, name=None
            )
        ]
        rows = []
        for (task, cond, family), g in out.groupby(["task", "condition", "family"]):
            mb, mr = (
                np.nanmedian(draws[:, 0][:, g.index], axis=1),
                np.nanmedian(draws[:, 1][:, g.index], axis=1),
            )
            q = lambda v: np.nanquantile(v, [0.025, 0.975])
            rows.append(
                dict(
                    task=task,
                    condition=cond,
                    family=family,
                    features=len(g),
                    paired_people_min=g.paired_people.min(),
                    paired_people_max=g.paired_people.max(),
                    median_body=g.icc_body.median(),
                    body_lower=q(mb)[0],
                    body_upper=q(mb)[1],
                    median_router=g.icc_router.median(),
                    router_lower=q(mr)[0],
                    router_upper=q(mr)[1],
                    median_change=g.icc_router.median() - g.icc_body.median(),
                    change_lower=q(mr - mb)[0],
                    change_upper=q(mr - mb)[1],
                    features_router_higher=(g.router_effect == "higher").sum(),
                    features_router_lower=(g.router_effect == "lower").sum(),
                    best_feature=g.loc[g.icc_router.idxmax(), "feature"],
                    best_icc_router=g.icc_router.max(),
                )
            )
    assert (out.named != "").sum() == 13, out[out.named != ""][
        ["task", "feature", "side"]
    ]
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "agreement_atlas_features.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "agreement_atlas_cells.csv", index=False)


COLUMNS = [
    ("walk", "6min", "Walking"),
    ("turn_360", "1x", "360° turn"),
    ("sit_to_stand", "5x", "Chair rise"),
    ("tug", "3m_walkway", "TUG"),
    ("sway", "eyes_open", "Eyes open"),
    ("sway", "eyes_closed", "Eyes closed"),
]
ROWS = [
    "Timing",
    "Variability & symmetry",
    "Counting",
    "Speed & range",
    "Posture angle",
    "Limb & trunk coordination",
    "Sway magnitude",
    "Sway frequency & shape",
    "Sway complexity",
]
INK, MUTED, GRID, BAND, BASE = "#191919", "#666666", "#e6e6e6", "#f0f0f0", "#b5b5b5"
GREY, RED = "#8f8f8f", "#d62f2f"
STUB = (
    -0.30,
    -0.10,
)  # x range that holds every ICC below 0; inside it the order is kept, the scale is not
STYLE = {
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
}


def position(icc):
    """ICC from 0 to 1 at its value; ICC below 0 squeezed into STUB (−0.5 or lower at its left end)."""
    icc = np.asarray(icc, float)
    return np.where(
        icc >= 0, icc, STUB[1] - (STUB[1] - STUB[0]) * np.minimum(1, -icc / 0.5)
    )


def sina(x, rng):
    """Vertical offsets within a row: wide where features crowd, narrow where they are few (sina plot)."""
    if len(x) == 1:
        return np.zeros(1)
    density = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 0.035) ** 2).sum(1)
    return (
        rng.uniform(-1, 1, len(x))
        * 0.38
        * min(1, (len(x) / 12) ** 0.5)
        * density
        / density.max()
    )


def draw():
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    feat = pd.read_csv(OUT / "agreement_atlas_features.csv", keep_default_na=False)
    W, LEFT, RIGHT, GAP, GAP_STANDING = 7.1, 1.33, 0.04, 0.07, 0.16  # inches
    HEAD, ROW, AXIS, LEGEND = 0.36, 0.27, 0.36, 0.17
    H = HEAD + len(ROWS) * ROW + AXIS + LEGEND
    width = (W - LEFT - RIGHT - 4 * GAP - GAP_STANDING) / len(COLUMNS)
    bottom, height = LEGEND + AXIS, len(ROWS) * ROW
    rng = np.random.default_rng(SEED)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(W, H))
        lefts = []
        for c, (task, cond, title) in enumerate(COLUMNS):
            x = LEFT + c * (width + GAP) + (GAP_STANDING - GAP if c >= 4 else 0)
            lefts.append(x)
            ax = fig.add_axes([x / W, bottom / H, width / W, height / H])
            ax.set_xlim(STUB[0] - 0.03, 1.03)
            ax.set_ylim(len(ROWS) - 0.5, -0.5)
            ax.axvspan(0.75, 1.03, color=BAND, lw=0, zorder=0)
            for tick in (0, 0.5):
                ax.axvline(tick, color=GRID, lw=0.5, zorder=0.5)
            for r in range(len(ROWS) - 1):
                ax.axhline(r + 0.5, color=GRID, lw=0.5, zorder=0.5)
            for r, family in enumerate(ROWS):
                g = feat[
                    (feat.task == task)
                    & (feat.condition == cond)
                    & (feat.family == family)
                ]
                if g.empty:
                    continue
                routed, body = position(g.icc_router), position(g.icc_body)
                y = r + sina(routed, rng)
                up = (g.router_effect == "higher").to_numpy()
                ax.scatter(
                    routed[~up], y[~up], s=3.2, color=GREY, alpha=0.75, lw=0, zorder=2
                )
                if up.any():
                    ax.hlines(
                        y[up],
                        body[up],
                        routed[up],
                        color=RED,
                        lw=0.45,
                        alpha=0.5,
                        zorder=3,
                    )
                    ax.scatter(routed[up], y[up], s=4.5, color=RED, lw=0, zorder=4)
                if len(g) >= 3:
                    m = position(g.icc_router.median())
                    ax.plot(
                        [m, m],
                        [r - 0.36, r + 0.36],
                        color=INK,
                        lw=1.1,
                        solid_capstyle="butt",
                        zorder=5,
                    )
            for side in ("left", "right", "top", "bottom"):
                ax.spines[side].set_visible(False)
            ax.set_yticks([])
            ax.set_xticks([sum(STUB) / 2, 0, 0.5, 1], ["<0", "0", "0.5", "1"])
            ax.tick_params(
                axis="x",
                length=2,
                width=0.5,
                color=MUTED,
                labelcolor=MUTED,
                labelsize=7,
                pad=1.5,
            )
            for a, b in (
                (STUB[0], STUB[1]),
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
        centre = (lefts[0] + lefts[-1] + width) / 2
        fig.text(
            centre / W,
            (LEGEND + 0.06) / H,
            "Agreement with the worn IMU, ICC(A,1)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=INK,
        )
        handles = [
            Line2D([], [], marker="o", ls="none", color=GREY, ms=3),
            Line2D(
                [0, 1], [0, 0], marker="o", color=RED, ms=3.3, lw=0.6, markevery=[1]
            ),
            Line2D([], [], marker="|", ls="none", color=INK, ms=7, mew=1.1),
            Patch(color=BAND),
        ]
        labels = [
            "Feature",
            "Improved by the router (line starts at the 3D body alone)",
            "Median",
            "ICC ≥ 0.75",
        ]
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(centre / W, 0),
            ncol=4,
            frameon=False,
            fontsize=7.3,
            handlelength=1.6,
            columnspacing=1.6,
            borderpad=0,
        )
        for suffix in ("png", "pdf"):
            fig.savefig(OUT / f"fig_agreement_atlas.{suffix}")
        plt.close(fig)
    print(f"Saved {OUT / 'fig_agreement_atlas.png'} ({W} x {H:.2f} in)")


if __name__ == "__main__":
    if "draw" not in sys.argv[1:]:
        build()
    draw()
