"""Agreement atlas for seven more agreement metrics besides ICC(A,1), one figure per metric.

Same features, people, clips, families and layout as icc_agreement.py (fig_agreement_atlas.png): 1,164 features,
35 evaluation participants, participant means over the clips where worn, 3D-body and routed values all exist, at least
10 paired participants per feature. x = worn IMU (A) against the router's virtual IMU (B), one value per participant.

Metrics (moments with n - 1 unless said; D = B - A):
  pearson   Pearson r                         same linear order of people?            test: one-sided t, H0 r <= 0
  spearman  Spearman rho                      same ranking of people?                 test: one-sided t approximation, H0 rho <= 0
  ccc       Lin's concordance (1/n moments)   same values (absolute agreement)?       test: Lin's z transform (Lin 1989/2000), H0 CCC <= 0
  cb        bias correction factor CCC / r    right level and spread (accuracy)?      test: Bradley-Blackwood F, H0 equal means and variances
  bias      mean(D) / SD(A)                   systematic offset (Bland-Altman bias)   test: paired t, H0 mean(D) = 0
  spread    SD(B) / SD(A)                     differences between people shrunk/grown test: Pitman-Morgan t, H0 equal variances
  nrmse     RMS(D) / SD(A)                    error per person against spread of people test: one-sided bootstrap, H0 NRMSE >= 1
Every test is run per feature on the router's values; Benjamini-Hochberg over the 1,164 features of one metric, q < 0.05.

Red = the router improves the metric over the 3D body alone (the line starts at the 3D body value, a pink dot filled or open
by the same test on the body's values) by at least MIN_CHANGE (on the |ln| scale for spread,
on |bias| for bias) and the paired 95 % interval of the improvement (2,000 resamples of participants) is above zero.

Run from method1_fixed/ (about a minute):
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ../../../../.venv/bin/python -B main_figures/correlation_metrics.py
Add `draw` to redraw from the saved tables. Writes into main_figures/agreement_metrics/.
"""

from study_paths import FIGURE_OUTPUT

from study_paths import FIGURE_OUTPUT

from pathlib import Path
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from feature_families import icc_columns
from icc_agreement import (
    CLIPS,
    STORED,
    KEYS,
    METHODS,
    SEED,
    DRAWS,
    MIN_CHANGE,
    RENAME,
    COLUMNS,
    ROWS,
    INK,
    MUTED,
    GRID,
    BAND,
    BASE,
    GREY,
    RED,
    STYLE,
    sina,
)

OUT = FIGURE_OUTPUT / "agreement_metrics"
NAMES = ["pearson", "spearman", "ccc", "cb", "bias", "spread", "nrmse"]
ALPHA = 0.05


def ranks(X):
    return pd.DataFrame(X).rank(method="average").to_numpy(float)


def metrics(A, B, with_tests=False):
    """All metrics of every column at once; A = worn, B = virtual. Missing pairs are dropped column by column."""
    ok = np.isfinite(A) & np.isfinite(B)
    A, B = np.where(ok, A, np.nan), np.where(ok, B, np.nan)
    n = ok.sum(0).astype(float)
    ma, mb = np.nanmean(A, 0), np.nanmean(B, 0)
    ssa, ssb = np.nansum((A - ma) ** 2, 0), np.nansum((B - mb) ** 2, 0)
    spab = np.nansum((A - ma) * (B - mb), 0)
    sa, sb = np.sqrt(ssa / (n - 1)), np.sqrt(ssb / (n - 1))
    r = spab / np.sqrt(ssa * ssb)
    RA, RB = ranks(A), ranks(B)  # NaN stays NaN; ties get average ranks
    rho = icc_like_pearson(RA, RB)
    ccc = 2 * spab / (ssa + ssb + n * (ma - mb) ** 2)  # Lin 1989, 1/n moments
    D = B - A
    out = dict(
        pearson=r,
        spearman=rho,
        ccc=ccc,
        cb=ccc / r,
        bias=(mb - ma) / sa,
        spread=sb / sa,
        nrmse=np.sqrt(np.nanmean(D**2, 0)) / sa,
        icc=icc_columns(A, B),
    )
    flat = (sa == 0) | (sb == 0) | (n < 3)
    out = {k: np.where(flat, np.nan, v) for k, v in out.items()}
    if not with_tests:
        return out
    df = n - 2
    p = {}
    for k in ("pearson", "spearman"):
        c = np.clip(out[k], -0.999999, 0.999999)
        p[k] = stats.t.sf(c * np.sqrt(df) / np.sqrt(1 - c**2), df)
    # Lin's concordance: z transform with the asymptotic variance of Lin (1989), corrected in Lin (2000)
    c = np.clip(ccc, -0.999999, 0.999999)
    u2 = (ma - mb) ** 2 / np.sqrt(ssa / n * ssb / n)
    var_z = (
        ((1 - r**2) * c**2) / ((1 - c**2) * r**2)
        + 2 * c**3 * (1 - c) * u2 / (r * (1 - c**2) ** 2)
        - c**4 * u2**2 / (2 * r**2 * (1 - c**2) ** 2)
    ) / df
    out["ccc_lower_lin"] = np.tanh(np.arctanh(c) - 1.959964 * np.sqrt(var_z))
    out["ccc_upper_lin"] = np.tanh(np.arctanh(c) + 1.959964 * np.sqrt(var_z))
    p["ccc"] = np.where(c > 0, stats.norm.sf(np.arctanh(c) / np.sqrt(var_z)), 1.0)
    # Bradley-Blackwood: regress D on the pair mean M; F test that intercept and slope are both zero
    M = (A + B) / 2
    mm, md = np.nanmean(M, 0), np.nanmean(D, 0)
    slope = np.nansum((M - mm) * (D - md), 0) / np.nansum((M - mm) ** 2, 0)
    sse = np.nansum((D - md - slope * (M - mm)) ** 2, 0)
    F = (np.nansum(D**2, 0) - sse) / 2 / (sse / df)
    p["cb"] = stats.f.sf(F, 2, df)
    # Bland-Altman bias: paired t test
    sd_d = np.nanstd(D, 0, ddof=1)
    p["bias"] = 2 * stats.t.sf(np.abs(md / (sd_d / np.sqrt(n))), n - 1)
    out["loa_halfwidth"] = (
        1.96 * sd_d / sa
    )  # Bland-Altman 95 % limits of agreement, half width over SD(A)
    # Pitman-Morgan: correlation between differences and sums
    S = A + B
    ms = np.nanmean(S, 0)
    r_ds = np.nansum((D - md) * (S - ms), 0) / np.sqrt(
        np.nansum((D - md) ** 2, 0) * np.nansum((S - ms) ** 2, 0)
    )
    r_ds = np.clip(r_ds, -0.999999, 0.999999)
    p["spread"] = 2 * stats.t.sf(np.abs(r_ds * np.sqrt(df) / np.sqrt(1 - r_ds**2)), df)
    out["p"] = p
    return out


def icc_like_pearson(A, B):
    ok = np.isfinite(A) & np.isfinite(B)
    A, B = np.where(ok, A, np.nan), np.where(ok, B, np.nan)
    A, B = A - np.nanmean(A, 0), B - np.nanmean(B, 0)
    return np.nansum(A * B, 0) / np.sqrt(np.nansum(A**2, 0) * np.nansum(B**2, 0))


def bh(p):
    """Benjamini-Hochberg q values (NaN kept)."""
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    order = np.argsort(p[ok])
    m = ok.sum()
    ranked = p[ok][order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    tmp = np.empty(m)
    tmp[order] = np.minimum(ranked, 1)
    q[ok] = tmp
    return q


def improvement(name, body, routed):
    """Positive = the router is better than the 3D body alone, on the metric's own scale."""
    if name == "bias":
        return np.abs(body) - np.abs(routed)
    if name == "spread":
        return np.abs(np.log(body)) - np.abs(np.log(routed))
    if name == "nrmse":
        return body - routed
    return routed - body


def load():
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
    return feat, values, subjects


def build():
    feat, values, subjects = load()
    samples = np.random.default_rng(SEED).integers(
        0, len(subjects), (DRAWS, len(subjects))
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        body = metrics(values["worn"], values["body"], with_tests=True)
        routed = metrics(values["worn"], values["routed"], with_tests=True)
        assert np.allclose(
            routed["icc"], feat.icc_routed.astype(float)
        ) and np.allclose(body["icc"], feat.icc_body.astype(float)), (
            "ICCs differ from the stored Figure 3 table"
        )
        boot = {
            m: {k: np.empty((DRAWS, len(feat))) for k in NAMES}
            for m in ("body", "routed")
        }
        for d, i in enumerate(samples):
            for m in ("body", "routed"):
                res = metrics(values["worn"][i], values[m][i])
                for k in NAMES:
                    boot[m][k][d] = res[k]
        for m, res in (("body", body), ("routed", routed)):
            res["p"]["nrmse"] = (1 + (boot[m]["nrmse"] >= 1).sum(0)) / (DRAWS + 1)
        out = feat[KEYS + ["family", "paired_people"]].copy()
        out["family"] = out.family.replace(RENAME)
        out["icc_router"] = routed["icc"]
        cells = []
        for k in NAMES:
            change = improvement(k, boot["body"][k], boot["routed"][k])
            out[f"{k}_body"], out[f"{k}_router"] = body[k], routed[k]
            out[f"{k}_router_lower"], out[f"{k}_router_upper"] = np.nanquantile(
                boot["routed"][k], [0.025, 0.975], axis=0
            )
            out[f"{k}_p"], out[f"{k}_q"] = routed["p"][k], bh(routed["p"][k])
            out[f"{k}_body_p"], out[f"{k}_body_q"] = (
                body["p"][k],
                bh(body["p"][k]),
            )  # same test on the 3D body alone
            out[f"{k}_improvement"] = improvement(k, body[k], routed[k])
            out[f"{k}_improvement_lower"], out[f"{k}_improvement_upper"] = (
                np.nanquantile(change, [0.025, 0.975], axis=0)
            )
            imp, lo, hi = (
                out[f"{k}_improvement"],
                out[f"{k}_improvement_lower"],
                out[f"{k}_improvement_upper"],
            )
            out[f"{k}_router_effect"] = np.select(
                [(imp >= MIN_CHANGE) & (lo > 0), (imp <= -MIN_CHANGE) & (hi < 0)],
                ["better", "worse"],
                "no clear change",
            )
            for (task, cond, family), g in out.groupby(["task", "condition", "family"]):
                sample = boot["routed"][k][:, g.index]
                med = np.nanmedian(np.log(sample) if k == "spread" else sample, axis=1)
                lo_, hi_ = np.nanquantile(med, [0.025, 0.975])
                if k == "spread":
                    lo_, hi_ = np.exp(lo_), np.exp(hi_)
                vals = g[f"{k}_router"]
                cells.append(
                    dict(
                        metric=k,
                        task=task,
                        condition=cond,
                        family=family,
                        features=len(g),
                        median_router=float(np.exp(np.log(vals).median()))
                        if k == "spread"
                        else vals.median(),
                        median_lower=lo_,
                        median_upper=hi_,
                        median_body=g[f"{k}_body"].median(),
                        features_test_q_below_005=int((g[f"{k}_q"] < ALPHA).sum()),
                        features_router_better=int(
                            (g[f"{k}_router_effect"] == "better").sum()
                        ),
                        features_router_worse=int(
                            (g[f"{k}_router_effect"] == "worse").sum()
                        ),
                    )
                )
        out["loa_halfwidth_router"] = routed["loa_halfwidth"]
        out["ccc_router_lower_lin"], out["ccc_router_upper_lin"] = (
            routed["ccc_lower_lin"],
            routed["ccc_upper_lin"],
        )
    OUT.mkdir(exist_ok=True)
    out.to_csv(OUT / "agreement_metrics_features.csv", index=False)
    pd.DataFrame(cells).to_csv(OUT / "agreement_metrics_cells.csv", index=False)
    print(f"Saved {OUT / 'agreement_metrics_features.csv'} ({len(out)} features)")


# Per metric: core range on the axis scale (log2 for spread), stub bins outside it (order kept, scale not), ticks,
# shaded band (published rule of thumb, None where there is none), axis title, and what a filled dot means.
AXES = {
    "pearson": dict(
        core=(0, 1),
        below="<0",
        ticks={0: "0", 0.5: "0.5", 1: "1"},
        band=(0.70, 9),
        band_label="r ≥ 0.70 (strong)",
        title="Pearson's r with the worn IMU",
        test="r > 0",
    ),
    "spearman": dict(
        core=(0, 1),
        below="<0",
        ticks={0: "0", 0.5: "0.5", 1: "1"},
        band=(0.70, 9),
        band_label="ρ ≥ 0.70 (strong)",
        title="Spearman's ρ with the worn IMU",
        test="ρ > 0",
    ),
    "ccc": dict(
        core=(0, 1),
        below="<0",
        ticks={0: "0", 0.5: "0.5", 1: "1"},
        band=(0.90, 9),
        band_label="CCC ≥ 0.90 (moderate or better)",
        title="Lin's concordance correlation coefficient (CCC) with the worn IMU",
        test="CCC > 0",
    ),
    "cb": dict(
        core=(0, 1),
        ticks={0: "0", 0.5: "0.5", 1: "1"},
        band=None,
        title="Accuracy factor $C_b$ = CCC / r  (1 = same mean and spread as the worn IMU)",
        test="mean or spread differs",
    ),
    "bias": dict(
        core=(-2, 2),
        below="<−2",
        above=">2",
        ticks={-2: "−2", -1: "−1", 0: "0", 1: "1", 2: "2"},
        band=(-0.2, 0.2),
        band_label="|bias| < 0.2 (trivial)",
        title="Bias, camera − worn IMU, in between-person SDs of the worn IMU",
        test="bias ≠ 0",
    ),
    "spread": dict(
        core=(-2, 2),
        below="<¼",
        above=">4",
        ticks={-2: "¼", -1: "½", 0: "1", 1: "2", 2: "4"},
        band=(np.log2(0.8), np.log2(1.25)),
        band_label="0.80 to 1.25",
        title="Spread ratio, between-person SD of the camera / of the worn IMU",
        test="spread differs",
    ),
    "nrmse": dict(
        core=(0, 3),
        above=">3",
        ticks={0: "0", 1: "1", 2: "2", 3: "3"},
        band=None,
        title="Error relative to the spread of people, RMSE / between-person SD of the worn IMU",
        test="NRMSE < 1",
    ),
}
SAT = {
    "pearson": 0.5,
    "spearman": 0.5,
    "ccc": 0.5,
    "cb": 1,
    "bias": 4,
    "spread": 2,
    "nrmse": 6,
}  # distance beyond the core that fills a stub
DARK, PINK = (
    "#6e6e6e",
    "#ea9797",
)  # PINK = RED half way to white: the 3D body value where a red line starts


class StartEnd(HandlerTuple):
    """Legend key for an improved feature: faint line, pink start dot at the left end, red end dot at the right end."""

    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        line, start, end = orig_handle
        y = height / 2 - ydescent
        x0, x1 = -xdescent + 0.15 * width, -xdescent + 0.85 * width
        out = [
            Line2D(
                [x0, x1],
                [y, y],
                color=line.get_color(),
                lw=line.get_linewidth(),
                alpha=line.get_alpha(),
            )
        ]
        for x, h in ((x0, start), (x1, end)):
            out.append(
                Line2D(
                    [x],
                    [y],
                    marker="o",
                    ls="none",
                    color=h.get_color(),
                    ms=h.get_markersize(),
                )
            )
        for artist in out:
            artist.set_transform(trans)
        return out


def scale(name, v):
    v = np.asarray(v, float)
    return np.log2(v) if name == "spread" else v


def geometry(name):
    a = AXES[name]
    lo, hi = a["core"]
    w = hi - lo
    stub, gap = (
        (0.2 * w, 0.1 * w)
        if not ("below" in a and "above" in a)
        else (0.13 * w, 0.065 * w)
    )
    left = (lo - gap - stub, lo - gap) if "below" in a else None
    right = (hi + gap, hi + gap + stub) if "above" in a else None
    xlim = (
        (left[0] if left else lo) - 0.03 * w,
        (right[1] if right else hi) + 0.03 * w,
    )
    return lo, hi, left, right, xlim


def position(name, v):
    lo, hi, left, right, _ = geometry(name)
    t = scale(name, v)
    pos = np.clip(t, lo, hi)
    if left:
        pos = np.where(
            t < lo,
            left[1] - (left[1] - left[0]) * np.minimum(1, (lo - t) / SAT[name]),
            pos,
        )
    if right:
        pos = np.where(
            t > hi,
            right[0] + (right[1] - right[0]) * np.minimum(1, (t - hi) / SAT[name]),
            pos,
        )
    return pos


def draw(name):
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    feat = pd.read_csv(OUT / "agreement_metrics_features.csv", keep_default_na=False)
    a = AXES[name]
    lo, hi, left, right, xlim = geometry(name)
    unit = (xlim[1] - xlim[0]) / 1.36  # sina bandwidth as in icc_agreement.py
    W, LEFT, RIGHT, GAP, GAP_STANDING = (
        7.1,
        1.33,
        0.04,
        0.07,
        0.16,
    )  # inches, as icc_agreement.py
    HEAD, ROW, AXIS, LEGEND = 0.36, 0.27, 0.36, 0.30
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
            ax.set_xlim(*xlim)
            ax.set_ylim(len(ROWS) - 0.5, -0.5)
            if a["band"]:
                ax.axvspan(
                    max(a["band"][0], lo),
                    min(a["band"][1], xlim[1]),
                    color=BAND,
                    lw=0,
                    zorder=0,
                )
            for tick in a["ticks"]:
                if tick not in (lo, hi) or name in ("bias", "spread"):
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
                routed, body = (
                    position(name, g[f"{name}_router"]),
                    position(name, g[f"{name}_body"]),
                )
                y = r + sina(routed / unit, rng)
                up = (g[f"{name}_router_effect"] == "better").to_numpy()
                sig = (g[f"{name}_q"].astype(float) < ALPHA).to_numpy()
                sig_body = (g[f"{name}_body_q"].astype(float) < ALPHA).to_numpy()
                for keep, color in ((~up, GREY), (up, RED)):
                    if keep.any():
                        if color == RED:
                            ax.hlines(
                                y[keep],
                                body[keep],
                                routed[keep],
                                color=RED,
                                lw=0.45,
                                alpha=0.5,
                                zorder=3,
                            )
                            # start of the line = 3D body alone, filled or open by the same test on the body's values
                            ax.scatter(
                                body[keep & sig_body],
                                y[keep & sig_body],
                                s=3.2,
                                color=PINK,
                                lw=0,
                                zorder=3.5,
                            )
                            ax.scatter(
                                body[keep & ~sig_body],
                                y[keep & ~sig_body],
                                s=3.2,
                                facecolors="white",
                                edgecolors=PINK,
                                lw=0.45,
                                zorder=3.5,
                            )
                        ax.scatter(
                            routed[keep & sig],
                            y[keep & sig],
                            s=4.2,
                            color=DARK if color == GREY else RED,
                            lw=0,
                            zorder=4,
                        )
                        ax.scatter(
                            routed[keep & ~sig],
                            y[keep & ~sig],
                            s=4.2,
                            facecolors="white",
                            edgecolors=color,
                            lw=0.45,
                            zorder=4,
                        )
                if len(g) >= 3:
                    m = position(
                        name,
                        np.exp2(np.median(scale(name, g[f"{name}_router"])))
                        if name == "spread"
                        else g[f"{name}_router"].median(),
                    )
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
            two_sided = bool(
                left and right
            )  # narrow stubs: their labels replace the edge labels
            ticks = {
                t: ("" if two_sided and t in (lo, hi) else lab)
                for t, lab in a["ticks"].items()
            }
            if left:
                ticks[sum(left) / 2] = a["below"]
            if right:
                ticks[sum(right) / 2] = a["above"]
            ax.set_xticks(list(ticks), list(ticks.values()))
            ax.tick_params(
                axis="x",
                length=2,
                width=0.5,
                color=MUTED,
                labelcolor=MUTED,
                labelsize=7 if len(ticks) <= 5 else 6.3,
                pad=1.5,
            )
            for seg in [
                s for s in (left, (lo, hi), right) if s
            ]:  # broken baseline: stub bins are not on the scale
                ax.plot(
                    list(seg),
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
        for label, i, j in (("Moving tasks", 0, 3), ("Standing", 4, 5)):
            xa, xb, yb = lefts[i], lefts[j] + width, bottom + height + 0.21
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
            a["title"],
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=INK,
        )
        handles = [
            Line2D([], [], marker="o", ls="none", color=DARK, ms=3.2),
            Line2D(
                [], [], marker="o", ls="none", mfc="white", mec=GREY, mew=0.6, ms=3.2
            ),
            (
                Line2D([], [], color=RED, lw=0.6, alpha=0.5),
                Line2D([], [], marker="o", ls="none", color=PINK, ms=2.8),
                Line2D([], [], marker="o", ls="none", color=RED, ms=3.3),
            ),
            Line2D([], [], marker="|", ls="none", color=INK, ms=7, mew=1.1),
        ]
        labels = [
            f"Test: {a['test']} (q < 0.05)",
            "Test not significant",
            "Improved by the router: 3D body alone (pink) → router (red)",
            "Median",
        ]
        if a["band"]:
            handles.append(Patch(color=BAND))
            labels.append(a["band_label"])
        fig.legend(
            handles[:2],
            labels[:2],
            loc="lower center",
            bbox_to_anchor=(centre / W, 0.13 / H),
            ncol=2,
            frameon=False,
            fontsize=7.3,
            handlelength=1.6,
            columnspacing=1.6,
            borderpad=0,
        )
        fig.legend(
            handles[2:],
            labels[2:],
            loc="lower center",
            bbox_to_anchor=(centre / W, 0),
            ncol=len(handles) - 2,
            frameon=False,
            fontsize=7.3,
            handlelength=2.2,
            columnspacing=1.6,
            borderpad=0,
            handler_map={tuple: StartEnd()},
        )
        for suffix in ("png", "pdf"):
            fig.savefig(OUT / f"fig_agreement_{name}.{suffix}")
        plt.close(fig)
    print(f"Saved {OUT / f'fig_agreement_{name}.png'} ({W} x {H:.2f} in)")


if __name__ == "__main__":
    if "draw" not in sys.argv[1:]:
        build()
    for metric in NAMES:
        draw(metric)
