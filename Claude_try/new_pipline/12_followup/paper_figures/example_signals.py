"""Example lumbar acceleration: worn IMU against GVHMR and against the revised model.

Needs participant-level signals, so it runs in the study environment. From the repository root:
    source Claude_try/new_pipline/env.sh
    "$py" 12_followup/paper_figures/example_signals.py

One evaluation clip per task, chosen by rule and not by eye: the clip whose lumbar correlation for the revised
model (0.1-6 Hz, stored in private/all_waves.pkl) is the median of that task. Processing follows the scoring of
03b_uncertainty/test.py: frozen video-to-worn lag, longest stretch valid for every source, 0.1-6 Hz, and the
rotation fitted on the other half of the stretch. The trace is the component along the worn signal's main axis;
r is over all three axes of the whole stretch.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import sync
import vimu
from labels import METHOD, MODEL, TASK
from layout import BLUE, GRID, INK, MUTED, OUT, TEAL, canvas, save

ROOT = Path(__file__).resolve().parents[2]
BODY = ROOT / "01b_body/private"
QUIET = ROOT / "12_followup/private/sets" / MODEL
SECONDS = {"walk": 5, "sit_to_stand": 12, "sway": 20}
WORN = "#7f929c"


def median_clip(scores, task):
    s = scores[scores.task.eq(task)].set_index("clip_id").r.dropna().sort_values()
    return s.index[(len(s) - 1) // 2]


def signals(cid):
    c = vimu.load(cid)
    fs = float(c["fs"])
    lag = sync.lag_samples(cid, fs)
    refined = QUIET / f"{cid}.npz"
    paths = {"gv": BODY / "gv" / f"{cid}.npz", MODEL: refined if refined.exists() else BODY / "htdref" / f"{cid}.npz"}
    x = {}
    for name, path in paths.items():
        with np.load(path) as f:
            x[name] = f["acc"][0].astype(float)
    y = np.roll(c["real_acc"][0], -lag, axis=0)
    ok = np.roll(c["real_valid"][0], -lag) & c["body_valid"][0] & np.isfinite(y).all(1)
    for a in x.values():
        ok &= np.isfinite(a).all(1)
    if lag > 0:
        ok[-lag:] = False
    if lag < 0:
        ok[:-lag] = False
    sl = vimu.longest(ok)
    y = vimu.band(y[sl], fs, .1, 6.)
    axis = np.linalg.svd(y, full_matrices=False)[2][0]
    out, r = {"worn": y @ axis}, {}
    for name, a in x.items():
        a = vimu.cross_half(vimu.band(a[sl], fs, .1, 6.), y)
        out[name] = a @ axis
        r[name] = vimu.scores(a, y)["r"]
    return fs, out, r


def main():
    scores = pd.read_pickle(ROOT / "12_followup/private/all_waves.pkl")
    scores = scores[scores.signal.eq("acc") & scores.site.eq(0) & scores.band.eq("full") & scores.method.eq(MODEL)]
    fig = canvas(560, 265)
    axes = fig.subplots(2, len(SECONDS), sharex="col", sharey="col",
                        gridspec_kw=dict(left=.115, right=.99, bottom=.16, top=.8, wspace=.33, hspace=.18))
    colors = {"gv": BLUE, MODEL: TEAL}
    for j, (task, seconds) in enumerate(SECONDS.items()):
        cid = median_clip(scores, task)
        fs, x, r = signals(cid)
        n = min(len(x["worn"]), int(seconds * fs))
        start = (len(x["worn"]) - n) // 2
        t = np.arange(n) / fs
        stored = scores.set_index("clip_id").r[cid]
        print(f"{task}: clip {cid}, {len(x['worn'])/fs:.1f} s valid, r {r['gv']:.3f} / {r[MODEL]:.3f}, stored {stored:.3f}")
        for i, name in enumerate(("gv", MODEL)):
            ax = axes[i, j]
            ax.plot(t, x["worn"][start:start + n], color=WORN, lw=1.5)
            ax.plot(t, x[name][start:start + n], color=colors[name], lw=1.15)
            ax.text(.985, .985, f"r = {r[name]:.2f}".replace("-", "−"), transform=ax.transAxes, ha="right", va="top",
                    fontsize=12.5, color=colors[name])
            ax.set_xlim(0, seconds)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="y", color=GRID, lw=.6)
            ax.set_axisbelow(True)
            ax.tick_params(length=3, color=MUTED)
            ax.spines[["left", "bottom"]].set_color(MUTED)
        low, high = axes[0, j].get_ylim()
        axes[0, j].set_ylim(low, high + .28 * (high - low))          # clear space for the correlation
        axes[0, j].set_title(TASK[task], fontweight="bold", fontsize=15, color=INK, pad=6)
        axes[1, j].set_xlabel("Time (s)")
    fig.supylabel("Lumbar acceleration (m/s²)", x=.012, fontsize=15)
    handles = [Line2D([], [], color=c, lw=2) for c in (WORN, BLUE, TEAL)]
    fig.legend(handles, [METHOD["worn"], METHOD["gv"], METHOD[MODEL]], ncol=3, loc="upper center",
               bbox_to_anchor=(.56, 1.0), columnspacing=2.2, handlelength=1.6, borderaxespad=0)
    save(fig, OUT / "reviewer_checks" / "01_example_signals", tight=True)


if __name__ == "__main__":
    main()
