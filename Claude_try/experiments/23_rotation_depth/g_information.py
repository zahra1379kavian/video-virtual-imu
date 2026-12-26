"""Step G. Geometry-free test for experiment 2: does the second camera carry the walking-direction motion at all?

The geometric estimate of step E can fail for two different reasons: the information is not in the second view, or
the camera directions fitted from the body model are too inaccurate to extract it. This step separates them. It also
guards against a false positive: in gait the forward and the vertical trunk accelerations are phase-locked, so a tilted
camera that mixes a little vertical motion into the estimate could correlate with the worn forward signal without
measuring any forward motion.

For every person, trunk site, camera pair and walking direction, the worn walking-direction acceleration of one clip is
predicted by a linear combination of image-plane accelerations whose coefficients are fitted on that person's OTHER
clips (leave one clip out; this uses worn data, so it is an upper bound, not a virtual sensor):
  one        the body-model camera's two image accelerations
  one+phase  the same plus their quadrature (Hilbert) copies: what phase-locking alone can predict
  two        both cameras' four image accelerations: best possible linear geometry, no phase shifts
  two+phase  both cameras plus quadrature copies
`two - one+phase` > 0 means the second camera carries walking-direction motion beyond what phase-locking gives.
The geometric estimate ("multi", nothing fitted to worn data) and the body model are scored on the same clips.

Second test, on the geometric estimate itself (gain matrix). Each estimated axis (walking direction, lateral,
vertical) is regressed on the three worn axes and their quadrature copies, pooled over a person's clips of one camera
pair and direction. The worn signals are the regressors, so noise in the estimate does not bias the coefficients.
A faithful measurement has gain 1 on its own axis and 0 on the others; an estimate that only correlates with the worn
walking-direction signal because vertical motion leaks into it has gain near 0 on its own axis and a non-zero gain on
the vertical. Partial r: correlation of estimate and worn on the same axis after the other two worn axes (and their
quadrature copies) have been regressed out of both.
"""
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import hilbert

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, corr, vimu  # noqa: E402
from f_report import fmt  # noqa: E402

BANDS = {"mid": (1.0, 3.0), "high": (3.0, 6.0)}
TARGETS = {"walk": 0, "lat": 1, "vert": 2}


def prepare(sig, lo, hi):
    fs = sig["fs"]
    edge = int(0.25 * fs)
    f = lambda x: vimu.band(x.astype(float), fs, lo, hi)
    image = f(sig["image"])
    quad = np.imag(hilbert(image, axis=0))
    cut = slice(edge, -edge)
    worn = f(sig["worn"])
    return dict(image=image[cut], quad=quad[cut], worn=worn[cut], worn_quad=np.imag(hilbert(worn, axis=0))[cut],
                multi=f(sig["multi"])[cut], body=f(sig["body"])[cut])


def gain_rows(key, data, band):
    """Gain matrix and partial correlations of the geometric estimate and the body model for one group of clips."""
    subject, site, main_cam, other, away = key
    worn = np.vstack([d["worn"] for d in data])
    quad = np.vstack([d["worn_quad"] for d in data])
    design = np.hstack([worn, quad])                                   # columns: walk, lat, vert, then quadrature copies
    row = dict(subject=subject, site=site, cameras=f"{main_cam}+{other}", away=away, band=band, clips=len(data),
               seconds=len(worn) / 128.0)
    for method in ("multi", "body"):
        est = np.vstack([d[method] for d in data])
        coef = np.linalg.lstsq(design, est, rcond=None)[0]             # (6, 3): regressors x estimated axes
        for a, target in enumerate(TARGETS):
            for b, source in enumerate(TARGETS):
                row[f"{method}_{target}_from_{source}"] = coef[b, a]
                row[f"{method}_{target}_from_{source}_q"] = coef[3 + b, a]
            others = np.delete(design, [a, 3 + a], axis=1)
            res_e = est[:, a] - others @ np.linalg.lstsq(others, est[:, a], rcond=None)[0]
            res_w = worn[:, a] - others @ np.linalg.lstsq(others, worn[:, a], rcond=None)[0]
            row[f"{method}_{target}_partial_r"] = corr(res_e, res_w)
            row[f"{method}_{target}_r"] = corr(est[:, a], worn[:, a])
    row["worn_walk_vert_r"] = corr(worn[:, 0], worn[:, 2])
    explained = worn[:, 0] - np.delete(design, [0, 3], axis=1) @ np.linalg.lstsq(np.delete(design, [0, 3], axis=1), worn[:, 0], rcond=None)[0]
    row["worn_walk_unexplained"] = float(explained.std() / (worn[:, 0].std() + 1e-12))
    return row


def main():
    signals = pickle.load(open(OUT / "e_depth_signals.pkl", "rb"))
    groups = defaultdict(list)
    for s in signals:
        if len(s["worn"]) >= 2.5 * s["fs"] and np.isfinite(s["image"]).all() and np.isfinite(s["worn"]).all():
            groups[(s["subject"], s["site"], s["main"], s["other"], s["away"])].append(s)
    rows, gains = [], []
    for (subject, site, main_cam, other, away), clips in groups.items():
        if len(clips) < 3:
            continue
        for band, (lo, hi) in BANDS.items():
            data = [prepare(c, lo, hi) for c in clips]
            gains.append(gain_rows((subject, site, main_cam, other, away), data, band))
            designs = {"one": lambda d: d["image"][:, :2], "one+phase": lambda d: np.hstack([d["image"][:, :2], d["quad"][:, :2]]),
                       "two": lambda d: d["image"], "two+phase": lambda d: np.hstack([d["image"], d["quad"]]),
                       "other": lambda d: d["image"][:, 2:]}
            for k, held in enumerate(data):
                rest = [d for j, d in enumerate(data) if j != k]
                row = dict(subject=subject, site=site, cameras=f"{main_cam}+{other}", away=away, band=band, clips=len(clips))
                for target, col in TARGETS.items():
                    y_train = np.concatenate([d["worn"][:, col] for d in rest])
                    y = held["worn"][:, col]
                    for name, design in designs.items():
                        coef = np.linalg.lstsq(np.vstack([design(d) for d in rest]), y_train, rcond=None)[0]
                        row[f"{target}_{name}"] = corr(design(held) @ coef, y)
                    row[f"{target}_multi"] = corr(held["multi"][:, col], y)
                    row[f"{target}_body"] = corr(held["body"][:, col], y)
                rows.append(row)
    t = pd.DataFrame(rows)
    g = pd.DataFrame(gains)
    with open(OUT / "g_information.pkl", "wb") as f:
        pickle.dump(t, f)
    with open(OUT / "g_gains.pkl", "wb") as f:
        pickle.dump(g, f)
    pd.set_option("display.width", 250)
    print("clips", len(t) // 2, "people", t.subject.nunique(), "groups", len(groups))
    names = ["one", "one+phase", "other", "two", "two+phase", "multi", "body"]
    for band in BANDS:
        sub = t[t.band.eq(band)]
        p = sub.groupby("subject").median(numeric_only=True)
        print(f"\n== {band} band: leave-one-clip-out r with the worn trunk acceleration (per person median, mean over people) ==")
        for target in TARGETS:
            print(f"{target:5s} " + " | ".join(f"{n} {p[f'{target}_{n}'].mean():.2f}" for n in names))
        print("walking direction, two - one:        ", fmt(p["walk_two"] - p["walk_one"]))
        print("walking direction, two - one+phase:  ", fmt(p["walk_two"] - p["walk_one+phase"]))
        print("walking direction, two+phase - one+phase:", fmt(p["walk_two+phase"] - p["walk_one+phase"]))
        print("walking direction, multi (geometric) - one+phase:", fmt(p["walk_multi"] - p["walk_one+phase"]))
        print("walking direction, multi (geometric) - body:", fmt(p["walk_multi"] - p["walk_body"]))
        by = sub.groupby(["cameras", "subject"]).median(numeric_only=True).reset_index().groupby("cameras")
        print(by[[f"walk_{n}" for n in names]].mean().round(2).assign(people=by.size()).to_string())
    for band in BANDS:
        q = g[g.band.eq(band)].groupby("subject").median(numeric_only=True)
        print(f"\n== {band} band: gain matrix of the estimates on the worn axes (per person median over groups, mean over people;"
              f" people {len(q)}, groups {int(g.band.eq(band).sum())}) ==")
        for method in ("multi", "body"):
            print(method, "(rows: estimated axis; columns: worn walk, lat, vert in phase | in quadrature)")
            for target in TARGETS:
                print(f"  {target:5s} " + "  ".join(f"{q[f'{method}_{target}_from_{src}'].mean():6.2f}" for src in TARGETS) + "  | "
                      + "  ".join(f"{q[f'{method}_{target}_from_{src}_q'].mean():6.2f}" for src in TARGETS))
            print(f"  own-axis gain, walking direction: {fmt(q[f'{method}_walk_from_walk'])}")
            print(f"  vertical leak into walking direction: {fmt(q[f'{method}_walk_from_vert'])} | quadrature {fmt(q[f'{method}_walk_from_vert_q'])}")
            for target in TARGETS:
                print(f"  {target:5s} r {fmt(q[f'{method}_{target}_r'])} | partial r {fmt(q[f'{method}_{target}_partial_r'])}")
        print("  partial r, walking direction, multi - body:", fmt(q.multi_walk_partial_r - q.body_walk_partial_r))
        print(f"  worn walking-direction vs worn vertical r {q.worn_walk_vert_r.mean():.2f};"
              f" share of worn walking-direction amplitude not predictable from worn lateral+vertical {q.worn_walk_unexplained.mean():.2f}")


if __name__ == "__main__":
    main()
