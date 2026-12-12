"""Pearson's r agreement figure in two, like the ICC split (plot_icc_agreement.py). Requested 10 Dec 2026.

  Figure A  fig_pearson_A_body_alone      Every feature of the five tasks at Pearson's r between the 3D body alone and
                                          the worn IMU. Filled dot = r > 0 after Benjamini-Hochberg over the 1,164 features
                                          (q < 0.05, one-sided t; column pearson_body_q of agreement_metrics_features.csv),
                                          open = not significant. Black bar = median, grey band = r >= 0.70 ("strong"),
                                          '<0' = every r below 0 (order kept, scale not).
  Figure B  fig_pearson_B_router_change   Every standing feature at the change in r, router - 3D body alone. Blue (red) =
                                          change >= +0.05 (<= -0.05) and its paired 95 % interval above (below) zero,
                                          light grey = no clear change, black bar = median. Rows with fewer than 10
                                          features are half height.

Neither figure has an axis title or legend (user, 10 Dec): the caption must give them, and say that the moving tasks are
left out of Figure B because the router keeps the 3D body there (the run prints the largest moving-task change).

Change = max(router r, 0) - max(3D body r, 0), as for ICC: a camera that orders people backwards measures no better than
one with r = 0. The interval uses the 2,000 resamples of people of icc_agreement.py and correlation_metrics.py, floored the
same way. Not corrected for the number of features: descriptive.

Run from method1_fixed/ (about 20 s):
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 ../../../../.venv/bin/python -B main_figures/plot_pearson_agreement.py
Add `draw` to redraw from the saved table. Stops if its r values differ from agreement_metrics_features.csv.

Writes into main_figures/agreement_metrics/: pearson_body_model.png/.pdf, pearson_router_change.png/.pdf and
pearson_router_change_features.csv (every feature: r of both methods, the body's q value, floored change, interval, effect).
"""

from pathlib import Path
import sys
import warnings

from matplotlib import font_manager
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import correlation_metrics as am
from icc_agreement import KEYS, SEED, DRAWS, MIN_CHANGE
from plot_icc_agreement import floor, draw_body, draw_change

NAME, BAND = "pearson", 0.70
OUT = am.OUT
TABLE = OUT / f"{NAME}_router_change_features.csv"


def build():
    feat, values, subjects = am.load()
    stored = pd.read_csv(
        OUT / "agreement_metrics_features.csv",
        dtype={k: str for k in KEYS},
        keep_default_na=False,
    )
    assert (stored[KEYS].to_numpy() == feat[KEYS].to_numpy()).all(), (
        "feature order differs from agreement_metrics_features.csv"
    )
    samples = np.random.default_rng(SEED).integers(
        0, len(subjects), (DRAWS, len(subjects))
    )  # the atlas's resamples
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        body, routed = (
            am.metrics(values["worn"], values["body"])[NAME],
            am.metrics(values["worn"], values["routed"])[NAME],
        )
        for mine, theirs in ((body, f"{NAME}_body"), (routed, f"{NAME}_router")):
            assert np.allclose(mine, stored[theirs].astype(float), equal_nan=True), (
                f"{theirs} differs from agreement_metrics_features.csv"
            )
        draws = np.array(
            [
                floor(am.metrics(values["worn"][i], values["routed"][i])[NAME])
                - floor(am.metrics(values["worn"][i], values["body"][i])[NAME])
                for i in samples
            ]
        )
        lower, upper = (
            np.nanquantile(draws, 0.025, axis=0),
            np.nanquantile(draws, 0.975, axis=0),
        )
    out = stored[
        KEYS
        + [
            "family",
            "paired_people",
            f"{NAME}_body",
            f"{NAME}_router",
            f"{NAME}_body_q",
        ]
    ].copy()
    out["change_floored"] = floor(routed) - floor(body)
    out["change_lower"], out["change_upper"] = lower, upper
    out["router_effect"] = np.select(
        [
            (out.change_floored >= MIN_CHANGE) & (lower > 0),
            (out.change_floored <= -MIN_CHANGE) & (upper < 0),
        ],
        ["higher", "lower"],
        "no clear change",
    )
    out.to_csv(TABLE, index=False)
    moving = out[out.task != "sway"]
    big = moving.loc[moving.change_floored.abs().idxmax()]
    print(
        f"Moving tasks: {len(moving)} features, {(moving.router_effect != 'no clear change').sum()} clear changes; "
        f"largest {big.change_floored:+.3f} ({big.task} {big.feature} {big.side} {big.sensors}, {big.router_effect})"
    )


def draw():
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    feat = pd.read_csv(TABLE, keep_default_na=False, dtype={k: str for k in KEYS})
    draw_body(
        feat,
        value=f"{NAME}_body",
        band=BAND,
        filled=feat[f"{NAME}_body_q"].astype(float) < am.ALPHA,
        path=OUT / "pearson_body_model",
    )
    draw_change(feat, path=OUT / "pearson_router_change")


if __name__ == "__main__":
    if "draw" not in sys.argv[1:]:
        build()
    draw()
