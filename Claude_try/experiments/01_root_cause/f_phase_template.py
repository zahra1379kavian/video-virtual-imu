"""Step 1f. A ceiling for learned priors in walking: how much of the worn signal is a function of gait phase?

Gait phase is read from the WORN shank gyroscopes (so phase is error-free), and each site's worn signal is
modelled as a smooth periodic function of that phase (Fourier series, 6 harmonics, both legs' phases).
  population template   the function is fitted on other people and scaled by the clip's cadence only
  personal template     the function is fitted on the same person's other clips (what is periodic at all)
Both use worn data and are ceilings, not methods: a model that sees only video cannot know phase better
than this, and a model that only learned "average gait" cannot beat the population template.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt

import dataset
import splits
import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/01_root_cause"
HARMONICS = 6
SHANKS = [5, 6]
PITCH = 1                     # body-frame Y (left): sagittal-plane rotation


def phases(clip, source="real"):
    """Stride phase of each leg from the shank pitch rate (0.5-2 Hz), via the analytic signal."""
    fs = float(clip["fs"])
    sos = butter(2, [0.5, 2.0], btype="bandpass", fs=fs, output="sos")
    out = []
    for i in SHANKS:
        g = sosfiltfilt(sos, clip[f"{source}_gyr"][i][:, PITCH].astype(float))
        out.append(np.angle(hilbert(g)))
    return np.array(out)                                   # (2, T)


def basis(phi):
    cols = [np.ones(phi.shape[1])]
    for leg in range(2):
        for h in range(1, HARMONICS + 1):
            cols += [np.cos(h * phi[leg]), np.sin(h * phi[leg])]
    return np.stack(cols, axis=1)                          # (T, 1 + 4 H)


def prepare(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    if len(clip["t"]) < 4 * fs:
        return None
    y = np.concatenate([vimu.band(dataset.flat(clip[k]), fs, 0.1, 6) for k in ("real_acc", "real_gyr")], axis=1)
    phi = phases(clip)
    phi_v = phases(clip, "body")
    edge = int(0.4 * fs)
    sl = slice(edge, len(y) - edge)                        # the analytic signal is unreliable at the ends
    b = basis(phi)[sl]
    rate = np.median(np.abs(np.diff(np.unwrap(phi[0][sl])))) * fs / (2 * np.pi)
    err = np.angle(np.exp(1j * (phi_v - phi)))[:, sl]
    return dict(clip_id=row["clip_id"], subject=row["subject"], b=b, y=y[sl], bv=basis(phi_v)[sl], stride_hz=rate,
                phase_error_deg=float(np.degrees(np.sqrt(np.mean(err ** 2)))))


def fit(items):
    xtx = sum(d["b"].T @ d["b"] for d in items)
    xty = sum(d["b"].T @ d["y"] for d in items)
    return np.linalg.solve(xtx + 1e-6 * np.trace(xtx) / len(xtx) * np.eye(len(xtx)), xty)


def score(pred, y):
    rows = []
    for k, signal in enumerate(("acc", "gyr")):
        for i, site in enumerate(vimu.NAMES):
            sl = slice(45 * k + 3 * i, 45 * k + 3 * i + 3)
            a, b = pred[:, sl], y[:, sl]
            rows.append(dict(site=site, signal=signal, **{"r": vimu.scores(vimu.cross_half(a, b), b)["r"], "r_fixed": vimu.scores(a, b)["r"]}))
    return rows


if __name__ == "__main__":
    cat = vimu.catalog()
    split = splits.people()
    cat = cat[cat.subject.isin(split["explore"] + split["development"]) & cat.task.eq("walk")]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        items = [d for d in pool.map(prepare, cat.to_dict("records"), chunksize=8) if d]
    people = sorted({d["subject"] for d in items})
    rows = []
    for person in people:
        mine = [d for d in items if d["subject"] == person]
        w_pop = fit([d for d in items if d["subject"] != person])
        for d in mine:
            rest = [e for e in mine if e is not d]
            variants = {"population template, worn phase": d["b"] @ w_pop, "population template, video phase": d["bv"] @ w_pop}
            if len(rest) >= 2:
                variants["personal template, worn phase"] = d["b"] @ fit(rest)
            for name, pred in variants.items():
                rows += [x | dict(variant=name, clip_id=d["clip_id"], subject=person) for x in score(pred, d["y"])]
    table = pd.DataFrame(rows)
    table["group"] = table.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
    summary = vimu.by_person(table, ["r", "r_fixed"], ["variant", "signal", "group"])
    summary.round(3).to_csv(OUT / "f_phase_template_walk.csv", index=False)
    pd.set_option("display.width", 250)
    print("clips", len(items), "people", len(people), "| video-vs-worn phase error (deg, RMS):", np.round(np.median([d["phase_error_deg"] for d in items]), 1),
          "| stride Hz", np.round(np.median([d["stride_hz"] for d in items]), 2))
    print(summary.pivot_table(index=["signal", "group"], columns="variant", values=["r", "r_fixed"]).round(2).to_string())
    by_site = vimu.by_person(table, ["r"], ["variant", "signal", "site"])
    by_site.round(3).to_csv(OUT / "f_phase_template_walk_by_site.csv", index=False)
