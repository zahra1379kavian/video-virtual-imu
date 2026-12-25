"""12g. Controlled test: frame rate, position noise and clock offset, one at a time, on a known motion.

The worn sensors give a motion whose true accelerometer signal is known: orientation from the vendor's fusion, position
by integrating the worn translational acceleration twice (0.1 Hz high-pass). That motion is then "filmed": sampled at
30 or 10 frames/s, optionally with white position noise per frame or with a clock offset, and passed through the study's
own path (zero-phase low-pass at 6 Hz, or 4 Hz for 10 frames/s; cubic spline to 128 Hz; second difference; rotation into
the sensor frame). The result is scored against the worn accelerometer like any method (no rotation fitting needed).

  rate30, rate10          perfect measurement at each frame rate
  noise 0.3 / 1 / 3 mm    at 30 frames/s, white noise on each position sample and axis
  lag 20 / 40 / 60 / 80   at 30 frames/s, the video clock ahead of the sensor clock by that many ms
Nothing is estimated from video here: the experiment isolates what each factor costs in each band.
"""
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation, RotationSpline

import vimu

OUT = Path(os.environ["CLAUDE_TRY"]) / "tables/12_frequency"
UP = np.array([0.0, 0.0, 9.80665])
BANDS = {"0.1-1": (0.1, 1.0), "1-3": (1.0, 3.0), "3-4.5": (3.0, 4.5), "4.5-6": (4.5, 6.0), "0.1-6": (0.1, 6.0)}
VARIANTS = {"rate30": (30, 0.0, 0.0), "rate10": (10, 0.0, 0.0), "noise0.3mm": (30, 0.3e-3, 0.0), "noise1mm": (30, 1e-3, 0.0),
            "noise3mm": (30, 3e-3, 0.0), "lag20ms": (30, 0.0, 0.020), "lag40ms": (30, 0.0, 0.040), "lag60ms": (30, 0.0, 0.060),
            "lag80ms": (30, 0.0, 0.080)}


def integrate_twice(acc, fs):
    """Position from acceleration in the frequency domain, nothing below 0.1 Hz; odd-reflected to limit edge effects."""
    n = len(acc)
    pad = min(n - 1, int(4 * fs))
    x = np.pad(acc - acc.mean(0), ((pad, pad), (0, 0)), mode="reflect", reflect_type="odd")
    f = np.fft.rfftfreq(len(x), 1 / fs)
    w = 2 * np.pi * np.maximum(f, 1e-6)
    gain = -1.0 / w ** 2 * (f ** 4 / (f ** 4 + 0.1 ** 4))            # second-order high-pass at 0.1 Hz, zero phase
    return np.fft.irfft(np.fft.rfft(x, axis=0) * gain[:, None], n=len(x), axis=0)[pad: pad + n]


def film(t, pos, rot, rate, sigma, lag, rng, fs):
    """Sample the motion at `rate`, add noise, run the study's path back to the sensor's samples."""
    frames = np.arange(t[0], t[-1], 1.0 / rate)
    p = CubicSpline(t, pos, axis=0)(frames) + sigma * rng.standard_normal((len(frames), 3))
    q = rot(frames).as_quat()
    flip = np.cumprod(np.where(np.einsum("ij,ij->i", q[1:], q[:-1]) < 0, -1.0, 1.0))
    q[1:] *= flip[:, None]
    cut = 6.0 if rate >= 30 else 4.0
    sos = butter(4, cut, fs=rate, output="sos")
    p, q = sosfiltfilt(sos, p, axis=0), sosfiltfilt(sos, q, axis=0)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    inside = (t >= frames[0] + lag) & (t <= frames[-1] + lag)
    tt = t[inside] - lag                                              # video clock ahead: its samples are read too early
    p128 = CubicSpline(frames, p, axis=0)(tt)
    r128 = RotationSpline(frames, Rotation.from_quat(q))(tt)
    lin = np.gradient(np.gradient(p128, 1 / fs, axis=0), 1 / fs, axis=0)
    out = np.full((len(t), 3), np.nan)
    out[inside] = r128.inv().apply(lin + UP)
    return out


def one(row):
    clip = vimu.load(row["clip_id"])
    fs = float(clip["fs"])
    t = clip["t"].astype(float)
    rng = np.random.default_rng(abs(hash(row["clip_id"])) % 2 ** 32)
    rows = []
    for i, name in enumerate(vimu.NAMES):
        a, q = clip["real_acc"][i].astype(float), clip["real_quat"][i].astype(float)
        if not (clip["real_valid"][i].all() and np.isfinite(a).all() and np.isfinite(q).all()) or len(t) < 6 * fs:
            continue
        rot = Rotation.from_quat(q[:, [1, 2, 3, 0]])
        pos = integrate_twice(rot.apply(a) - UP, fs)
        spline = RotationSpline(t, rot)
        edge = int(1.0 * fs)
        for variant, (rate, sigma, lag) in VARIANTS.items():
            est = film(t, pos, spline, rate, sigma, lag, rng, fs)
            ok = np.isfinite(est).all(1)
            ok[:edge] = False
            ok[-edge:] = False
            for label, (lo, hi) in BANDS.items():
                x, y = vimu.band(np.nan_to_num(est), fs, lo, hi)[ok], vimu.band(a, fs, lo, hi)[ok]
                s = vimu.scores(x, y)
                rows.append(dict(site=name, variant=variant, band=label, r=s["r"], ratio=s["ratio"]))
    return [x | dict(clip_id=row["clip_id"], subject=row["subject"], task=row["task"]) for x in rows]


if __name__ == "__main__":
    cat = vimu.catalog("evaluation")
    cat = cat.groupby(["subject", "task"], group_keys=False).apply(lambda g: g.sample(min(len(g), 3), random_state=0))
    with ProcessPoolExecutor(8) as pool:
        table = pd.DataFrame([x for part in pool.map(one, cat.to_dict("records"), chunksize=4) for x in part])
    table["group"] = table.site.map(dict(zip(vimu.NAMES, vimu.GROUP)))
    table.to_pickle(vimu.PRIVATE / "12g_sampling_noise_lag.pkl")
    s = vimu.by_person(table, ["r", "ratio"], ["task", "group", "variant", "band"])
    s.round(3).to_csv(OUT / "g_sampling_noise_lag_by_group.csv", index=False)
    mean = s.groupby(["task", "variant", "band"])[["r", "ratio"]].mean().reset_index()
    mean.round(3).to_csv(OUT / "g_sampling_noise_lag.csv", index=False)
    pd.set_option("display.width", 250)
    print("clips", table.clip_id.nunique())
    t = mean.pivot_table(index=["task", "variant"], columns="band", values="r")[list(BANDS)]
    print(t.reindex(list(VARIANTS), level=1).round(2).to_string())
