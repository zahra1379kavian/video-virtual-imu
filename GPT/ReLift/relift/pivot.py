"""Check the single-pivot restriction on measured and virtual lumbar IMUs.

No learned tracker and no extra time or axis alignment to the target. Run from
the repository root after sourcing fix_problems_in_algorithm/environment.sh.
Only summary statistics are written to disk.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
G = 9.80665
L, S = "6360", "7490"
ACC, GYRO = "Accelerometer", "Gyroscope"
T = 20
BANDS = {
    "all": (3, 40),
    "slow": (3, 10),
    "middle": (10, 20),
    "fast": (20, 30),
    "upper": (30, 40),
}


def kernels(fs):
    """sin^4(pi t/T) modulated by Fourier harmonics, derivatives 0 to 3.

    Use a uniform grid with round(20*fs) samples in the half-open interval.
    The normalization puts all weak measurements in specific-force units.
    """
    n = round(T * fs)
    k = np.arange(3, 40)
    freq = 2 * np.pi * k * fs / n
    # sin^4(u) = (3 - 4 cos(2u) + cos(4u))/8.
    lam = -2j * np.pi * np.arange(1, 42) * fs / n
    waves = np.exp(np.outer(lam, np.arange(n) / fs))
    bank = []
    for d in range(4):
        modes = (lam**d)[:, None] * waves
        terms = sum(a * modes[i : i + len(k)] for i, a in enumerate([1, -4, 6, -4, 1]))
        bank.append(terms / (16 * n * freq[:, None]))
    return k, bank


def level(a, gyro):
    """One static rotation for both channels. Heading stays unconstrained."""
    up = a.mean(axis=0)
    up /= np.linalg.norm(up)
    target = np.array([0.0, 0.0, 1.0])
    rot = Rotation.align_vectors(target, up)[0]
    w = rot.apply(gyro)
    return rot.apply(a)[:, :2], np.stack([w[:, 1], -w[:, 0]], axis=1)


def terms(bank, a, r):
    d0, d1, d2, _ = bank
    return d1 @ a, G * (d0 @ r), -(d2 @ r)


def dot(x, y):
    return np.vdot(x, y).real


def energy(x):
    return dot(x, x)


def cosine(x, y):
    return dot(x, y) / np.sqrt(energy(x) * energy(y))


def floor(a, b):
    """Minimum relative squared error for a common coefficient array."""
    return energy(a - b) / (2 * (energy(a) + energy(b)))


def window(base, worn, parts):
    h, support, _ = parts[L]
    hs, valid_s, _ = parts[S]
    fs = base["fs"]
    n = round(fs * T)
    t = base["t"]
    if len(t) < n:
        return None
    start = (len(t) - n) // 2
    sl = slice(start, start + n)
    valid = support & valid_s
    for trial in (base, worn):
        sensor = trial["sensors"][L]
        valid &= trial["valid"] & sensor["valid"]
        for key in (ACC, GYRO):
            valid &= np.isfinite(sensor["values"][key]).all(axis=1)
    if not valid[sl].all() or hs <= h:
        return None
    np.testing.assert_allclose(np.diff(t[sl]), 1 / fs, rtol=0, atol=2e-6)
    return sl


def measure_clip(row):
    from experiment import inputs, predict_site

    from sensor_reconstruction import compare_pilot

    base, worn, parts = inputs(row)
    sl = window(base, worn, parts)
    if sl is None:
        return []
    h, _, x = parts[L]
    hs, _, xs = parts[S]
    fs = base["fs"]
    source = base["sensors"][L]["values"]
    measured = worn["sensors"][L]["values"]
    virtual = predict_site("analytic_unit", source, parts[L], base["video_t"], {})
    k, bank = kernels(fs)
    a, b0, b1 = terms(bank, *level(measured[ACC][sl], measured[GYRO][sl]))
    va, vb0, vb1 = terms(bank, *level(virtual[ACC][sl], virtual[GYRO][sl]))
    b = b0 + h * b1
    vb = vb0 + h * vb1
    # A second trunk IMU is a check on shared motion. The feet are imperfect
    # quiet-site controls, evaluated with the *same* lumbar operator.
    residuals = {}
    for site, lever in [(S, hs), ("7469", h), ("7452", h)]:
        item = worn["sensors"][site]
        assert item["valid"][sl].all()
        signals = [item["values"][key][sl] for key in (ACC, GYRO)]
        assert np.isfinite(signals).all()
        sa, sb0, sb1 = terms(bank, *level(*signals))
        residuals[site] = sa - sb0 - lever * sb1
    quiet = np.char.startswith(
        compare_pilot.extract(worn)["lanes"]["task"], "standing_"
    ).all()
    # The one-site control is a displacement proxy. The geometric two-site
    # hypothesis estimates local tilt from a rigid lumbar-to-sternum line.
    xl, xt = (bank[3] @ z[sl] for z in (x, xs))
    pair = xl - h * (xt - xl) / (hs - h)
    records = []
    for band, (lo, hi) in BANDS.items():
        keep = (k >= lo) & (k < hi)
        u, v, lumbar_signal, s, d = (z[keep] for z in (a, b, xl, xt, pair))
        y = u - v
        denom = energy(y)
        foot = (residuals["7469"][keep], residuals["7452"][keep])
        oracle_h = np.clip(
            dot(u - b0[keep], b1[keep]) / energy(b1[keep]), 0.8 * h, 1.2 * h
        )
        best = energy(u - b0[keep] - oracle_h * b1[keep]) / (
            2 * (energy(u) + energy(v))
        )
        raw = dict(
            band=band,
            quiet=quiet,
            worn_floor=floor(u, v),
            height_oracle=best,
            virtual_floor=floor(va[keep], vb[keep]),
            channels=cosine(u, v),
            sternum_cos=cosine(y, residuals[S][keep]),
            foot_cos=np.mean([cosine(y, z) for z in foot]),
            foot_ratio=np.mean([np.sqrt(energy(z) / denom) for z in foot]),
            video_cos=cosine(d, y),
            video_ratio=np.sqrt(energy(d) / denom),
            pair_raw=energy(y - d) / denom,
            **{key: row[key] for key in ("cohort", "subject", "condition", "clip_id")},
        )
        # Normal equations for real scalar coefficients, normalized per clip.
        # 's' is a second, freely weighted sternum input, not a tilt label.
        basis = {"l": lumbar_signal, "s": s, "d": d, "y": y}
        for left, p in basis.items():
            for right, q in basis.items():
                raw[left + right] = dot(p, q) / denom
        records.append(raw)
    return records


def person_means(data, columns):
    return (
        data.groupby(["subject", "condition"])[columns].mean().groupby("subject").mean()
    )


def fit(data, names):
    if set(data.cohort) != {"development"}:
        raise ValueError("Fit only on development participants")
    keys = [i + j for i in names for j in names + "y"]
    means = person_means(data, keys).mean()
    matrix = [[means[i + j] for j in names] for i in names]
    rhs = [means[i + "y"] for i in names]
    return np.linalg.solve(matrix, rhs)


def loss(data, names, weights):
    val = data.yy.copy()
    for i, a in zip(names, weights, strict=True):
        val -= 2 * a * data[i + "y"]
        for j, b in zip(names, weights, strict=True):
            val += a * b * data[i + j]
    return val


def summary(data):
    rows = []
    for band, group in data.groupby("band", sort=False):
        dev = group[group.cohort == "development"]
        ev = group[group.cohort == "evaluation"].copy()
        assert set(dev.subject).isdisjoint(ev.subject) and dev.subject.nunique() == 5
        fits = {}
        for model, names in (("pair_fit", "d"), ("lumbar", "l"), ("both", "ls")):
            weights = fit(dev, names)
            ev[model] = loss(ev, names, weights)
            fits.update({model + "_" + name: w for name, w in zip(names, weights)})
        ev["both_minus_lumbar"] = ev.both - ev.lumbar
        ev["both_minus_pair"] = ev.both - ev.pair_fit
        metrics = [
            "worn_floor",
            "height_oracle",
            "virtual_floor",
            "channels",
            "sternum_cos",
            "foot_cos",
            "foot_ratio",
            "video_cos",
            "video_ratio",
            "pair_raw",
            "pair_fit",
            "lumbar",
            "both",
            "both_minus_lumbar",
            "both_minus_pair",
        ]
        for scope, df in (("all", ev), ("quiet", ev[ev.quiet])):
            people = person_means(df, metrics)
            assert np.isfinite(people.to_numpy()).all()
            draws = np.random.default_rng(42136).integers(
                len(people), size=(5000, len(people))
            )
            for key, values in people.items():
                lo, hi = np.quantile(values.to_numpy()[draws].mean(1), (0.025, 0.975))
                rows.append(
                    dict(
                        scope=scope,
                        band=band,
                        clips=len(df),
                        people=len(people),
                        dev_clips=len(dev),
                        metric=key,
                        mean=values.mean(),
                        low=lo,
                        high=hi,
                        **fits,
                    )
                )
    return pd.DataFrame(rows)


def main():
    from experiment import study

    trials = study.catalog(True).query("task == 'sway'")
    assert trials.clip_id.is_unique and len(trials) == 79
    with ProcessPoolExecutor(3) as pool:
        data = pd.DataFrame(
            [
                r
                for batch in pool.map(measure_clip, trials.to_dict("records"))
                for r in batch
            ]
        )
    result = summary(data)
    print(
        result.query("scope=='all'")
        .pivot(index="band", columns="metric", values="mean")
        .T
    )
    print(result.query("band=='all'").iloc[:, :9].to_string(index=False))
    result.to_csv(HERE / "pivot_results.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
