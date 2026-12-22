"""Compare calibrated tilt, simple corrections, direct regression and paired flows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import platform
import subprocess

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
import scipy
import torch

import pefm
from sway_data import HERE, STRIDE, load, renders, study, sway_signals
from sway_extraction import regular_sway
from sway_math import spectral_features

SEED = 50240
METRICS = ["signed_rmse", "aligned_rmse", "size_mae", "frequency_mae", "law_rmse"]
DEST = HERE / "results"


def rms(a):
    return np.sqrt(np.mean(a**2))


def native(c, prediction):
    """Replace only dynamic horizontal force. Retain the routed mean and vertical."""
    out = c.route.copy()
    t = np.arange(len(out))
    spline = CubicSpline(t[::STRIDE], prediction)
    y = spline(np.minimum(t, t[::STRIDE][-1]))
    out[:, :2] = out[:, :2].mean(0) + y - y.mean(0)
    return out


def match_size(c, acc):
    """Exploratory control. Preserve the router's video-only RMS, never the worn RMS."""
    before, after = [study.m.p.rms(sway_signals(a, c.fs)["acceleration"])
                     for a in (c.route, acc)]
    if after < 1e-10:
        return c.route.copy()
    out = c.route.copy()
    out[:, :2] = out[:, :2].mean(0) + (before / after) * (acc[:, :2] - acc[:, :2].mean(0))
    np.testing.assert_allclose(study.m.p.rms(sway_signals(out, c.fs)["acceleration"]),
                               before, atol=1e-10, rtol=0)
    return out


def outputs(train, test, synthetic, seeds, device):
    """Yield paired predictions, never passing test targets into a model."""
    assert {c.subject for c in train}.isdisjoint(c.subject for c in test)
    coef = pefm.least_squares(train)
    print("Train/test clips", len(train), len(test), "LS coefficients", coef)
    for batch, simulated in [(test, False), (synthetic, True)]:
        for c in batch:
            terms = pefm.simple(c.x, c.height)
            yield simulated, c, 0, "Router", c.route
            yield simulated, c, 0, "Reversed", c.reversed
            yield simulated, c, 0, "Unit", native(c, c.x)
            yield simulated, c, 0, "Formula", native(c, terms.sum(-1))
            yield simulated, c, 0, "Fitted", native(c, terms @ coef)
    for seed in seeds:
        for name, (flow, _) in pefm.VARIANTS.items():
            model = pefm.fit(train, name, device, seed)
            for steps in ([1, 50] if flow else [1]):
                label = name + "-1" if flow and steps == 1 else name
                for batch, simulated in [(test, False), (synthetic, True)]:
                    if batch:
                        predicted = pefm.predict(model, [c.x for c in batch], steps)
                        for c, y in zip(batch, predicted, strict=True):
                            yield simulated, c, seed, label, native(c, y)
        print("Finished training and scoring seed", seed, flush=True)


def frequency(t, values):
    grid, data = regular_sway(t, values, prefiltered=True)
    rows = spectral_features(grid, data, 10, ["AP", "ML"], "m²/s⁴")
    return next(row["value"] for row in rows if row["measure"] == "spectral_30_planar")


def law_error(c, horizontal):
    source = torch.from_numpy(c.x.T[None])
    pred = torch.from_numpy(horizontal[::STRIDE].T[None])
    return rms(pefm.residual(source, pred - pred.mean(-1, keepdim=True), c.height).numpy())


def scores(c, acc):
    h, ref = [sway_signals(a, c.fs)["acceleration"] for a in (acc, c.worn)]
    v, w = study.m.p.band(np.stack([acc, c.worn], axis=1), c.fs, 0.1, 6).transpose(1, 0, 2)
    size, actual = study.m.p.rms(h), study.m.p.rms(ref)
    t = np.arange(len(acc)) / c.fs
    hz, target_hz = frequency(t, h), frequency(t, ref)
    return dict(
        signed_rmse=rms(h - ref), aligned_rmse=study.rmse(v, w),
        size_mae=abs(size - actual), frequency_mae=abs(hz - target_hz),
        frequency=hz, worn_frequency=target_hz,
        law_rmse=law_error(c, h), worn_law=law_error(c, ref), size=size,
        worn_size=actual, stationary_rmse=rms(ref),
    )


def render_scores(c, acc):
    from controlled import centered, fit
    mm, hz = float(c.subject), float(c.condition)
    ratio = np.nan
    if mm:
        t = np.arange(len(acc)) / c.fs
        ratio = fit(t, acc[:, 1], hz)[0] / fit(t, c.worn[:, 1], hz)[0]
    return dict(mm=mm, hz=hz, dynamic_rmse=rms(centered(acc - c.worn)), drive_ratio=ratio)


def collect(train, test, synthetic, seeds, device):
    rows, control = [], []
    for simulated, c, seed, name, acc in outputs(train, test, synthetic, seeds, device):
        candidates = {name: acc}
        if name in ("Formula", "Direct+physics", "FM", "PEFM"):
            candidates[name + "+RMS"] = match_size(c, acc)
        for method, signal in candidates.items():
            meta = dict(method=method, seed=seed)
            if simulated:
                control.append(meta | render_scores(c, signal))
            else:
                rows.append(meta | dict(subject=c.subject, condition=c.condition) | scores(c, signal))
    df = pd.DataFrame(rows)
    assert np.isfinite(df[METRICS]).all().all()
    assert (df.groupby(["method", "seed"]).size() == len(test)).all()
    return df, pd.DataFrame(control)


def summarize(df, prefix):
    """Average metrics over seeds, not waveforms. Bootstrap participants in pairs."""
    frame = df.drop(columns="seed").groupby(["subject", "condition", "method"]).mean()
    people = frame.groupby(["subject", "method"]).mean()
    means = people.groupby("method").mean()
    # ICC is nonlinear, so calculate once per model run, then average estimates.
    agreement = []
    for (method, seed, condition), g in df.groupby(["method", "seed", "condition"]):
        for key in ("size", "frequency"):
            agreement.append(dict(method=method, seed=seed, condition=key + "_" + condition,
                                  icc=study.m.p.icc(g["worn_" + key], g[key])))
    iccs = pd.DataFrame(agreement).pivot(index=["method", "seed"], columns="condition", values="icc")
    per_seed = df.groupby(["method", "seed"])[METRICS].mean().join(iccs)
    if not prefix:
        per_seed.to_csv(DEST / "by_seed.csv")
    means = means.join(iccs.groupby("method").mean().add_prefix("icc_"))
    print(means.round(5).to_string())
    means.to_csv(DEST / (prefix + "evaluation.csv"))
    paired = []
    for metric in METRICS:
        values = people[metric].unstack("method")
        assert np.isfinite(values).all().all()
        for method in ("PEFM", "FM", "Direct+physics", "Fitted", "Reversed", "Formula",
                       "Formula+RMS", "PEFM+RMS"):
            for ref in values:
                if method == ref:
                    continue
                diff = values[method] - values[ref]
                draws = np.random.default_rng(SEED).choice(diff, (5000, len(diff))).mean(axis=1)
                lo, hi = np.quantile(draws, [0.025, 0.975])
                paired.append(dict(method=method, baseline=ref, metric=metric, delta=diff.mean(),
                                   lo=lo, hi=hi, improved=int((diff < -1e-10).sum()), people=len(diff)))
    pd.DataFrame(paired).to_csv(DEST / (prefix + "paired.csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print("Revision", subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip())
    print("Python", platform.python_version(), "torch", torch.__version__, "numpy", np.__version__,
          "pandas", pd.__version__, "scipy", scipy.__version__, "device", args.device)
    for path in sorted([*HERE.glob("*.py"), *HERE.glob("*.pdf"), HERE / "run_local.sh"]):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        dev, test, gain = load(pool)
    if args.device.startswith("cuda"):
        print(torch.cuda.get_device_name(args.device))
    synthetic = renders(gain)
    print("Fixed development training set, five initializations")
    df, control = collect(dev, test, synthetic, range(SEED, SEED + 5), args.device)
    summarize(df, "")
    cases = control.groupby(["mm", "hz", "method"])[["dynamic_rmse", "drive_ratio"]].mean()
    cases.to_csv(DEST / "rendered.csv")
    print("Median dynamic error across moving renders")
    print(cases.reset_index().query("mm > 0").groupby("method").dynamic_rmse.median())

    print("Sensitivity to more data, four folds within evaluation")
    groups = np.random.default_rng(SEED).permutation(sorted({c.subject for c in test}))
    parts = []
    for i, held in enumerate(np.array_split(groups, 4)):
        train = [c for c in test if c.subject not in held]
        valid = [c for c in test if c.subject in held]
        part, _ = collect(train, valid, [], [SEED + i], args.device)
        # Combine held-out predictions before calculating ICC.
        part["seed"] = 0
        parts.append(part)
    out = pd.concat(parts)
    assert len(out) == len(test) * df.method.nunique()
    summarize(out, "cv_")
    print("Complete. Saved aggregate tables in", DEST.relative_to(HERE.parent.parent))


if __name__ == "__main__":
    main()
