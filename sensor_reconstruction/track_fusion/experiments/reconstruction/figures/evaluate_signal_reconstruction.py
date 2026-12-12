"""Evaluate band-limited RMSE and recurrent-fall classification.

Use build to reconstruct the saved router decisions into per-clip signal
tables. Use draw with those tables for the full signal comparison or falls
to evaluate the class-balanced logistic models from stored feature tables.
RMSE uses a rotation fitted on the opposite half of each clip. Each
participant contributes a single median per task, method and signal.
Confidence intervals use 2,000 bootstrap resamples of participants.
"""

from study_paths import BASELINE_ARCHIVE, FIGURE_OUTPUT, STUDY_STORE

import sys, json, time, warnings
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARGS = sys.argv[1:]
STEP = next((a for a in ARGS if not a.startswith("-")), "draw")
EXTRA = [
    a for a in sys.argv[1:] if a.startswith("--tracker=") or a.startswith("--tracks=")
]
sys.argv = [
    "experiment.py",
    "--four",
    "--sized",
    "--sensor",
    *EXTRA,
]  # the recommended design, as its own run was called
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
_spec = spec_from_file_location("experiment", ROOT / "expected_loss/evaluate_router.py")
ex = module_from_spec(_spec)
_spec.loader.exec_module(ex)

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch

DESIGN = ex.DIR
TAG = "" if ex.TRACKER == "lk" else "_" + ex.TRACKER
TABLES = next(
    (Path(a[9:]) for a in ARGS if a.startswith("--tables=")),
    FIGURE_OUTPUT / ("signal_tables" + TAG),
)
DEFAULT_FIGS = FIGURE_OUTPUT if ex.TRACKER == "lk" else FIGURE_OUTPUT / ex.TRACKER
FIGS = next((Path(a[7:]) for a in ARGS if a.startswith("--figs=")), DEFAULT_FIGS)
ROUTES = (
    STUDY_STORE / "outputs/routes_20261110"
)  # POSE2IMU and VSMP-IMU, saved in November
FOLDS = BASELINE_ARCHIVE / "Results/VSMP_IMU_and_POSE2IMU/analysis/folds/eval_folds.csv"
OUTSIDE = {  # name: (folder of one .npz per clip, shares the worn time line)
    "pose2imu_camera": ("B-camera/eval/imu/clips", True),
    "pose2imu_published": ("B/eval/fitted/fold_{fold}/clips", True),
    "vsmp_camera": ("A/eval/imu/clips", False),
    "vsmp_published": ("A/eval/grounded/fold_{fold}/clips", False),
}
INSIDE = ["body", "tracks", "frozen", "standing", "join", "exported", "routed"]
SOURCES = ["worn", *INSIDE, *OUTSIDE]
SIGNALS = ("Accelerometer", "Gyroscope")
BANDS = {
    "size": (0.1, 6.0),
    "slow": (0.1, 1.0),
    "mid": (1.0, 3.0),
    "high": (3.0, 6.0),
    "all": (0.1, None),
}
EDGES = np.round(
    np.arange(-5.0, 2.5001, 0.1), 1
)  # log10 of the magnitude (m/s2 or rad/s), 75 bins
NFFT = 512  # 4 s at 128 Hz: 0.25 Hz steps
KEEP = 65  # spectrum kept up to 16 Hz
ACTIVITY = [
    f"{s}_{a}_{k}" for k in ("rms", "p95") for s in ("acc", "gyro") for a in "xyz"
]
MAX_SHIFT = 0.25  # seconds, for the RMSE that also fits a time shift
SEED = 20261210
DRAWS = 2000


def band(x, fs, lo, hi):
    """The pipeline's band-pass (2nd order, both directions, mean removed). hi=None keeps everything above lo."""
    if hi is not None:
        return ex.band(x, fs, lo, hi)
    x = np.asarray(x, float)
    return sosfiltfilt(
        butter(2, lo, btype="highpass", fs=fs, output="sos"), x - x.mean(0), axis=0
    )


def size(x):
    return float(np.sqrt(np.mean(x * x)))


def cosine(x, y):
    """The pipeline's `aligned_correlation` (no axis fitted); 0 by its rule when one signal is flat."""
    denom = 3 * size(x) * size(y)
    return float(np.mean(np.sum(x * y, axis=1)) / denom) if denom > 1e-12 else 0.0


def rotation(a, b):
    """The rotation R (no reflection, no gain) that brings a @ R closest to b."""
    u, _, vt = np.linalg.svd(a.T @ b)
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return u @ vt


def held_half_rmse(x, y):
    """RMSE of x against y, each half of the clip scored with the rotation fitted on the other half."""
    mid = len(x) // 2
    parts = [slice(None, mid), slice(mid, None)]
    err = 0.0
    for train, test in [parts, parts[::-1]]:
        err += np.sum((x[test] @ rotation(x[train], y[train]) - y[test]) ** 2)
    return float(np.sqrt(err / y.size))


def held_half_rmse_shift(x, y, fs):
    """The same, with a time shift as well: each half is scored with the rotation and the shift (at most MAX_SHIFT
    seconds, steps of two samples) that fit the other half best. Both ends lose MAX_SHIFT seconds so that every
    shift is scored on the same worn samples. Returns the RMSE and the mean fitted shift in seconds."""
    k = int(round(MAX_SHIFT * fs))
    yc = y[k : len(y) - k]
    n = len(yc)
    if n < fs:
        return np.nan, np.nan
    parts = [slice(None, n // 2), slice(n // 2, None)]
    err = 0.0
    lags = []
    for train, test in [parts, parts[::-1]]:
        best = (-np.inf, 0, np.eye(3))
        for lag in range(-k, k + 1, 2):
            xc = x[k + lag : len(x) - k + lag][train]
            u, sv, vt = np.linalg.svd(xc.T @ yc[train])
            d = np.sign(np.linalg.det(u @ vt))
            fit = (
                sv[0] + sv[1] + d * sv[2] - 0.5 * np.sum(xc * xc)
            )  # smallest squared error = largest of this
            if fit > best[0]:
                u[:, -1] *= d
                best = (fit, lag, u @ vt)
        _, lag, turn = best
        lags.append(lag)
        err += np.sum((x[k + lag : len(x) - k + lag][test] @ turn - yc[test]) ** 2)
    return float(np.sqrt(err / yc.size)), float(np.mean(lags) / fs)


def histogram(x):
    """Counts of the per-sample magnitude of a three-axis signal on the fixed log bins (ends hold the overflow)."""
    m = np.log10(np.maximum(np.linalg.norm(x, axis=1), 1e-12))
    return np.histogram(np.clip(m, EDGES[0] + 1e-9, EDGES[-1] - 1e-9), EDGES)[0].astype(
        "float32"
    )


def spectrum(x, fs):
    """Power spectral density summed over the three axes, on the fixed 0.25 Hz grid up to 16 Hz."""
    _, p = welch(
        x, fs=fs, nperseg=min(len(x), NFFT), nfft=NFFT, detrend="constant", axis=0
    )
    return p.sum(1)[:KEEP].astype("float32")


def window_features(values, valid, fs):
    """Two-second windows of one six-column signal (accelerometer, gyroscope): root mean square and 95th percentile
    per column after a 6 Hz low-pass, the accelerometer mean removed per window; mean over the clip's windows.
    The same numbers as Evaluation/step/activity_inputs.py window_features (the rule of extension/downstream.py)."""
    idx = np.flatnonzero(valid & np.isfinite(values).all(1))
    width = round(2 * fs)
    windows = []
    for run in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1):
        windows.extend(run[: len(run) // width * width].reshape(-1, width))
    if not windows:
        return None, 0
    block = sosfiltfilt(
        butter(4, 6, fs=fs, output="sos"), values[np.array(windows), :], axis=1
    )
    block[:, :, :3] -= block[:, :, :3].mean(axis=1, keepdims=True)
    return np.column_stack(
        [np.sqrt(np.mean(block**2, axis=1)), np.percentile(np.abs(block), 95, axis=1)]
    ).mean(0), len(windows)


def outside_signals(row, real, fold):
    """Saved POSE2IMU and VSMP-IMU signals of one clip: name -> (first worn sample, acc, gyro, sensor order)."""
    out = {}
    for name, (folder, same_clock) in OUTSIDE.items():
        path = ROUTES / folder.format(fold=fold) / (row["clip_id"] + ".npz")
        if not path.is_file():
            continue
        with np.load(path) as z:
            t, acc, gyro, sensors = (
                z["times"],
                z["acc"].astype(float),
                z["gyro"].astype(float),
                [str(s) for s in z["sensors"]],
            )
        first = int(np.searchsorted(real["video_t"], t[0] - 1e-6))
        if first + len(t) > len(real["video_t"]) or not np.allclose(
            real["video_t"][first : first + len(t)], t, atol=1e-5, rtol=0
        ):
            continue  # not on this clip's worn time line: left out
        out[name] = (first, acc, gyro, sensors)
    return out


def clip_job(job):
    warnings.filterwarnings("ignore")
    row, chosen, fold = job
    meta = {k: row[k] for k in ex.CLIP_KEYS}
    ts, paths, routed, _ = ex.routed_trial(row, chosen)
    real = ts["real"]
    fs = real["fs"]
    exported = (
        ex.replace(ts["lk"], ex.read(ex.cache(2, row))["lk"])
        if row["task"] == "sway"
        else ts["lk"]
    )
    cand = {
        **paths,
        "join": ex.replace(paths["body"], ex.read(ex.cache(7, row))[0]),
        "exported": exported,
        "routed": routed,
    }
    assert list(cand) == INSIDE
    outside = outside_signals(row, real, fold)
    rows, units, hists, spectra, activity = [], [], [], [], []
    for sensor in ex.PARTS:
        if sensor not in real["sensors"]:
            continue
        for signal in SIGNALS:
            trials = [real, *cand.values()]
            values = [t["sensors"][sensor]["values"][signal] for t in trials]
            valid = np.logical_and.reduce(
                [
                    t["valid"] & t["sensors"][sensor]["valid"] & np.isfinite(v).all(1)
                    for t, v in zip(trials, values)
                ]
            )
            sl = ex.longest(valid)
            seconds = (sl.stop - sl.start) / fs
            if seconds < 2.5:
                continue
            raw = np.stack(
                [v[sl] for v in values], axis=1
            )  # samples x (worn + candidates) x 3
            hist = np.full((len(SOURCES), len(EDGES) - 1), np.nan, "float32")
            psd = np.full((len(SOURCES), KEEP), np.nan, "float32")
            for label, (lo, hi) in BANDS.items():
                data = band(raw, fs, lo, hi)
                y = data[:, 0]
                for i, method in enumerate(INSIDE, 1):
                    x = data[:, i]
                    shifted, lag = held_half_rmse_shift(x, y, fs)
                    rows.append(
                        meta
                        | dict(
                            sensor=sensor,
                            signal=signal,
                            band=label,
                            method=method,
                            seconds=seconds,
                            worn_size=size(y),
                            virtual_size=size(x),
                            rmse=held_half_rmse(x, y),
                            rmse_shift=shifted,
                            shift_s=lag,
                            rmse_nominal=size(x - y),
                            cosine=cosine(x, y),
                        )
                    )
                if label == "size":
                    for i, source in enumerate(["worn", *INSIDE]):
                        hist[i] = histogram(data[:, i])
                        psd[i] = spectrum(raw[:, i], fs)
            # The saved signals of the outside methods, on the samples they share with the stretch above.
            for name, (first, acc, gyro, order) in outside.items():
                a, b = max(sl.start, first), min(sl.stop, first + acc.shape[2])
                if sensor not in order or (b - a) / fs < 2.5:
                    continue
                stack = (acc if signal == "Accelerometer" else gyro)[
                    :, order.index(sensor), a - first : b - first
                ]  # seeds x samples x 3
                worn = {
                    label: band(values[0][a:b], fs, lo, hi)
                    for label, (lo, hi) in BANDS.items()
                }
                per_seed = {label: [] for label in BANDS}
                h, p = [], []
                for x_raw in stack:
                    for label, (lo, hi) in BANDS.items():
                        x, y = band(x_raw, fs, lo, hi), worn[label]
                        per_seed[label].append(
                            [
                                size(y),
                                size(x),
                                held_half_rmse(x, y),
                                size(x - y),
                                cosine(x, y),
                                *held_half_rmse_shift(x, y, fs),
                            ]
                        )
                        if label == "size":
                            h.append(histogram(x))
                            p.append(spectrum(x_raw, fs))
                same_clock = OUTSIDE[name][1]
                for label, stats in per_seed.items():
                    w, v, e, n, c, shifted, lag = np.mean(stats, axis=0)
                    rows.append(
                        meta
                        | dict(
                            sensor=sensor,
                            signal=signal,
                            band=label,
                            method=name,
                            seconds=(b - a) / fs,
                            worn_size=w,
                            virtual_size=v,
                        )
                        | (
                            {
                                k: np.nan
                                for k in (
                                    "rmse",
                                    "rmse_shift",
                                    "shift_s",
                                    "rmse_nominal",
                                    "cosine",
                                )
                            }
                            if not same_clock
                            else dict(
                                rmse=e,
                                rmse_shift=shifted,
                                shift_s=lag,
                                rmse_nominal=n,
                                cosine=c,
                            )
                        )
                    )
                hist[SOURCES.index(name)] = np.mean(h, axis=0)
                psd[SOURCES.index(name)] = np.mean(p, axis=0)
            units.append(meta | dict(sensor=sensor, signal=signal, seconds=seconds))
            hists.append(hist)
            spectra.append(psd)
    # Which task is performed: the lumbar sensor, two-second windows (the rule of extension/downstream.py).
    sid = "6360"
    if sid in real["sensors"]:
        trials = dict(worn=real, **cand)
        six = {
            k: np.column_stack([t["sensors"][sid]["values"][s] for s in SIGNALS])
            for k, t in trials.items()
        }
        valid = np.logical_and.reduce(
            [t["valid"] & t["sensors"][sid]["valid"] for t in trials.values()]
        ) & np.logical_and.reduce([np.isfinite(v).all(1) for v in six.values()])
        for k, v in six.items():
            f, count = window_features(v, valid, fs)
            if count:
                activity.append(
                    meta
                    | dict(method=k, seed=0, windows=count)
                    | dict(zip(ACTIVITY, f))
                )
        for name, (first, acc, gyro, order) in outside.items():
            j = order.index(sid)
            ok = np.zeros(len(valid), bool)
            ok[first : first + acc.shape[2]] = True
            for seed in range(acc.shape[0]):
                v = np.full((len(valid), 6), np.nan)
                v[first : first + acc.shape[2]] = np.column_stack(
                    [acc[seed, j], gyro[seed, j]]
                )
                f, count = window_features(v, valid & ok, fs)
                if count:
                    activity.append(
                        meta
                        | dict(method=name, seed=seed, windows=count)
                        | dict(zip(ACTIVITY, f))
                    )
    return rows, units, hists, spectra, activity


def build():
    from concurrent.futures import ProcessPoolExecutor

    TABLES.mkdir(parents=True, exist_ok=True)
    rows = [r for r in ex.catalog().to_dict("records") if r["cohort"] == "evaluation"]
    only = next(
        (a[9:].split(",") for a in ARGS if a.startswith("--people=")), None
    )  # a test on a few people (use with --tables=)
    rows = [r for r in rows if only is None or r["subject"] in only]
    routes = pd.read_csv(DESIGN / "routes.csv.gz", dtype={"sensor": str})
    chosen = {
        c: dict(zip(zip(g.sensor, g.signal, g.band), g.pathway))
        for c, g in routes.groupby("clip_id")
    }
    fold = dict(
        pd.read_csv(FOLDS)[["subject", "fold"]].itertuples(index=False, name=None)
    )
    jobs = [(r, chosen.get(r["clip_id"], {}), fold.get(r["subject"], 0)) for r in rows]
    table, units, hists, spectra, activity = [], [], [], [], []
    start = time.time()
    with ProcessPoolExecutor(
        int(next((a[10:] for a in ARGS if a.startswith("--workers=")), 6))
    ) as pool:
        for i, (a, b, c, d, e) in enumerate(pool.map(clip_job, jobs)):
            table += a
            units += b
            hists += c
            spectra += d
            activity += e
            if (i + 1) % 40 == 0:
                print(i + 1, "clips", round(time.time() - start), "s", flush=True)
    table = pd.DataFrame(table)
    units = pd.DataFrame(units)
    # The rebuilt signals must be the stored ones: same sizes and same correlation as stage11's own score table.
    stored = pd.read_pickle(DESIGN / "signals.pkl")
    stored = stored[stored.cohort == "evaluation"].assign(
        sensor=lambda d: d.sensor.astype(str)
    )
    both = table[table.method.isin(INSIDE) & table.band.ne("all")].merge(
        stored,
        on=["clip_id", "sensor", "signal", "band", "method"],
        validate="one_to_one",
    )
    table.to_csv(TABLES / "rmse_units.csv.gz", index=False, compression="gzip")
    units.to_csv(TABLES / "units.csv", index=False)
    np.savez_compressed(
        TABLES / "distributions.npz",
        histogram=np.stack(hists),
        spectrum=np.stack(spectra),
        edges=EDGES,
        frequency=np.arange(KEEP) * (128.00819252430088 / NFFT),
        sources=np.array(SOURCES),
    )
    pd.DataFrame(activity).to_csv(TABLES / "activity_clips.csv", index=False)
    assert len(both) == (table.method.isin(INSIDE) & table.band.ne("all")).sum() and (
        only is not None or len(both) == stored.band.isin(list(BANDS)).sum()
    ), (len(both), len(stored))
    worst = dict(
        worn_size=float((both.worn_size * np.sqrt(3) - both.real_rms).abs().max()),
        virtual_size=float(
            (both.virtual_size * np.sqrt(3) - both.virtual_rms).abs().max()
        ),
        correlation=float((both.cosine - both.aligned_correlation).abs().max()),
    )
    assert max(worst.values()) < 1e-8, worst
    receipt = dict(
        written=time.strftime("%Y-%m-%d %H:%M:%S"),
        design=str(DESIGN.relative_to(ROOT)),
        tracker=ex.TRACKER,
        clips=len(rows),
        people=int(units.subject.nunique()),
        units=len(units),
        rows=len(table),
        largest_difference_to_stored_scores=worst,
        outside_clips={
            k: int(table[table.method == k].clip_id.nunique()) for k in OUTSIDE
        },
    )
    (TABLES / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    if STEP == "build":
        build()
    elif STEP == "falls":
        import plot_signal_and_classification_results as signal_figures

        signal_figures.fig_falls_by_task(
            signal_figures.movement_fall_results(sys.modules[__name__]), FIGS
        )
    else:
        import plot_signal_and_classification_results as signal_figures

        signal_figures.main(sys.modules[__name__])
