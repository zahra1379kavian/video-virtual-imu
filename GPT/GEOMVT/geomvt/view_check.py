"""Exploratory lumbar camera comparison. Reads study caches and writes aggregates only.

From the repository root, source fix_problems_in_algorithm/environment.sh, then
run "$py" -B research/geomvt/view_check.py. No tracking network is run. Only the constant comparator uses development labels.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import periodogram

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "GPT/GEOMVT"))

from analytic_pendulum import ACC, EDGES, GYRO, band_stats, reconstruct
from experiment import predict_site, valid_window
from observations import LUMBAR, displacements, m
from shared.evaluation import check_paired_samples
from smoke import features, lumbar, regular_sway, sway_signals

from sensor_reconstruction import compare_pilot


def measure(pred, ref, time, fs):
    """Fixed-axis waveforms and planar mean frequency on the same interval."""
    out = {}
    for signal, prefix in [(ACC, "acc"), (GYRO, "gyro")]:
        x, y = (m.p.band(a[signal], fs, 0.1, 6.0) for a in (pred, ref))
        out[prefix + "_r"] = np.corrcoef(x.ravel(), y.ravel())[0, 1]
        out[prefix + "_rmse"] = np.sqrt(np.mean((x - y) ** 2))
        out[prefix + "_rms_mae"] = abs(np.sqrt(np.mean(x**2)) - np.sqrt(np.mean(y**2)))
    for entry in band_stats(pred, ref, fs):
        if entry["signal"] == ACC:
            axis = ("AP", "ML")[entry["axis"]]
            lo, hi = EDGES[entry["band"] : entry["band"] + 2]
            out[f"{axis}_{lo:g}-{hi:g}_r"] = entry["r"]
            if entry["band"] == 2:
                out[f"{axis}_1-1.5_abs_ratio_error"] = abs(1 / entry["ratio"] - 1)
    (_, pred_hz), (_, ref_hz) = (features(time, fs, a[ACC]) for a in (pred, ref))
    assert (pred_hz is None) == (ref_hz is None)
    out["freq_mae_hz"] = np.nan if ref_hz is None else abs(pred_hz - ref_hz)
    out["freq_bias_hz"] = np.nan if ref_hz is None else pred_hz - ref_hz
    return out


def development_control(data):
    """One fixed predictor per condition. No evaluation signals enter this fit."""
    targets = []
    for row in data.to_dict("records"):
        b, w = m.p.original(row), m.p.original(row, "real")
        check_paired_samples(b, w, row["clip_id"])
        sl = valid_window(b, w, LUMBAR, np.ones_like(b["valid"]), [ACC, GYRO])
        _, value = features(b["t"][sl], b["fs"], lumbar(w)[ACC][sl])
        targets.append((row["condition"], row["subject"], value))
    values = pd.DataFrame(targets, columns=["condition", "subject", "hz"])
    by_person = values.groupby(["condition", "subject"]).hz.mean()
    assert by_person.notna().all() and len(by_person) == 10
    return by_person.groupby("condition").median().to_dict()


def spectrum(t, fs, acceleration):
    """Power fractions in the actual feature-30 bins, verified against the extractor."""
    _, hz = features(t, fs, acceleration)
    if hz is None:
        return None
    _, xy = regular_sway(
        t, sway_signals(acceleration, fs)["acceleration"], prefiltered=True
    )
    f, p = periodogram(xy, fs=10, axis=0, window="hann", detrend="constant")
    support = (f >= 0.1) & (f <= 3.5)
    total = p[support].sum()
    p = p[support] / total
    np.testing.assert_allclose(f[support] @ p.sum(axis=1), hz, atol=1e-10, rtol=0)
    return f[support], p, hz, total


def spectral_check(t, fs, ref, full, constant):
    """Retrospective substitutions using the worn signal. No virtual model gets these inputs."""
    truth = spectrum(t, fs, ref)
    if truth is None:
        return {}
    f, p, hz, measured = truth
    _, q, base, predicted = spectrum(t, fs, full["current"][ACC])
    _, _, joint, _ = spectrum(t, fs, full["joint"][ACC])
    options = {"constant": constant, "current": base, "joint": joint}

    def substitute(label, mask):
        options["oracle_" + label] = replace_power(p, q, mask, f)
        # Restore absolute power only inside the chosen band. No knowledge
        # of the true fraction of total power outside that band is used.
        absolute = np.where(mask, p * measured, q * predicted)
        options["raw_" + label] = f @ absolute.sum(axis=1) / absolute.sum()

    for lo, hi in zip(EDGES, [0.5, 1.0, 1.5, 2.0, 3.5], strict=True):
        band = (f >= lo) & ((f < hi) if hi < 3.5 else (f <= hi))
        mask = np.repeat(band[:, None], 2, axis=1)
        substitute(f"{lo:g}-{hi:g}", mask)
        if lo == 1:
            mask[:, 1] = False
            substitute("AP_1-1.5", mask)
    # Perfect in-band powers, absent upper tail. A sensitivity check, not a bound.
    low = f < 2.0
    options["worn_below_2"] = f[low] @ p[low].sum(axis=1) / p[low].sum()
    return {name: value - hz for name, value in options.items()}


def replace_power(p, q, mask, f):
    """Replace the selected fraction of total energy and retain the shape elsewhere."""
    patched = q.copy()
    patched[mask] = p[mask]
    patched[~mask] *= p[~mask].sum() / q[~mask].sum()
    np.testing.assert_allclose(patched.sum(), 1.0)
    return f @ patched.sum(axis=1)


def clip(job):
    row, constant = job
    base, worn = m.p.original(row), m.p.original(row, "real")
    check_paired_samples(base, worn, row["clip_id"])
    t, fs = base["video_t"], base["fs"]
    h, mask, fused, pairs, count = displacements(row, base)
    orig = lumbar(base)
    native = base["t"]
    np.testing.assert_allclose(np.diff(native), np.diff(worn["t"]), atol=1e-8)
    # Sensitivity analysis only. Never use the reference flag to choose a signal.
    labels = compare_pilot.extract(worn)["lanes"]["task"]
    quiet = np.char.startswith(labels, "standing_").all()
    meta = {k: row[k] for k in ("subject", "condition", "clip_id")}
    records = []

    def score(scope, sl, candidates):
        ref = {key: lumbar(worn)[key][sl] for key in (ACC, GYRO)}
        for method, pred in candidates.items():
            values = measure(pred, ref, native[sl], fs)
            records.append(dict(**meta, scope=scope, method=method, **values))

    sl = valid_window(base, worn, LUMBAR, mask, [ACC, GYRO])
    assert sl.stop - sl.start >= 4 * fs
    full = {}
    for method in fused:
        v = predict_site("analytic_unit", orig, (h, mask, fused[method]), t, {})
        full[method] = {k: v[k][sl] for k in (ACC, GYRO)}
    score("all", sl, full)
    errors = spectral_check(native[sl], fs, lumbar(worn)[ACC][sl], full, constant)
    for name, error in errors.items():
        for scope in ["spectra", "quiet_spectra"] if quiet else ["spectra"]:
            records.append(
                dict(
                    **meta,
                    scope=scope,
                    method=name,
                    freq_mae_hz=abs(error),
                    freq_bias_hz=error,
                )
            )
    # Diagnostic only. Match the dynamic acceleration RMS to that of the joint
    # prediction. The worn amplitude does not enter the scaling.
    x, y, z = (
        m.p.band(a, fs, 0.1, 6.0)
        for a in (full["current"][ACC], full["joint_peer"][ACC], lumbar(worn)[ACC][sl])
    )
    matched = x * (np.linalg.norm(y) / np.linalg.norm(x))
    for name, value in [("size_only", matched), ("joint_peer", y)]:
        records.append(
            dict(
                **meta,
                scope="amplitude",
                method=name,
                acc_rmse=np.sqrt(np.mean((value - z) ** 2)),
            )
        )
    if quiet:
        score(
            "no_gross_motion",
            sl,
            {k: full[k] for k in ("current", "joint_peer", "joint")},
        )
    if pairs:
        score(
            "direct_pair", sl, {k: full[k] for k in ("current", "epi_full", "epi_soft")}
        )
    if count < 3:
        return records

    root, frames = m.cameras(row)
    views = m.p.view_paths(
        row,
        frames=frames,
        background_root=root,
        track_folder=m.TRACKING,
        trackers=("alltracker",),
    )[LUMBAR]
    assert len(views) == count == len({v[0] for v in views})
    top = sorted(views, key=lambda v: (-v[1], v[0]))[:3]
    overlap = np.logical_and.reduce([(t >= v[2][0]) & (t <= v[2][-1]) for v in top])
    sl = valid_window(base, worn, LUMBAR, overlap, [ACC, GYRO])
    if sl.stop - sl.start < 4 * fs:
        return records
    # Same input times, lever, static mount and taper. No all-view spectral gain.
    weights = np.array([v[1] for v in top])
    tracks = np.stack([m.p.interp(t[sl], v[2], v[3][0]) for v in top])

    def render(x):
        return reconstruct(orig, x, h, np.diff(t[sl]))

    candidates = {
        f"top{k}": render(np.average(tracks[:k], axis=0, weights=weights[:k]))
        for k in (1, 2, 3)
    }
    # Use the third view ONLY to compare top1 vs top2. The zero control always
    # prefers the candidate with lower dynamic power. Neither rule sees worn data.
    third = render(tracks[2])
    a, b, c = [
        m.p.band(z[ACC], fs, 0.1, 6.0)
        for z in (candidates["top1"], candidates["top2"], third)
    ]

    def choose(target):
        return (
            "top2"
            if np.mean((b - target) ** 2) < np.mean((a - target) ** 2)
            else "top1"
        )

    voted, quietest = choose(c), choose(0.0)
    for label, key in [("third_vote", voted), ("lower_power", quietest)]:
        candidates[label] = candidates[key]
    score("three_views", sl, candidates)
    actual = choose(m.p.band(lumbar(worn)[ACC][sl], fs, 0.1, 6.0))
    records.append(
        dict(
            **meta,
            scope="decision",
            method="choose_top2",
            actual=float(actual == "top2"),
            third=float(voted == "top2"),
            third_hit=float(voted == actual),
            power_hit=float(quietest == actual),
        )
    )
    return records


def aggregate(frame):
    rows = []
    draws_by_count = {}
    # The error in the paired response is the difference between signed errors.
    by_eye = frame.query(
        "scope=='spectra' and method in ['current','joint','constant']"
    )
    by_eye = (
        by_eye.groupby(["subject", "method", "condition"])
        .freq_bias_hz.mean()
        .unstack()
        .dropna()
    )
    contrast = (
        (by_eye.eyes_closed - by_eye.eyes_open).rename("contrast_bias_hz").reset_index()
    )
    contrast["contrast_mae_hz"] = contrast.contrast_bias_hz.abs()
    contrast = contrast.assign(
        scope="eye_contrast", condition="paired", clip_id="paired"
    )
    frame = pd.concat([frame, contrast], ignore_index=True)
    for scope, group in frame.groupby("scope"):
        methods = group.method.unique()
        comparators = {
            "all": ["current", "joint", "joint_simple"],
            "direct_pair": ["current"],
            "no_gross_motion": ["current"],
            "amplitude": ["size_only"],
            "three_views": ["top1", "top2", "lower_power"],
            "decision": [],
            "spectra": ["current"],
            "quiet_spectra": ["current"],
            "eye_contrast": ["current"],
        }[scope]
        group = group.drop(columns="scope").set_index(
            ["subject", "condition", "clip_id", "method"]
        )
        assert group.index.is_unique
        for metric, series in group.dropna(axis=1, how="all").items():
            table = series.unstack("method").reindex(columns=methods)
            assert (table.isna().all(axis=1) | table.notna().all(axis=1)).all()
            table = table.dropna()
            people = table.groupby(level=[0, 1]).mean().groupby(level=0).mean()
            n = len(people)
            if n not in draws_by_count:
                draws_by_count[n] = np.random.default_rng(5237).integers(
                    0, n, size=(5000, n)
                )
            draws = draws_by_count[n]
            for ref in ["", *comparators]:
                for method in methods:
                    if method == ref:
                        continue
                    if (
                        ref
                        and ref != "current"
                        and scope != "three_views"
                        and method != "joint_peer"
                    ):
                        continue
                    if (
                        scope == "three_views"
                        and ref == "lower_power"
                        and method != "third_vote"
                    ):
                        continue
                    x = people[method].to_numpy()
                    if ref:
                        x = x - people[ref].to_numpy()
                    lower, upper = np.quantile(x[draws].mean(1), [0.025, 0.975])
                    rows.append(
                        {
                            "scope": scope,
                            "metric": metric,
                            "method": method,
                            "subtract": ref,
                            "clips": 2 * len(table)
                            if scope == "eye_contrast"
                            else len(table),
                            "people": len(x),
                            "mean": x.mean(),
                            "lower": lower,
                            "upper": upper,
                        }
                    )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = m.catalog(True).query("task == 'sway' and cohort == 'evaluation'")
    assert data.clip_id.is_unique and (len(data), data.subject.nunique()) == (69, 34)
    dev = m.catalog(True).query("task == 'sway' and cohort == 'development'")
    assert dev.subject.nunique() == 5 and set(dev.subject).isdisjoint(data.subject)
    controls = development_control(dev)
    print("Development medians (Hz)", controls, flush=True)
    jobs = [(row, controls[row["condition"]]) for row in data.to_dict("records")]
    with ProcessPoolExecutor(2) as pool:
        scores = pd.DataFrame([r for batch in pool.map(clip, jobs) for r in batch])
    result = aggregate(scores)
    raw = result.query("subtract == ''")
    print(
        raw.query(
            "metric in ['acc_r','freq_mae_hz','gyro_r','acc_rmse'] or scope == 'decision'"
        ).to_string(index=False)
    )
    # Independent replication of the analytic-unit controls before saving any table.
    ref = pd.read_csv(ROOT / "fix_problems_in_algorithm/tables/waveforms.csv")
    ref = ref.query(
        "sensor==6360 and condition=='pooled' and method=='analytic_unit'"
    ).set_index("signal")
    row = raw.query("scope=='all' and method=='current'").set_index("metric")
    for signal, name in [(ACC, "acc"), (GYRO, "gyro")]:
        np.testing.assert_allclose(
            [row.loc[name + "_r", "mean"], row.loc[name + "_rmse", "mean"]],
            ref.loc[signal, ["fixed_r", "rmse"]].astype(float),
            atol=1e-8,
        )
    assert raw.query("scope=='no_gross_motion' and metric=='acc_r'").clips.eq(60).all()
    assert raw.query("scope=='direct_pair' and metric=='acc_r'").clips.eq(32).all()
    assert raw.query("scope=='three_views' and metric=='acc_r'").clips.eq(52).all()
    assert raw.query("scope=='all' and metric=='freq_mae_hz'").clips.eq(67).all()
    assert raw.query("scope=='spectra'").clips.eq(67).all()
    freq = (
        scores.query("scope=='spectra'")
        .groupby(["subject", "method", "condition"])
        .size()
    )
    assert freq.eq(1).all() and raw.query("scope=='eye_contrast'").people.eq(33).all()
    verify = raw.query("scope=='spectra' and method=='current'").set_index("metric")
    np.testing.assert_allclose(
        verify.loc["freq_mae_hz", "mean"], row.loc["freq_mae_hz", "mean"]
    )
    result.to_csv(HERE / "view_check.csv", index=False, float_format="%.9g")
