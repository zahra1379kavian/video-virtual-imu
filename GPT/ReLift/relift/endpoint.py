"""Map a fitted departure from the ankle pivot back to the study outcomes."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from GPT.ReLift.relift.pivot import ACC, GYRO, HERE, L, S, fit, measure_clip, person_means, window
from scipy.spatial.transform import Rotation


def reorient(original, alternate):
    """Keep the original world acceleration. Use one updated pose for both IMUs."""

    def rotation(values):
        return Rotation.from_quat(values["Orientation"][:, [1, 2, 3, 0]])

    world = rotation(original).apply(original[ACC])
    return {ACC: rotation(alternate).inv().apply(world), GYRO: alternate[GYRO]}


def features(time, fs, acc):
    from imu_feature_math import sway_signals
    from sway_extraction import regular_sway
    from sway_math import spectral_features

    a = sway_signals(acc, fs)["acceleration"]
    grid, xy = regular_sway(time, a, prefiltered=True)
    rows = spectral_features(grid, xy, 10, ["AP", "ML"], "m²/s⁴")
    hz = next(r["value"] for r in rows if r["measure"] == "spectral_30_planar")
    return hz, np.sqrt(np.mean(np.sum(a**2, axis=1)))


def check(job):
    from analytic_pendulum import reconstruct
    from experiment import inputs, p, predict_site

    row, gain, lumbar_gain = job
    base, worn, parts = inputs(row)
    sl = window(base, worn, parts)
    if sl is None:
        return []
    t, fs = base["video_t"], base["fs"]
    source = base["sensors"][L]["values"]
    ref = worn["sensors"][L]["values"]
    original = predict_site("analytic_unit", source, parts[L], t, {})
    ref_hz, ref_rms = features(base["t"][sl], fs, ref[ACC][sl])
    h, support, x = parts[L]
    hs, valid, xs = parts[S]
    x, xs = [p.interp(t, t[ok], z[ok]) for ok, z in [(support, x), (valid, xs)]]
    output = []
    for label, alpha in (
        ("pivot", 0.0),
        ("fitted", gain),
        ("raw", 1.0),
        ("lumbar", lumbar_gain),
    ):
        lean_proxy = (1 - alpha) * x + alpha * h * (xs - x) / (hs - h)
        if label == "lumbar":
            lean_proxy = (1 - alpha) * x
        alt = reconstruct(source, lean_proxy, h, np.diff(t))
        candidate = reorient(original, alt)
        if not alpha:
            for key in (ACC, GYRO):
                np.testing.assert_allclose(
                    candidate[key][sl], original[key][sl], rtol=0, atol=1e-10
                )
        hz, rms = features(base["t"][sl], fs, candidate[ACC][sl])
        metrics = {"hz_mae": abs(hz - ref_hz), "rms_mae": abs(rms - ref_rms)}
        for key, name in [(ACC, "acc"), (GYRO, "gyro")]:
            a, b = [p.band(v[key][sl], fs, 0.1, 6.0) for v in (candidate, ref)]
            metrics[name + "_rmse"] = np.sqrt(np.mean((a - b) ** 2))
            metrics[name + "_r"] = np.corrcoef(a.ravel(), b.ravel())[0, 1]
        output.append(
            dict(
                method=label,
                **metrics,
                **{k: row[k] for k in ("subject", "condition", "clip_id")},
            )
        )
    return output


def main():
    from experiment import study

    trials = study.catalog(True).query("task=='sway'")
    dev = trials.query("cohort=='development'")
    ev = trials.query("cohort=='evaluation'")
    assert set(dev.subject).isdisjoint(ev.subject)
    with ProcessPoolExecutor(3) as pool:
        train = pd.DataFrame(
            [r for rows in pool.map(measure_clip, dev.to_dict("records")) for r in rows]
        )
        gain = fit(train.query("band=='all'"), "d")[0]
        lumbar_gain = fit(train.query("band=='all'"), "l")[0]
        jobs = [(row, gain, lumbar_gain) for row in ev.to_dict("records")]
        data = pd.DataFrame([r for rows in pool.map(check, jobs) for r in rows])
    assert data.clip_id.nunique() == 66 and data.subject.nunique() == 34
    assert data.groupby("clip_id").method.nunique().eq(4).all()
    out = []
    for metric in ["hz_mae", "rms_mae", "acc_rmse", "gyro_rmse", "acc_r", "gyro_r"]:
        table = data.pivot(
            index=["subject", "condition", "clip_id"], columns="method", values=metric
        )
        people = person_means(table.reset_index(), ["pivot", "fitted", "raw", "lumbar"])
        assert np.isfinite(people.to_numpy()).all()
        draws = np.random.default_rng(42136).integers(
            len(people), size=(5000, len(people))
        )
        for name, ref, coefficient in [
            ("fitted", "pivot", gain),
            ("raw", "pivot", 1.0),
            ("lumbar", "pivot", lumbar_gain),
            ("fitted", "lumbar", gain),
        ]:
            delta = people[name] - people[ref]
            lo, hi = np.quantile(delta.to_numpy()[draws].mean(1), [0.025, 0.975])
            out.append(
                {
                    "metric": metric,
                    "method": name,
                    "gain": coefficient,
                    "control": ref,
                    "clips": len(table),
                    "people": len(people),
                    "baseline": people[ref].mean(),
                    "estimate": people[name].mean(),
                    "delta": delta.mean(),
                    "low": lo,
                    "high": hi,
                }
            )
    result = pd.DataFrame(out)
    print(result.to_string(index=False))
    result.to_csv(HERE / "endpoint_results.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
