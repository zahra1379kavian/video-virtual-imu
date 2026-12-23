"""Paired participant-level comparisons. Nothing in this module fits a model."""

import numpy as np
import pandas as pd
from experiment import ACC, EDGES, KEY, LUMBAR, METHODS, PRIVATE, ROOT, TABLES, p

from sensor_reconstruction.track_fusion.experiments.reconstruction.figures.feature_families import (
    icc_columns,
)

DRAWS, SEED = 2000, 20261211
PANEL = {
    "sway_acceleration_rms_AP": "AP RMS",
    "sway_acceleration_rms_ML": "ML RMS",
    "sway_acceleration_ellipse_95_area": "Sway area",
    "sway_jerk_cost": "Jerk cost",
    "sway_extended_lumbar_acceleration_spectral_30_planar": "Mean frequency",
}
FAMILIES = ["Sway magnitude", "Sway frequency & shape", "Sway complexity"]
BASELINES = ("legacy", "sign_only", "repo_unit", "repo_bands", "gravity_unit", "analytic_unit")


def resample(n):
    """Row zero is the empirical sample. Each following row resamples people."""
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    return np.vstack((np.arange(n), draws))


def paired(samples, endpoint, metric, condition, people):
    rows = []
    for name, vals in samples.items():
        low, high = np.nanquantile(vals[1:], [0.025, 0.975])
        row = {
            "condition": condition,
            "endpoint": endpoint,
            "metric": metric,
            "people": people,
            "method": name,
            "estimate": vals[0],
            "lower": low,
            "upper": high,
        }
        for ref in BASELINES:
            change = vals - samples[ref]
            lo, hi = np.nanquantile(change[1:], [0.025, 0.975])
            row.update({f"vs_{ref}": change[0], f"vs_{ref}_low": lo, f"vs_{ref}_high": hi})
        rows.append(row)
    return rows


def feature_scores(clips, people):
    # Freeze the keys from the study without using the old scores for fitting or selection.
    saved = p.csv(ROOT / "results/tables/icc_router_change_by_feature.csv")
    keys = saved.loc[saved.family.isin(FAMILIES), [*KEY, "family"]]
    assert len(keys) == 374
    common = clips.merge(keys, on=KEY, validate="many_to_one").dropna(subset=["worn", *METHODS])
    draws = resample(len(people))
    intervals, rows, family = [], [], {}
    for values, group in common.groupby(KEY + ["family"]):
        meta = dict(zip(KEY + ["family"], values))
        condition, name = meta["condition"], meta["family"]
        participant = group.groupby("subject")[["worn", *METHODS]].mean().reindex(people)
        y = participant.worn.to_numpy()
        n = participant.worn.count()
        if n < 3:
            raise ValueError(f"Too few paired participants for {meta}")
        panel = PANEL.get(meta["feature"])
        icc, mae = {}, {}
        for method in METHODS:
            x = participant[method].to_numpy()
            icc[method] = icc_columns(y[draws].T, x[draws].T)
            diff = x - y
            mae[method] = np.nanmean(np.abs(diff[draws]), axis=1)
            rows.append(
                meta
                | {
                    "method": method,
                    "people": n,
                    "clips": len(group),
                    "icc": icc[method][0],
                    "pearson": participant.worn.corr(participant[method]),
                    "mae": mae[method][0],
                    "bias": np.nanmean(diff),
                    "worn_mean": np.nanmean(y),
                    "predicted_mean": np.nanmean(x),
                }
            )
        if panel:
            intervals.extend(paired(icc, panel, "icc", condition, n))
            intervals.extend(paired(mae, panel, "mae", condition, n))
        family.setdefault((condition, name), []).append(icc)
    for (condition, name), per_feature in family.items():
        medians = {k: np.nanmedian([d[k] for d in per_feature], axis=0) for k in METHODS}
        intervals.extend(paired(medians, name, "median_icc", condition, len(people)))
    features = pd.DataFrame(rows)
    assert len(features) == len(keys) * len(METHODS)
    return features, intervals


def participant_means(frame, fields):
    # Equal weight to each person, averaging repeats within condition first.
    person = frame.groupby(["subject", "condition"])[fields].mean()
    yield "pooled", person.groupby("subject").mean()
    for condition, sub in person.groupby(level="condition"):
        yield condition, sub.droplevel("condition")


def waveform_scores(waves):
    intervals, rows = [], []
    for (site, signal), group in waves.groupby(["sensor", "signal"]):
        fields = [
            "rmse",
            "fixed_r",
            "axis0_r",
            "axis1_r",
            "worn_rms",
            "predicted_rms",
            "amplitude_error",
            "coverage",
        ]
        if site == LUMBAR:
            fields.append("aligned_r")
        by_condition = {}
        for method, df in group.groupby("method"):
            for condition, person in participant_means(df, fields):
                assert len(person) == 34 and person.notna().all().all()
                draws = resample(len(person))
                vals = {k: person[k].to_numpy()[draws].mean(1) for k in fields}
                vals["amplitude_error_pct"] = 100 * vals.pop("amplitude_error") / vals["worn_rms"]
                rows.append(
                    dict(
                        condition=condition,
                        sensor=site,
                        signal=signal,
                        people=len(person),
                        method=method,
                        **{k: v[0] for k, v in vals.items()},
                    )
                )
                by_condition.setdefault(condition, {})[method] = vals
        if site == LUMBAR:
            for condition, methods in by_condition.items():
                for metric in (
                    "rmse",
                    "fixed_r",
                    "axis0_r",
                    "axis1_r",
                    "aligned_r",
                    "amplitude_error_pct",
                ):
                    scores = {k: vals[metric] for k, vals in methods.items()}
                    intervals.extend(paired(scores, signal, metric, condition, 34))
    return pd.DataFrame(rows), intervals


def band_scores(bands):
    rows = []
    group = ["sensor", "method", "band", "axis", "signal"]
    # A signed score is undefined for a zero-energy prediction. Drop that
    # clip/band/axis from all methods together.
    match = ["sensor", "clip_id", "band", "axis", "signal"]
    bands = bands[bands.groupby(match).method.transform("nunique") == len(METHODS)]
    for key, frame in bands.groupby(group):
        for condition, person in participant_means(
            frame.assign(gain=1 / frame.ratio), ["r", "gain"]
        ):
            values = person.r.to_numpy()[resample(len(person))].mean(1)
            lo, hi = np.quantile(values[1:], [0.025, 0.975])
            site, method, band, axis, signal = key
            rows.append(
                {
                    "sensor": site,
                    "condition": condition,
                    "method": method,
                    "signal": signal,
                    "motion_axis": ["AP", "ML"][axis],
                    "lo_hz": EDGES[band],
                    "hi_hz": EDGES[band + 1],
                    "people": len(person),
                    "mean_signed_r": values[0],
                    "lower": lo,
                    "upper": hi,
                    "median_rms_ratio": person.gain.median(),
                }
            )
    return pd.DataFrame(rows)


def verify(features, waves):
    """Validate legacy and current point estimates against both published tables."""
    for path, mappings in [
        (ROOT / "results/tables", {"body": "body", "legacy": "tilt"}),
        (ROOT / "results/problem2/tables", {"repo_bands": "tilt", "repo_unit": "tilt_unit"}),
    ]:
        saved = pd.read_csv(path / "standing_calibration.csv", index_col="method")
        lumbar = pd.read_csv(path / "lumbar_sway_agreement.csv")
        for key, source in mappings.items():
            scores = features[features.method == key]
            if source in lumbar:
                compare = scores.merge(lumbar, on=["feature", "condition"], validate="many_to_one")
                assert len(compare) == 10 and compare.people_x.eq(compare.people_y).all()
                np.testing.assert_allclose(compare.icc, compare[source], atol=1e-8, rtol=0)
            magnitude = scores[scores.family == "Sway magnitude"].groupby("condition").icc.median()
            wave = waves[
                (waves.sensor == LUMBAR)
                & (waves.signal == ACC)
                & (waves.condition == "pooled")
                & (waves.method == key)
            ].iloc[0]
            np.testing.assert_allclose(
                [
                    magnitude.eyes_open,
                    magnitude.eyes_closed,
                    wave.aligned_r,
                    wave.amplitude_error_pct,
                ],
                saved.loc[
                    source, ["eyes_open", "eyes_closed", "waveform_r", "amplitude_error_pct"]
                ],
                atol=1e-7,
                rtol=0,
            )
    print("Original and corrected reference tables reproduced.")


def main():
    clips, waves, bands = p.read(PRIVATE / "paired.pkl")
    people = sorted(clips.subject.unique())
    assert len(people) == 34 and clips.clip_id.nunique() == 69
    features, intervals = feature_scores(clips, people)
    signals, wave_intervals = waveform_scores(waves)
    verify(features, signals)
    paired_table = pd.DataFrame(intervals + wave_intervals)
    features.to_csv(TABLES / "feature_agreement.csv", index=False)
    features[features.feature.isin(PANEL)].assign(endpoint=lambda df: df.feature.map(PANEL)).to_csv(
        TABLES / "lumbar_panel.csv", index=False
    )
    paired_table.to_csv(TABLES / "paired_changes.csv", index=False)
    signals.to_csv(TABLES / "waveforms.csv", index=False)
    band_scores(bands).to_csv(TABLES / "band_agreement.csv", index=False)
    print(
        paired_table.query("metric in ['icc', 'median_icc']")
        .pivot(index=["condition", "endpoint"], columns="method", values="estimate")
        .round(3)
        .to_string()
    )
    print(
        signals.query("condition == 'pooled' and sensor == '6360'").round(5).to_string(index=False)
    )


if __name__ == "__main__":
    main()
