#!/usr/bin/env python3
"""Measure IMU/video shift correlation before and after a saved alignment.

Usage: python preprocessing/imu/sensor_video_alignment/measure_alignment_lag.py COMPARISON_MANIFEST.json
Positive lag adds time to the IMU timestamps. Inputs are read only.
"""

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .align_imu_video import fit_automatic, prepare_signal, read_imu, read_pose
else:
    from align_imu_video import fit_automatic, prepare_signal, read_imu, read_pose


def eligible_windows(reference, settings):
    width = max(3, int(np.ceil(settings["min_overlap_s"] * settings["fit_hz"])))
    windows = []
    for start in range(0, len(reference["values"]) - width + 1, max(1, width // 2)):
        values = reference["values"][start:start + width]
        values = values[np.isfinite(values)]
        if len(values) >= settings["min_coverage"] * width and values.std() >= settings["min_motion_rad_s"]:
            windows.append((start, start + width))
    return windows


def score_at_lag(reference, source, lag, settings, local, windows):
    tx, ty = reference["times"], source["times"]
    x, y = reference["values"], source["values"]
    other = np.interp(tx - lag, ty, y, left=np.nan, right=np.nan)
    valid = np.isfinite(x) & np.isfinite(other)
    usable = min(np.isfinite(x).sum(), np.isfinite(y).sum())
    required = max(settings["min_overlap_s"] * settings["fit_hz"], settings["min_coverage"] * usable)
    overlap = min(tx[-1], ty[-1] + lag) - max(tx[0], ty[0] + lag)
    if valid.sum() < required or overlap < settings["min_coverage"] * min(np.ptp(tx), np.ptp(ty)):
        return np.nan
    if not local:
        a, b = x[valid], other[valid]
        return float(abs(np.corrcoef(a, b)[0, 1])) if min(a.std(), b.std()) >= settings["min_motion_rad_s"] else np.nan
    scores, counts, possible = [], [], 0
    for start, stop in windows:
        overlap = min(tx[stop - 1], ty[-1] + lag) - max(tx[start], ty[0] + lag)
        possible += overlap >= settings["min_coverage"] * (tx[stop - 1] - tx[start])
        mask = valid[start:stop]
        if mask.sum() < settings["min_coverage"] * (stop - start):
            continue
        a, b = x[start:stop][mask], other[start:stop][mask]
        if min(a.std(), b.std()) < settings["min_motion_rad_s"]:
            continue
        scores.append(abs(np.corrcoef(a, b)[0, 1]))
        counts.append(mask.sum())
    return float(np.average(scores, weights=counts)) if len(scores) >= max(3, settings["min_coverage"] * possible) else np.nan


def zero_lag_comparison(reference, before, after, settings, local, windows):
    """Compare zero lag on identical video samples, and identical local windows."""
    times, x = reference["times"], reference["values"]
    y = np.interp(times, before["times"], before["values"], left=np.nan, right=np.nan)
    z = np.interp(times, after["times"], after["values"], left=np.nan, right=np.nan)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    result = dict(common_zero_samples=int(valid.sum()), common_zero_usable_s=float(valid.sum() / settings["fit_hz"]), before_zero_score=None, after_zero_score=None, zero_score_gain=None)
    if valid.sum() < settings["min_overlap_s"] * settings["fit_hz"]:
        return dict(result, zero_score_reason="Insufficient common usable samples")
    if local:
        scores, counts = [], []
        for start, stop in windows:
            mask = valid[start:stop]
            if mask.sum() < settings["min_coverage"] * (stop - start):
                continue
            a, b, c = [values[start:stop][mask] for values in [x, y, z]]
            if min(a.std(), b.std(), c.std()) < settings["min_motion_rad_s"]:
                continue
            scores.append([abs(np.corrcoef(a, b)[0, 1]), abs(np.corrcoef(a, c)[0, 1])])
            counts.append(mask.sum())
        if len(scores) < 3:
            return dict(result, zero_score_reason="Fewer than three common moving windows")
        first, second = np.average(scores, axis=0, weights=counts)
        result["common_zero_windows"] = len(scores)
    else:
        a, b, c = x[valid], y[valid], z[valid]
        if min(a.std(), b.std(), c.std()) < settings["min_motion_rad_s"]:
            return dict(result, zero_score_reason="Motion below the configured standard-deviation threshold")
        first, second = abs(np.corrcoef(a, b)[0, 1]), abs(np.corrcoef(a, c)[0, 1])
    return dict(result, before_zero_score=float(first), after_zero_score=float(second), zero_score_gain=float(second - first), zero_score_reason="")


def analyze_signals(pose, before, after, settings, local, shift):
    fits = {name: fit_automatic(pose, signal, settings, local=local) for name, signal in [("before", before), ("after", after)]}
    reference = prepare_signal(pose, settings)
    prepared_before, prepared_after = [prepare_signal(signal, settings) for signal in [before, after]]
    windows = eligible_windows(reference, settings) if local else []
    metrics = zero_lag_comparison(reference, prepared_before, prepared_after, settings, local, windows)
    for name, fit in fits.items():
        for source, target in [("offset_s", "peak_lag_s"), ("correlation", "peak_score"), ("peak_margin", "peak_margin"), ("status", "peak_status")]:
            metrics[f"{name}_{target}"] = fit.get(source)
        metrics[f"{name}_peak_reasons"] = "; ".join(fit["reasons"])
    before_lag, after_lag = metrics["before_peak_lag_s"], metrics["after_peak_lag_s"]
    metrics["peak_displacement_s"] = None if before_lag is None or after_lag is None else before_lag - after_lag
    metrics["residual_lag_ms"] = None if after_lag is None else after_lag * 1000
    tolerance = 1 / settings["fit_hz"]
    if after_lag is None:
        outcome = "insufficient_motion_or_coverage"
    elif fits["after"]["status"] != "estimated":
        outcome = "weak_or_ambiguous_peak"
    elif abs(after_lag) <= tolerance:
        outcome = "strong_peak_near_zero"
    else:
        outcome = "strong_peak_away_from_zero"
    metrics.update(outcome=outcome, near_zero_tolerance_s=tolerance)
    centers = [0, shift] + [lag for lag in [before_lag, after_lag] if lag is not None]
    limits = (min(centers) - 2, max(centers) + 2)
    lags = np.unique(np.r_[np.arange(limits[0], limits[1], 1 / settings["fit_hz"]), centers])
    curves = {name: [score_at_lag(reference, signal, lag, settings, local, windows) for lag in lags] for name, signal in [("before", prepared_before), ("after", prepared_after)]}
    return dict(metrics=metrics, fits=fits, lags=lags, curves=curves, plot_limits=limits)


def read_trial(row):
    with h5py.File(row["aligned_file"], "r") as aligned:
        meta = json.loads(aligned.attrs["alignment_metadata"])
        mapping, settings = meta["imu_map"], meta["settings"]
        spec = dict(mapping["imu_signal"], sign=1)
        before = read_imu(Path(row["clean_file"]), spec, meta["configuration"].get("imu_exclusions_s", []), settings)
        before["times"] = before["times"] - before["times"][0]
        native = aligned[f"Native/Sensors/{spec['sensor']}"]
        values = native["Gyroscope"][:, "xyz".index(spec["axis"])]
        indices = aligned["Native/source_sample_index"][:]
        if not np.array_equal(before["time_us"][indices], aligned["Native/Time"][:]):
            raise ValueError(f"Native source timestamps differ for {meta['id']}")
        if not np.array_equal(before["values"][indices], values, equal_nan=True):
            raise ValueError(f"Native values differ; a pure timing comparison is invalid for {meta['id']}")
        values[~native["valid"][:].astype(bool)] = np.nan
        after = dict(times=aligned["Native/timestamps"][:], values=values)
        camera = meta["configuration"]["cameras"][meta["reference_camera"]]
        pose_path = Path(aligned.attrs["pose_source"])
        pose = read_pose(pose_path, mapping["signal"], camera.get("exclusions_s", []), settings, automatic=True)
        method = mapping.get("original_fit", mapping).get("method", "whole_recording_signed_correlation")
        local = method == "local_motion_correlation"
        shifts = after["times"] - before["times"][indices]
    result = analyze_signals(pose, before, after, settings, local, float(shifts[0]))
    metrics = dict(trial=meta["id"], task=meta["task"], condition=meta["condition"], camera=meta["reference_camera"], sensor=spec["sensor"], axis=spec["axis"], score_method=method)
    metrics.update(applied_shift_start_s=float(shifts[0]), applied_shift_end_s=float(shifts[-1]), **result["metrics"])
    metrics.update(independently_validated=False, comparison_uses_alignment_fit_signals=True)
    result.update(metrics=metrics, metadata=meta, clean_file=row["clean_file"], aligned_file=row["aligned_file"], pose_file=str(pose_path))
    return result


def plot_results(results, output):
    rows = (len(results) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(15, rows * 3.8 + 2), squeeze=False)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.84, bottom=0.15, hspace=0.66, wspace=0.20)
    fig.suptitle("IMU–video shift correlation | before and after alignment", x=0.075, ha="left", fontsize=20, weight="bold", y=0.978)
    fig.text(0.075, 0.943, "Positive lag moves IMU timestamps later. Successful timing correction should leave a strong peak near zero lag.", fontsize=11)
    fig.text(0.075, 0.917, "Scores use |Pearson r|, aggregated over moving windows where the pipeline uses local matching. Weak motion is excluded.", fontsize=10, color="#475467")
    labels = dict(strong_peak_near_zero="Strong peak near zero", strong_peak_away_from_zero="Strong peak away from zero", weak_or_ambiguous_peak="Weak / ambiguous peak", insufficient_motion_or_coverage="Insufficient motion / coverage")
    for ax, result in zip(axes.flat, results):
        metrics = result["metrics"]
        for stage, color in [("before", "#667085"), ("after", "#1766a6")]:
            label = "Before: clean IMU" if stage == "before" else "After: aligned Native IMU"
            ax.plot(result["lags"], result["curves"][stage], color=color, label=label, lw=1.5)
            lag, score = metrics[f"{stage}_peak_lag_s"], metrics[f"{stage}_peak_score"]
            if lag is not None:
                ax.scatter([lag], [score], color=color, s=35, zorder=4)
                ax.axvline(lag, color=color, ls=":", alpha=0.5, lw=0.9)
        ax.axvline(0, color="#232b37", ls="--", lw=1.0, label="Zero lag")
        ax.axhline(result["metadata"]["settings"]["min_correlation"], color="#b05d22", ls="--", alpha=0.7, lw=0.9, label="Configured score threshold")
        task = "TUG" if metrics["task"] == "tug" else metrics["task"].replace("_", " ").title()
        ax.set_title(f"{task} · {metrics['condition'].replace('_', ' ')}\n{labels[metrics['outcome']]}", loc="left", fontsize=12, weight="bold", pad=10)
        ax.set(xlim=result["plot_limits"], ylim=(0, 1.01), xlabel="Additional shift applied to IMU timestamps (s)", ylabel="IMU–video correlation score")
        first, second = metrics["before_peak_lag_s"], metrics["after_peak_lag_s"]
        first_text = "unavailable" if first is None else f"{0.0 if abs(first) < 0.0005 else first:+.3f} s"
        second_text = "unavailable" if second is None else f"{0.0 if abs(second) < 0.0005 else second:+.3f} s"
        message = "No reliable correlation curve" if first is None and second is None else f"Peak lag: {first_text} → {second_text}"
        ax.text(0.02, 0.97, message, transform=ax.transAxes, va="top", fontsize=10, bbox=dict(facecolor="white", edgecolor="none", alpha=0.9))
        zero_before, zero_after = metrics["before_zero_score"], metrics["after_zero_score"]
        footer = "Zero-lag comparison unavailable" if zero_before is None else f"Zero-lag score on common samples: {zero_before:.3f} → {zero_after:.3f}"
        ax.text(0, -0.32, footer, transform=ax.transAxes, fontsize=9, color="#475467")
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in list(axes.flat)[len(results):]:
        ax.set_visible(False)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper left", bbox_to_anchor=(0.069, 0.902), ncol=4, frameon=False, fontsize=10)
    fig.text(0.075, 0.066, "Zero-lag gains use identical valid video samples before and after; each lag-curve point uses its own valid overlap.", fontsize=10)
    fig.text(0.075, 0.042, "Peak search covers all lags allowed by the pipeline's overlap checks; plots show the region around zero, applied shift, and the detected peaks.", fontsize=10)
    fig.text(0.075, 0.018, "This reuses the alignment motion signals: it checks timing consistency and does not measure independent synchronization accuracy.", fontsize=10, color="#667085")
    fig.savefig(output / "shift_correlation.png", dpi=180, facecolor="white")
    fig.savefig(output / "shift_correlation.pdf", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison_manifest", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to the comparison manifest's folder")
    args = parser.parse_args()
    output = args.output or args.comparison_manifest.parent
    manifest = json.loads(args.comparison_manifest.read_text())
    results = []
    for row in manifest["trials"]:
        result = read_trial(row)
        metrics = result["metrics"]
        print(f"{metrics['trial']}: lag {metrics['before_peak_lag_s']} -> {metrics['after_peak_lag_s']}; zero score {metrics['before_zero_score']} -> {metrics['after_zero_score']}; {metrics['outcome']}", flush=True)
        results.append(result)
    output.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for result in results for key in result["metrics"]))
    with (output / "shift_correlation_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result["metrics"] for result in results)
    with (output / "shift_correlation_curves.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["trial", "lag_s", "before_score", "after_score"])
        for result in results:
            for lag, before, after in zip(result["lags"], result["curves"]["before"], result["curves"]["after"]):
                writer.writerow([result["metrics"]["trial"], lag, before if np.isfinite(before) else "", after if np.isfinite(after) else ""])
    report = dict(lag_convention="Positive lag adds seconds to IMU timestamps: corr(video(t), imu(t - lag)).", before_timeline="clean t, zero at first retained sample", after_timeline="stored Native/timestamps on the selected video clock", sampling="Both IMU versions use the same anti-aliasing and fit_hz grid preparation; saved Frames are not used.")
    report.update(peak_search="Full overlap-qualified search with the existing pipeline; the same stored sensor, axis, camera and scoring method are used before and after.", zero_lag_comparison="Uses identical video sample timestamps and common valid data before/after. Local scores also use identical moving windows. This common subset can differ from the plotted lag-curve samples.")
    report["score_definition"] = "Absolute Pearson correlation; local matching uses the sample-weighted mean of absolute correlations over eligible moving windows, allowing projection direction changes. No sensor/axis/camera is reselected for this diagnostic."
    report.update(near_zero="Within one fit-grid sample; a descriptive threshold, not measured accuracy.", limitation="These signals were considered when fitting the alignment. A near-zero peak is a consistency diagnostic, not independent timing validation. Residual lag at a weak peak cannot establish timing error.")
    report["trials"] = [{key: value for key, value in result.items() if key not in ["lags", "curves", "metadata"]} for result in results]
    (output / "shift_correlation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_results(results, output)
    print(f"Saved shift correlation image, PDF, metrics, curves and report to {output.resolve()}")


if __name__ == "__main__":
    main()
