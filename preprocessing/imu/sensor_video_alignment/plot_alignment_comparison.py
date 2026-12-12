#!/usr/bin/env python3
"""Plot clean versus aligned IMU signals, separating clock changes from resampling."""

import argparse
import csv
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


CLEAN_COLOR = "#667085"
NATIVE_COLOR = "#1766a6"
FRAME_COLOR = "#d65c22"
SIGNALS = [("Gyroscope", "Angular velocity", "rad/s"), ("Accelerometer", "Acceleration", "m/s²")]


def read_trial(path, clean_dir, sensor_id, axis):
    with h5py.File(path, "r") as aligned:
        metadata = json.loads(aligned.attrs["alignment_metadata"])
        clean_path = clean_dir / Path(aligned.attrs["imu_source"]).name
        with h5py.File(clean_path, "r") as clean:
            indices = aligned["Native/source_sample_index"][:]
            if not np.array_equal(clean["Time"][:][indices], aligned["Native/Time"][:]):
                raise ValueError(f"Native source timestamps do not match {clean_path}")
            origin = int(clean.attrs["recording_start_us"])
            if origin != int(aligned.attrs["recording_start_us"]):
                raise ValueError(f"Recording origins do not match {clean_path}")
            raw_time = (clean["Time"][:].astype(np.int64) - origin) / 1e6
            rate = float(aligned.attrs["imu_rate"] / aligned.attrs["camera_rate"])
            offset = float((aligned.attrs["imu_offset_s"] - aligned.attrs["camera_offset_s"]) / aligned.attrs["camera_rate"])
            mapped_time = offset + rate * raw_time
            native_time = aligned["Native/timestamps"][:]
            frame_time = aligned["Frames/timestamps"][:]
            if not np.allclose(mapped_time[indices], native_time, rtol=0, atol=1e-9):
                raise ValueError(f"Stored timing map does not match Native timestamps in {path}")
            frame_query = aligned["Frames/imu_query_u"][:]
            if not np.allclose(offset + rate * frame_query, frame_time, rtol=0, atol=1e-9):
                raise ValueError(f"Stored timing map does not match Frames timestamps in {path}")
            unchanged = True
            checked = 0
            for sid, group in aligned["Native/Sensors"].items():
                for name in ["Accelerometer", "Gyroscope", "Angles", "Orientation"]:
                    if name in group:
                        unchanged &= np.array_equal(clean[f"Sensors/{sid}/{name}"][:][indices], group[name][:], equal_nan=True)
                        checked += 1
            signals = {}
            native_valid = aligned[f"Native/Sensors/{sensor_id}/valid"][:].astype(bool)
            frame_valid = aligned[f"Frames/Sensors/{sensor_id}/valid"][:].astype(bool)
            for name, _, _ in SIGNALS:
                before = clean[f"Sensors/{sensor_id}/{name}"][:, "xyz".index(axis)]
                native = aligned[f"Native/Sensors/{sensor_id}/{name}"][:, "xyz".index(axis)]
                frames = aligned[f"Frames/Sensors/{sensor_id}/{name}"][:, "xyz".index(axis)]
                native[~native_valid] = np.nan
                frames[~frame_valid] = np.nan
                signals[name] = dict(clean=before, native=native, frames=frames)
            clean_time = clean["t"][:]
            position = str(clean[f"Sensors/{sensor_id}"].attrs["position"])
            count_sensors = len(aligned["Native/Sensors"])
    label = f"{metadata['task'].replace('_', ' ').title()} · {metadata['condition'].replace('_', ' ')} · attempt {metadata['attempt']}"
    metrics = dict(trial=metadata["id"], clean_file=str(clean_path), aligned_file=str(path), sensor=sensor_id, position=position, axis=axis)
    metrics.update(clean_samples=len(clean_time), native_samples=len(native_time), frame_samples=len(frame_time), sensor_valid_frames=int(frame_valid.sum()))
    metrics.update(clean_hz=float(1 / np.median(np.diff(clean_time))), frame_hz=float(1 / np.median(np.diff(frame_time))))
    metrics.update(video_offset_from_clean_zero_s=float(mapped_time[0] - rate * clean_time[0]), rate=rate, drift_ppm=(rate - 1) * 1e6)
    metrics.update(all_native_values_unchanged=bool(unchanged), sensors_checked=count_sensors, native_datasets_checked=checked)
    metrics.update(reference_camera=metadata["reference_camera"], independently_validated=metadata["independently_validated"])
    return dict(metadata=metadata, metrics=metrics, label=label, clean_time=clean_time, mapped_time=mapped_time, native_time=native_time, frame_time=frame_time, signals=signals)


def zoom_window(trial, width):
    values = trial["signals"]["Gyroscope"]["frames"]
    valid = np.isfinite(values)
    times = trial["frame_time"][valid]
    if not len(times):
        raise ValueError(f"No valid gyroscope frames for {trial['metrics']['trial']}")
    center = times[np.argmax(np.abs(values[valid] - np.median(values[valid])))]
    width = min(width, times[-1] - times[0])
    start = np.clip(center - width / 2, times[0], times[-1] - width)
    return start, start + width


def plot_trace(ax, times, values, color, label, **kwargs):
    values = values.copy()
    gaps = np.flatnonzero(np.diff(times) > 1.5 * np.median(np.diff(times))) + 1
    times = np.insert(times, gaps, np.nan)
    values = np.insert(values, gaps, np.nan)
    ax.plot(times, values, color=color, label=label, **kwargs)


def plot_zoom(ax, trial, name, window):
    values = trial["signals"][name]
    plot_trace(ax, trial["mapped_time"], values["clean"], CLEAN_COLOR, "Clean on video time", lw=2.8, alpha=0.45)
    plot_trace(ax, trial["native_time"], values["native"], NATIVE_COLOR, "Aligned Native", lw=1.1)
    plot_trace(ax, trial["frame_time"], values["frames"], FRAME_COLOR, "Aligned Frames", lw=1.1, marker="o", markersize=2.6)
    ax.set_xlim(window)
    visible = [values[key][(trial[clock] >= window[0]) & (trial[clock] <= window[1])] for key, clock in [("clean", "mapped_time"), ("native", "native_time"), ("frames", "frame_time")]]
    finite = np.concatenate(visible)
    finite = finite[np.isfinite(finite)]
    low, high = finite.min(), finite.max()
    padding = max((high - low) * 0.1, 1e-6)
    ax.set_ylim(low - padding, high + padding)


def style_axes(axes):
    for ax in np.asarray(axes).flat:
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)


def save_figure(fig, output):
    fig.savefig(output.with_suffix(".png"), dpi=180, facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot_trial(trial, output, zoom_seconds):
    metrics = trial["metrics"]
    window = zoom_window(trial, zoom_seconds)
    fig, axes = plt.subplots(3, 2, figsize=(15, 10.5))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.11, top=0.86, hspace=0.60, wspace=0.21)
    fig.suptitle(f"{trial['metadata']['subject']} | {trial['label']}", x=0.075, ha="left", y=0.976, fontsize=18, weight="bold")
    transform = f"video time = {metrics['video_offset_from_clean_zero_s']:+.6f} + {metrics['rate']:.9f} × clean time"
    fig.text(0.075, 0.934, f"{metrics['position']} · sensor {metrics['sensor']} · {metrics['axis'].upper()} axis    |    {transform} (seconds)", fontsize=11)
    unchanged = "unchanged" if metrics["all_native_values_unchanged"] else "changed"
    fig.text(0.075, 0.902, f"Retained Native values: {unchanged} across {metrics['sensors_checked']} sensors    |    Sampling: {metrics['clean_hz']:.0f} Hz → {metrics['frame_hz']:.0f} Hz on video frames", fontsize=11, color="#344054")
    full_window = (min(trial["clean_time"][0], trial["native_time"][0]), max(trial["clean_time"][-1], trial["native_time"][-1]))
    for col, (name, label, unit) in enumerate(SIGNALS):
        before_ax, after_ax, zoom_ax = axes[:, col]
        values = trial["signals"][name]
        plot_trace(before_ax, trial["clean_time"], values["clean"], CLEAN_COLOR, "Clean", lw=0.9)
        before_ax.set_title(f"BEFORE · {label}", loc="left", fontsize=12, weight="bold")
        before_ax.set_xlabel("Clean time since first retained sample (s)")
        plot_trace(after_ax, trial["native_time"], values["native"], NATIVE_COLOR, "Native", lw=0.9)
        plot_trace(after_ax, trial["frame_time"], values["frames"], FRAME_COLOR, "Frames", lw=0.9, alpha=0.85)
        after_ax.set_title(f"AFTER · {label}", loc="left", fontsize=12, weight="bold")
        after_ax.set_xlabel("Video time (s)")
        after_ax.legend(loc="upper right", ncol=2, fontsize=9)
        joined = np.concatenate([values["clean"], values["native"], values["frames"]])
        finite = joined[np.isfinite(joined)]
        low, high = finite.min(), finite.max()
        padding = max((high - low) * 0.1, 1e-6)
        for ax in [before_ax, after_ax]:
            ax.set(xlim=full_window, ylim=(low - padding, high + padding), ylabel=f"{metrics['axis'].upper()} axis ({unit})")
        after_ax.axvspan(*window, color="#e7b340", alpha=0.15)
        plot_zoom(zoom_ax, trial, name, window)
        zoom_ax.set_title("CLOSE-UP · same event on video time", loc="left", fontsize=12, weight="bold")
        zoom_ax.set(xlabel="Video time (s)", ylabel=f"{metrics['axis'].upper()} axis ({unit})")
    axes[2, 0].legend(loc="best", fontsize=8)
    style_axes(axes)
    fig.text(0.075, 0.041, "Close-up uses the stored timing map for the clean signal. Frame output is low-pass filtered and interpolated; invalid samples are left as gaps.", fontsize=10, color="#475467")
    status = "independently validated" if metrics["independently_validated"] else "automatic estimate; not independently validated"
    fig.text(0.075, 0.018, f"Reference camera: {metrics['reference_camera']} · {status}. Source: {Path(metrics['clean_file']).name}", fontsize=9, color="#667085")
    save_figure(fig, output)


def plot_overview(trials, output, zoom_seconds):
    fig, axes = plt.subplots(len(trials), 2, figsize=(16, 2.85 * len(trials) + 2), squeeze=False)
    fig.subplots_adjust(left=0.067, right=0.985, bottom=0.07, top=0.89, hspace=0.62, wspace=0.16)
    first = trials[0]["metrics"]
    fig.suptitle(f"{trials[0]['metadata']['subject']} | IMU before and after alignment", x=0.067, ha="left", y=0.98, fontsize=22, weight="bold")
    fig.text(0.067, 0.956, f"{first['position']} · sensor {first['sensor']} · gyroscope {first['axis'].upper()} axis · all {len(trials)} exported trials", fontsize=13)
    handles = [Line2D([], [], color=color, lw=2, label=label) for color, label in [(CLEAN_COLOR, "Before: clean"), (NATIVE_COLOR, "After: Native"), (FRAME_COLOR, "After: Frames")]]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.062, 0.945), ncol=3, frameon=False, fontsize=11)
    fig.text(0.067, 0.91, "TIMING CHANGE · each file's own time origin", fontsize=12, weight="bold")
    fig.text(0.563, 0.91, "SAMPLING CHANGE · same event on video time", fontsize=12, weight="bold")
    for row, trial in enumerate(trials):
        timing_ax, zoom_ax = axes[row]
        values = trial["signals"]["Gyroscope"]
        metrics = trial["metrics"]
        plot_trace(timing_ax, trial["clean_time"], values["clean"], CLEAN_COLOR, "Before", lw=0.75, alpha=0.8)
        plot_trace(timing_ax, trial["native_time"], values["native"], NATIVE_COLOR, "After", lw=0.75, alpha=0.8)
        timing_ax.set_title(trial["label"], loc="left", fontsize=11, weight="bold")
        timing_ax.set(xlabel="Seconds (clean origin / video origin)", ylabel="Angular velocity (rad/s)")
        timing_ax.text(0.99, 0.95, f"Clean zero → video {metrics['video_offset_from_clean_zero_s']:.3f} s", transform=timing_ax.transAxes, ha="right", va="top", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))
        window = zoom_window(trial, zoom_seconds)
        plot_zoom(zoom_ax, trial, "Gyroscope", window)
        zoom_ax.set_title(f"{window[0]:.2f}–{window[1]:.2f} s · {metrics['clean_hz']:.0f} Hz Native → {metrics['frame_hz']:.0f} Hz Frames", loc="left", fontsize=11)
        zoom_ax.set_xlabel("Video time (s); clean signal mapped to the same clock")
        zoom_ax.set_ylabel("Angular velocity (rad/s)")
    style_axes(axes)
    unchanged = all(trial["metrics"]["all_native_values_unchanged"] for trial in trials)
    finding = "Retained Native values match the clean data exactly across all sensors." if unchanged else "Native values differ from the corresponding clean samples; inspect individual trials."
    fig.text(0.067, 0.038, finding + " Frame resampling can change peaks and fine detail.", fontsize=11)
    fig.text(0.067, 0.019, "The left column compares stored clocks; the right column isolates waveform changes. These plots do not independently validate IMU–video synchronization.", fontsize=10, color="#667085")
    save_figure(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clean_dir", type=Path)
    parser.add_argument("aligned_dir", type=Path, help="An alignment run or alignedData folder; the newest run with exports is selected")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "alignment_comparison")
    parser.add_argument("--sensor", default="6306", help="Sensor ID; default is the left upper leg")
    parser.add_argument("--axis", choices=list("xyz"), default="y")
    parser.add_argument("--zoom-seconds", type=float, default=4.0)
    args = parser.parse_args()
    if args.zoom_seconds <= 0:
        parser.error("--zoom-seconds must be positive")
    runs = [path for path in args.aligned_dir.glob("run_*") if any(path.rglob("imu_aligned*.h5"))]
    aligned_dir = max(runs, key=lambda path: path.name) if runs else args.aligned_dir
    paths = sorted(aligned_dir.rglob("imu_aligned*.h5"))
    if not paths:
        parser.error(f"No aligned HDF5 exports found in {aligned_dir}")
    print(f"Alignment run: {aligned_dir}")
    trials = [read_trial(path, args.clean_dir, args.sensor, args.axis) for path in paths]
    args.output.mkdir(parents=True, exist_ok=True)
    for trial in trials:
        plot_trial(trial, args.output / trial["metrics"]["trial"], args.zoom_seconds)
        print(f"{trial['metrics']['trial']}: native values unchanged = {trial['metrics']['all_native_values_unchanged']}")
    plot_overview(trials, args.output / "alignment_comparison_overview", args.zoom_seconds)
    with (args.output / "comparison_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=trials[0]["metrics"])
        writer.writeheader()
        writer.writerows(trial["metrics"] for trial in trials)
    matched = {Path(trial["metrics"]["clean_file"]).name for trial in trials}
    unmatched = sorted(path.name for path in args.clean_dir.glob("*.h5") if path.name not in matched)
    manifest = dict(clean_dir=str(args.clean_dir.resolve()), aligned_dir=str(aligned_dir.resolve()), sensor=args.sensor, axis=args.axis, zoom_seconds=args.zoom_seconds, clean_files_without_exports=unmatched, trials=[trial["metrics"] for trial in trials])
    (args.output / "comparison_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Clean trials without aligned exports: {', '.join(unmatched) or 'none'}")
    print(f"Saved overview, {len(trials)} trial figures (PNG/PDF), metrics and provenance to {args.output.resolve()}")


if __name__ == "__main__":
    main()
