#!/usr/bin/env python3
"""Compare lumbar angular sway in two cleaned standing trials.

Usage: python preprocessing/imu/plot_sway_extent.py OPEN.h5 CLOSED.h5 OUTPUT.png
"""

import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_angles(path):
    with h5py.File(path) as file:
        return file["t"][:], file["Sensors/6360/Filtered/Angles"][:, :2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("open_trial", type=Path)
    parser.add_argument("closed_trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with h5py.File(args.open_trial) as file:
        subject = file.attrs["subject"]

    trials = [("Eyes open", "#4caa79", *read_angles(args.open_trial)),
              ("Eyes closed", "#6671cb", *read_angles(args.closed_trial))]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7),
                             gridspec_kw={"width_ratios": [3, 1.25]}, layout="constrained")
    directions = ["Forward–backward pitch", "Side-to-side roll"]
    for direction, label in enumerate(directions):
        traces, bars = axes[direction]
        spans = []
        for row, (condition, color, time, angles) in enumerate(trials):
            values = angles[:, direction]
            centered = values - np.median(values)
            span = np.percentile(values, 97.5) - np.percentile(values, 2.5)
            spans.append(span)
            traces.plot(time, centered, color=color, lw=1.1, label=condition)
            bars.barh(row, span, color=color, height=0.55)
            bars.text(span + 0.03, row, f"{span:.2f}°", va="center", fontsize=11)
            print(f"{condition}, {label}: {span:.3f}° central 95% span")
        traces.axhline(0, color="0.6", lw=0.7)
        extent = max(0.1, *(np.max(np.abs(line.get_ydata())) for line in traces.lines))
        traces.set(xlim=(0, 30), ylim=(-1.1 * extent, 1.1 * extent),
                   ylabel=f"{label}\nfrom median (°)")
        traces.grid(alpha=0.2)
        bars.set(xlim=(0, max(1.6, 1.25 * max(spans))), yticks=[0, 1],
                 yticklabels=["Eyes open", "Eyes closed"],
                 xlabel="Central 95% span (°)")
        bars.invert_yaxis()
        bars.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(loc="lower left", ncol=2)
    axes[1, 0].set_xlabel("Time from task start (s)")
    fig.suptitle(f"{subject}: lumbar angular sway during 30 seconds of standing")
    fig.supxlabel("Angle at the low back; physical displacement in cm requires calibrated position data",
                 fontsize=10, color="0.3")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
