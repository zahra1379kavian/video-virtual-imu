"""Run VIDIMU-TOOLS, check Figure 5 against page 6, and export its four rows."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
import numpy as np

ROOT = Path(__file__).resolve().parent
TOOLS = ROOT / "vidimu-tools"
NOTEBOOK = TOOLS / "synchronize" / "EstimateFileSynchronization.ipynb"
ARCHIVE = Path(
    "/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/"
    "Zahra-Thesis-Data/fall_datasets/VIDIMU/dataset.zip"
)
# Transcribed from Fig. 5, arXiv:2303.16150, p. 6. Used only as test expectations.
# Trial, RMSEs in panels C/D/E (degrees), samples removed from IMU/video.
PAPER = [
    ("S40_A01_T01", "8.10", "2.87", "2.87", 0, 0),
    ("S41_A01_T02", "12.56", "12.39", "6.09", 0, 4),
    ("S42_A01_T01", "13.06", "8.82", "2.95", 0, 3),
    ("S44_A01_T01", "8.24", "4.61", "3.23", 1, 0),
]


def verify_source():
    for line in (ROOT / "upstream.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if hashlib.sha256((TOOLS / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Upstream file differs from commit 649fdf0: {name}")


def stage_pairs(archive, work, subjects, activities):
    """Extract only the original, unsynchronized inputs the notebook will read."""
    with ZipFile(archive) as z:
        # The supplied ZIP has extra bytes later in the archive. zipfile treats
        # these as a prefix, but the first local header actually starts at zero.
        offset = z.infolist()[0].header_offset
        if offset:
            if (offset, archive.stat().st_size) != (95_975_699, 432_795_341):
                raise ValueError(f"Unrecognized ZIP offset {offset} in {archive}")
            print(f"Using unadjusted ZIP offsets for videoandimus ({offset:,} extra bytes).")

        names = set(z.namelist())
        selected = []
        for subject in subjects:
            folder = f"dataset/videoandimus/{subject}/"
            for activity in activities:
                # Match the notebook's first existing ik_ trial, including S41 T02.
                for trial in range(1, 6):
                    base = f"{subject}_{activity}_T{trial:02d}"
                    mot = f"{folder}ik_{base}.mot"
                    if mot in names:
                        selected.extend([mot, f"{folder}{base}.csv"])
                        break
                else:
                    raise FileNotFoundError(f"No motion file for {subject} {activity}")

        for name in sorted(selected, key=lambda n: z.getinfo(n).header_offset):
            info = z.getinfo(name)
            info.header_offset -= offset
            # read() checks the local filename and CRC before writing the file.
            data = z.read(info)
            dest = work / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        print(f"Read and CRC-checked {len(selected)} inputs ({len(selected) // 2} pairs).")


def run_notebook(archive, work, full):
    """Execute the original plain Python cells, with run settings in memory."""
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    scope = {"__name__": "__main__"}
    old_dir = Path.cwd()
    # The notebook imports ../utils relative to its working directory.
    os.chdir(NOTEBOOK.parent)
    try:
        for index, cell in enumerate(cells):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if index == 10:  # Activity loop in the pinned notebook
                if not full:
                    scope["subjects"] = scope["subjects"][:4]
                    scope["dataset_activities"] = scope["dataset_activities"][:1]
                    scope["activities_legend"] = scope["activities_legend"][:1]
                stage_pairs(archive, work, scope["subjects"], scope["dataset_activities"])
            exec(compile(source, f"{NOTEBOOK.name} cell {index}", "exec"), scope)
            if index == 4:  # Dataset root setting in the upstream README
                scope["fulldatasetpath"] = str(work)
    finally:
        os.chdir(old_dir)

    figures = [plt.figure(n) for n in plt.get_fignums()]
    if len(figures) != len(scope["dataset_activities"]):
        raise RuntimeError("Unexpected number of activity plots")
    for fig in figures:
        if len(fig.axes) != 5 * len(scope["subjects"]) or any(not a.lines for a in fig.axes):
            raise RuntimeError(f"Missing panels in figure {fig.number}")
    print(f"Notebook completed with {len(figures) * len(scope['subjects'])} plotted trials.")
    return figures[0]  # A01


def verify_figure(fig):
    """Independently check the plotted samples, title values, trial IDs and shifts."""
    print("Trial         Smooth   Center   Shift   Cut IMU   Cut video")
    for i, expected in enumerate(PAPER):
        a, b, c, d, e = fig.axes[5 * i : 5 * i + 5]
        trial = a.get_title().split(".")[0]
        if "knee_angle_l" not in a.get_title() or not b.get_title().startswith(trial + ".csv"):
            raise ValueError(f"Wrong joint or video for {trial}")
        errors = []
        for panel in (c, d, e):
            imu, video = [line.get_ydata() for line in panel.lines]
            if len(imu) != 180 or len(video) != 180:
                raise ValueError(f"Wrong comparison length for {trial}")
            rmse = f"{np.sqrt(np.mean((imu - video) ** 2)):.2f}"
            if panel.get_title().split("RMSE: ")[1].split()[0] != rmse:
                raise ValueError(f"RMSE label disagrees with plotted data for {trial}")
            errors.append(rmse)
        cuts = re.search(r"cut imu:(\d+), cut vid:(\d+)", e.get_title())
        if not cuts:
            raise ValueError(f"Missing shift labels for {trial}")
        shifts = tuple(map(int, cuts.groups()))
        # A shift of k must leave the last 180-k samples of D at the start of E.
        for before, after, k in zip(d.lines, e.lines, shifts):
            np.testing.assert_array_equal(before.get_ydata()[k:], after.get_ydata()[:180-k])
        actual = (trial, *errors, *shifts)
        print("{:<13} {:>6}   {:>6}  {:>6}   {:>7}   {:>9}".format(*actual))
        if actual != expected:
            raise ValueError(f"Figure 5 mismatch: {actual} vs paper {expected}")
    print("PASS — 12 RMSEs at published precision and 8 sample counts match Figure 5.")


def export_figure(fig):
    """Keep the authors' axes and traces, adding the paper's A–E column layout."""
    for panel in fig.axes[20:]:
        panel.remove()
    fig.set_size_inches(30, 12.8)
    # Start both exports with the same margins, regardless of the original row count.
    fig.subplots_adjust(left=0.03, right=0.99, bottom=0.05, top=0.9, wspace=0.15, hspace=0.45)
    grid = fig.add_gridspec(4, 5)
    for i, panel in enumerate(fig.axes):
        panel.set_subplotspec(grid[i])
        panel.tick_params(labelsize=12)
        panel.xaxis.label.set_size(14)
        panel.yaxis.label.set_size(14)
        panel.title.set_size(15)

    family = "Times New Roman"
    try:
        font_manager.findfont(family, fallback_to_default=False)
    except ValueError:
        family = "DejaVu Sans"
        print(f"Times New Roman unavailable, using {family}.")
    fig.suptitle("A01   Walking forward   ·   Left knee angle", y=0.998, fontsize=22)
    for text in fig.findobj(Text):
        text.set_fontfamily(family)
    grid.tight_layout(fig, rect=(0, 0, 1, 0.955), pad=0.6, h_pad=1.2, w_pad=1.2)
    headings = [
        "A. IMU estimate",
        "B. Video estimate",
        "C. Smoothed signals (6 s)",
        "D. Mean removed (6 s)",
        "E. Synchronized signals (6 s)",
    ]
    for panel, label in zip(fig.axes[:5], headings):
        box = panel.get_position()
        fig.text(
            (box.x0 + box.x1) / 2, 0.948, label, ha="center", va="center",
            family=family, fontsize=19, weight="bold",
        )
    path = ROOT / "results" / "figure5.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", pad_inches=0.12)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="Path to dataset.zip")
    parser.add_argument("--full", action="store_true", help="Use all upstream subjects and activities")
    args = parser.parse_args()
    verify_source()
    with TemporaryDirectory(dir=ROOT, prefix=".vidimu-") as tmp:
        fig = run_notebook(args.archive.resolve(), Path(tmp), args.full)
        verify_figure(fig)
        export_figure(fig)
        plt.close("all")


if __name__ == "__main__":
    main()
