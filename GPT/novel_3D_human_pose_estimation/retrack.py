"""Run the study's AllTracker on actual video frames 1,4,7,... and 2,5,8,..."""

import argparse
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import track_recordings as tr

from sampling import m, phase_folder, sample


def run_view(model, device, view, root, phase, directory):
    if phase not in (1, 2):
        raise ValueError("Only phases 1 and 2 are generated")
    dest = phase_folder(directory, phase) / (view.view_id + ".npz")
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with np.load(root / "tracks" / dest.name) as src:
        times, xy, fps = src["times"], src["xy"], float(src["fps"])
    np.testing.assert_allclose(fps, 30)
    # The original track() starts at index zero and decodes from the first
    # pose time. Shift both together, then restore full-rate background indices.
    with TemporaryDirectory(dir=directory) as tmp:
        work = Path(tmp)
        (work / "tracks").mkdir()
        np.savez(work / "tracks" / dest.name, times=times[phase:], xy=xy[phase:], fps=fps)
        output = work / "motion.npz"
        tr.tracking.track(view, output, None, model, device, list(m.p.PARTS), work)
        with np.load(output) as src:
            values = dict(src)
        idx = values["indices"] + phase
        np.testing.assert_array_equal(idx, np.arange(phase, len(times), 3))
        np.testing.assert_array_equal(times[idx], values["times"])
        np.savez_compressed(output, **(values | {"indices": idx}))
        output.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    args.directory.mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in sample(args.count):
        root, frames = m.cameras(row)
        for phase in (1, 2):
            jobs.extend((v, root, phase) for v in frames.sort_values("camera").itertuples())
    jobs = jobs[args.worker :: args.workers]
    model = tr.tracking.load_model(
        m.STORAGE / "upstream/alltracker",
        m.STORAGE / "upstream/checkpoints/alltracker.pth",
        args.device,
    )
    print(
        args.worker, torch.__version__, torch.cuda.get_device_name(args.device), cv2.__version__
    )
    start = time.monotonic()
    for i, (view, root, phase) in enumerate(jobs, 1):
        run_view(model, args.device, view, root, phase, args.directory)
        print(
            f"Worker {args.worker} finished {i}/{len(jobs)} after {time.monotonic()-start:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
