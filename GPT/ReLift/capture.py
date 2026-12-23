"""Keep sparse AllTracker flow and both scores before the study's median reduction."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

# isort: split
import track_recordings as tr

# isort: split
import followup as study
from walking_reconstruction import tracking as walk

tracking = tr.tracking


def capture(view, root, folder, dense, device):
    """Reuse the tracker, including decoding, corner selection and chunk boundaries."""
    filename = view.view_id + ".npz"
    dest = folder / filename
    if dest.is_file():
        return
    chunks = {}
    start = 0
    estimate = tracking.estimate
    seed = walk.seed

    def observe(frames, coords, origins, side, sites, model, network, device):
        nonlocal start
        assert model is None and (origins == origins[:1]).all()
        key = str(start)
        start += len(frames) - 1

        def corners(*args):
            points, groups = seed(*args)
            cells = np.rint(points).astype(int).clip(0, tracking.SIZE - 1)
            chunks[key + "_pixels"] = np.unique(np.column_stack([groups, cells]), axis=0)
            return points, groups

        def record(*args, **kwargs):
            output = network.forward_sliding(*args, **kwargs)
            _, x, y = chunks[key + "_pixels"].T
            for label, values in zip(("flow", "scores"), output[:2]):
                chunks[key + "_" + label] = values[0].numpy()[:, :, y, x].transpose(0, 2, 1)
            chunks[key + "_scale"] = tracking.SIZE / side
            return output

        with patch.object(walk, "seed", corners):
            return estimate(
                frames,
                coords,
                origins,
                side,
                sites,
                None,
                SimpleNamespace(forward_sliding=record),
                device,
            )

    tmp = dest.with_suffix(".partial.npz")
    with patch.object(tracking, "estimate", observe):
        tracking.track(view, tmp, None, dense, device, list(study.m.SITES), root)
    with np.load(tmp) as run, np.load(study.m.TRACKING / filename) as saved:
        for field in ("times", "indices", "fps"):
            np.testing.assert_array_equal(run[field], saved[field])
        delta = run["alltracker"]
        chunks["max_diff_px"] = np.nanmax(abs(delta - saved["alltracker"]))
        chunks["mask_diff"] = np.count_nonzero(np.isnan(delta) != np.isnan(saved["alltracker"]))
        np.savez(tmp, **dict(run), **chunks)
    tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    args.folder.mkdir(parents=True, exist_ok=True)
    clips = study.catalog().query("task == 'sway' and cohort == 'evaluation'")
    jobs = []
    for row in clips.sort_values("clip_id").to_dict("records"):
        root, frames = study.m.cameras(row)
        jobs.extend((v, root) for v in frames.sort_values("camera").itertuples())
    assert len({v.view_id for v, _ in jobs}) == len(jobs)
    jobs = jobs[: args.limit][args.worker :: args.workers]
    dense = tracking.load_model(
        tr.STORAGE / "upstream/alltracker",
        tr.STORAGE / "upstream/checkpoints/alltracker.pth",
        args.device,
    )
    print(args.worker, torch.__version__, torch.cuda.get_device_name(args.device), cv2.__version__)
    start = time.monotonic()
    for i, (view, root) in enumerate(jobs, 1):
        capture(view, root, args.folder, dense, args.device)
        if i == 1 or i % 5 == 0 or i == len(jobs):
            print(
                f"worker {args.worker} completed {i}/{len(jobs)} in {time.monotonic() - start:.1f}s"
            )


if __name__ == "__main__":
    main()
