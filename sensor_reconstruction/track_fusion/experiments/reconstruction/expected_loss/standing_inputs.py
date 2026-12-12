"""Stage 11: the inputs of the standing route for every clip, not only the standing clips.

The Stage 2 standing route reads two things that the extension's Stage 9 made for the 76 standing clips only:
the full-bout standing tracks of every camera view, and the per-clip `prepared` file (lever, support, joined
signal). This script makes both for all 277 clips with the SAME code, unchanged:

  track    extension/stage_9/tracking.py `track`  (same frames, crop, seeds and three trackers) on the 370 camera
           views of the clips that are not standing. The 226 standing views are linked, not tracked again.
  prepare  extension/stage_9/experiment.py `prepare` on all clips.
  check    the standing clips must come out identical to what Stage 9 saved.

Everything is written to stage11/standing/. Nothing is written to the extension's folders.
Needs the tracker environment (torch, the two tracker checkpoints) and, for `track`, a GPU:

  py=/Data/zkavian/reconstruct_sensors_by_camera/envs/gvhmr/bin/python
  $py -u stage11/standing_inputs.py track --device cuda:0 &
  $py -u stage11/standing_inputs.py track --device cuda:1 --reverse
  $py -u stage11/standing_inputs.py prepare
  $py -u stage11/standing_inputs.py check
"""

from study_paths import FUSION_CACHE, TRACKING_CACHE

import argparse, pickle, sys
from concurrent.futures import ProcessPoolExecutor
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXT = HERE.parents[2] / "tracking"
sys.path.insert(
    0, str(EXT)
)  # the extension's modules, and never a file of this folder by the same name
import numpy as np
import pandas as pd
from shared.inputs import RUN, catalog

STAND = FUSION_CACHE / "stage11/standing"
TRACKS = STAND / "standing_tracks"
SAVED = TRACKING_CACHE / "stage_9/results"


def ready():
    """Every camera view that is ready and has a standing track in this stage's folder."""
    m = pd.read_csv(RUN / "manifest.csv").query("status=='ready'")
    return m[[(TRACKS / (v + ".npz")).exists() for v in m.view_id]]


def track(device, reverse):
    import cv2, torch
    from multisite_tracking import tracking as tr

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    TRACKS.mkdir(parents=True, exist_ok=True)
    views = pd.read_csv(RUN / "manifest.csv").query("status=='ready'")
    for v in views[views.task == "sway"].view_id:
        link = TRACKS / (v + ".npz")
        if not link.exists():
            try:
                link.symlink_to(SAVED / "standing_tracks" / (v + ".npz"))
            except FileExistsError:
                pass
    model = tr.cotracker(tr.upstream, device)
    dense = tr.load_model(
        tr.STORAGE / "upstream/alltracker",
        tr.STORAGE / "upstream/checkpoints/alltracker.pth",
        device,
    )
    rows = list(views[views.task != "sway"].itertuples())
    for row in rows[::-1] if reverse else rows:
        path = TRACKS / (row.view_id + ".npz")
        failed = path.with_suffix(".failed")
        if path.exists() or failed.exists():
            continue
        with path.with_suffix(".lock").open("a") as lock:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists() or failed.exists():
                continue
            try:
                tr.track(row, path, model, dense, device)
                print(row.view_id, flush=True)
            except Exception as e:  # a view the tracker cannot handle is a camera this route does not have
                failed.write_text(repr(e) + "\n")
                print("FAILED", row.view_id, repr(e), flush=True)


def prep(row):
    from multisite_tracking import experiment as s9

    s9.OUT = STAND
    s9.manifest = ready
    try:
        s9.prepare(row)
        return row["clip_id"], ""
    except Exception as e:  # no file: the clip has no standing route
        return row["clip_id"], repr(e)


def prepare(workers):
    (STAND / "prepared").mkdir(parents=True, exist_ok=True)
    rows = catalog().to_dict("records")
    with ProcessPoolExecutor(workers) as pool:
        out = []
        for i, res in enumerate(pool.map(prep, rows), 1):
            out.append(res)
            if i % 40 == 0 or i == len(rows):
                print(i, "clips prepared", flush=True)
    log = pd.DataFrame(out, columns=["clip_id", "error"]).merge(
        catalog()[["clip_id", "task", "condition", "cohort"]], on="clip_id"
    )
    log.to_csv(STAND / "prepare_log.csv", index=False)
    print(
        log.assign(failed=log.error.ne(""))
        .groupby("task")
        .failed.agg(["size", "sum"])
        .to_string(),
        flush=True,
    )


def check():
    rows = catalog().query("task=='sway'").to_dict("records")
    same = 0
    for row in rows:
        a, b = [
            pickle.load((d / "prepared" / (row["clip_id"] + ".pkl")).open("rb"))[0]
            for d in (STAND, SAVED)
        ]
        assert a.keys() == b.keys(), row["clip_id"]
        for s in a:
            assert (
                a[s][0] == b[s][0]
                and np.array_equal(a[s][1], b[s][1])
                and all(np.array_equal(a[s][2][m], b[s][2][m]) for m in b[s][2])
            ), (row["clip_id"], s)
        same += 1
    print(
        same,
        "of",
        len(rows),
        "standing clips: prepared file identical to the one Stage 9 saved",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("step", choices=["track", "prepare", "check"])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.step == "track":
        track(a.device, a.reverse)
    elif a.step == "prepare":
        prepare(a.workers)
    else:
        check()
