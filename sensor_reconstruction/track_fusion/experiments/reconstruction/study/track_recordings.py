"""Run the pretrained AllTracker on anatomical patches at all fifteen sites."""

from study_paths import PAPER_OUTPUT

import argparse
import json
import time
import sys
from pathlib import Path
from fcntl import flock, LOCK_EX, LOCK_NB

HERE = Path(__file__).resolve().parent
EXT = HERE.parents[2] / "tracking"
sys.path.insert(0, str(EXT))
import cv2
import pandas as pd
import torch
from types import SimpleNamespace
from multisite_tracking import tracking
from shared.inputs import PARTS, RUN, STORAGE

OUT = PAPER_OUTPUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--long-chair", action="store_true")
    parser.add_argument("--bouts", action="store_true")
    parser.add_argument("--selection", default="selection.csv")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    src = OUT / "recovery" if args.extra else RUN
    if args.long_chair:
        src = OUT / "recovery/long_chair"
    dest = OUT / "tracking"
    dest.mkdir(parents=True, exist_ok=True)
    dense = tracking.load_model(
        STORAGE / "upstream/alltracker",
        STORAGE / "upstream/checkpoints/alltracker.pth",
        args.device,
    )
    if args.bouts:
        src = OUT / "recovery/bouts"
        expected = set(pd.read_csv(src / args.selection).clip_id)
        done = set()
        while done != expected:
            receipts = {p.stem: p for p in (src / "receipts").glob("*.json")}
            pending = sorted(
                expected.intersection(receipts) - done, reverse=args.reverse
            )
            for name in pending:
                data = json.loads(receipts[name].read_text())
                views = [
                    SimpleNamespace(**r)
                    for r in data["views"]
                    if r["status"] == "ready"
                ]
                run_views(views, src, dest, dense, args)
                if all((dest / (v.view_id + ".npz")).exists() for v in views):
                    done.add(name)
            if done != expected:
                time.sleep(5)
    else:
        rows = list(
            pd.read_csv(src / "manifest.csv").query("status == 'ready'").itertuples()
        )
        run_views(rows, src, dest, dense, args)


def run_views(rows, src, dest, dense, args):
    for row in reversed(rows) if args.reverse else rows:
        path = dest / (row.view_id + ".npz")
        if path.exists():
            continue
        with path.with_suffix(".lock").open("a") as lock:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                continue
            if not path.exists():
                tracking.track(row, path, None, dense, args.device, list(PARTS), src)
                print(row.view_id, flush=True)


if __name__ == "__main__":
    main()
