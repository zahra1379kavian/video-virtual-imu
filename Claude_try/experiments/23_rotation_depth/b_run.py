"""Step B (run). Track every camera that sees the participant, for every moving-task clip.

The body-model camera of a clip is tracked on the clip's window (+-0.5 s). Every other camera is tracked on a window
2.6 s wider at each end, placed with the study's clock offset where one exists and with zero otherwise, so that its
clock offset can afterwards be estimated from the tracks themselves (step C) for offsets up to about +-2.5 s.
Output: private/checks/tracks/<clip_id>__<camera>.npz and private/checks/track_status.csv.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b_track  # noqa: E402
import vimu  # noqa: E402

OUT = vimu.PRIVATE / "checks"


def main():
    inv = pd.read_csv(OUT / "inventory.csv")
    inv = inv[inv.video.notna() & inv.video.ne("")]
    jobs = []
    for r in inv.itertuples(index=False):
        main_view = r.camera == r.body_camera
        if main_view and not np.isfinite(r.known_offset_s):
            continue
        guess = r.known_offset_s if np.isfinite(r.known_offset_s) else 0.0
        jobs.append(dict(view_id=f"{r.clip_id}__{r.camera}", video=r.video, pose=r.pose, cam_start=r.start_s - guess,
                         cam_end=r.end_s - guess, margin=0.5 if main_view else 2.6, segments=True, out=str(OUT / "tracks"),
                         guess=guess, main=main_view))
    order = np.random.default_rng(0).permutation(len(jobs))            # spread the long walking videos over the pool
    jobs = [jobs[i] for i in order]
    print(len(jobs), "views to track", flush=True)
    rows = []
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 28) as pool:
        for k, (job, result) in enumerate(zip(jobs, pool.map(b_track.track, jobs, chunksize=2)), 1):
            rows.append(dict(view_id=result[0], status=result[1], guess=job["guess"], main=job["main"],
                             cam_start=job["cam_start"], cam_end=job["cam_end"], margin=job["margin"]))
            if k % 250 == 0 or k == len(jobs):
                pd.DataFrame(rows).to_csv(OUT / "track_status.csv", index=False)
                print(k, len(jobs), pd.Series([x["status"] for x in rows]).value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
