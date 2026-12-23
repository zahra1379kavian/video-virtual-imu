"""Select the test set using video alone, before estimating the alternate tracks."""

from pathlib import Path

import numpy as np

from standing_calibration import f, m

SITES = {"6360": "lumbar", "7490": "sternum"}
SEED = 14525


def same_phase(starts):
    """Allow a different number of complete 100 ms steps at clip boundaries."""
    delta = np.asarray(starts) - starts[0]
    return np.all(np.abs(delta - np.rint(delta * 10) / 10) < 0.001)


def eligible(row):
    root, frames = m.cameras(row)
    if len(frames) != 3 or frames.camera.nunique() != 3:
        return False
    starts = []
    for v in frames.itertuples():
        with np.load(m.TRACKING / (v.view_id + ".npz")) as data:
            if not np.isclose(data["fps"], 10):
                return False
            np.testing.assert_array_equal(data["indices"], 3 * np.arange(len(data["times"])))
            starts.append(data["times"][0])
    if not same_phase(starts):
        return False
    paths = m.p.view_paths(
        row,
        frames=frames,
        background_root=root,
        track_folder=m.TRACKING,
        trackers=("alltracker",),
    )
    return all(len(paths[site]) == 3 for site in SITES)


def sample(count):
    sway = f.catalog().query("task == 'sway' and cohort == 'evaluation'")
    rows = sway.sort_values(["subject", "condition", "clip_id"]).to_dict("records")
    pairs = {}
    for row in rows:
        if eligible(row):
            pairs.setdefault(row["subject"], {}).setdefault(row["condition"], row)
    conditions = ("eyes_open", "eyes_closed")
    people = [s for s, pair in pairs.items() if all(c in pair for c in conditions)]
    if not 1 <= count <= len(people):
        raise ValueError(f"Choose 1 to {len(people)} participants")
    draw = np.random.default_rng(SEED).permutation(people)[:count]
    return [pairs[s][conditions[i % 2]] for i, s in enumerate(draw)]


def phase_folder(directory, phase):
    return m.TRACKING if phase == 0 else Path(directory) / str(phase)
