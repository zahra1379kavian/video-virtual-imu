"""Stage 8, part 1b: the four Stage 4 standing features on the same noisy copies.

Added 8 December 2026. The four Stage 4 features (sway size at sternum and forehead, trunk-thigh
counter-movement share below and above 1 Hz) are not part of the frozen feature extractor, so part 1 never
measured them on the noisy copies and they had no interval.

This pass draws no new noise. For every standing clip it rebuilds the same 200 copies that part 1 made
(same seed, same order of draws, same Stage 2 route) and measures only the four features on them.
Check per clip: the frozen extractor on the rebuilt copy 0 returns the stored row 0 of part 1.
calibrate.py then treats the four like every other feature.
"""

import os, sys, hashlib
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *
import simulate_track_imu as run  # the extension's run.py first: this folder also has a run.py (Stage 1)

assert Path(run.__file__).parent == EXT


def module(label, path):
    spec = spec_from_file_location(label, path)
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


part1 = module("stage8_part1", STAGE_CODE[8] / "evaluate_pendulum_tilt.py")
stage4 = module("stage4", STAGE_CODE[4] / "evaluate_standing_features.py")
DIR = STAGES[8] / "stage4_clips"


def simulation(row):
    target = DIR / (row["clip_id"] + ".pkl")
    if target.is_file():
        return read(target)[4]
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(row["clip_id"].encode()).digest()[:8], "big")
    )
    ts = trials(row)
    base = ts["baseline"]
    trial = part1.selected(row, ts)
    draw = part1.standing_route(row, base)
    real = stage4.map_values(ts["real"])
    point = stage4.map_values(trial)
    names, _, _, stored, _, _ = read(cache(8, row))
    rows = []
    difference = np.nan
    for i in range(part1.DRAWS):
        copy = replace(trial, draw(rng))
        if i == 0:
            # Same copy as part 1: the frozen extractor must return the stored first row.
            try:
                with TemporaryDirectory() as tmp:
                    again = part1.compact(copy, Path(tmp))
            except ValueError as exc:
                if (
                    "length of the input vector x must be greater than padlen"
                    not in str(exc)
                ):
                    raise
                again = {}
            a = np.array([again.get(k, np.nan) for k in names])
            b = stored[0]
            assert (np.isfinite(a) == np.isfinite(b)).all(), row["clip_id"]
            both = np.isfinite(a)
            difference = (
                float(np.max(abs(a[both] - b[both]) / np.maximum(abs(b[both]), 1e-12)))
                if both.any()
                else 0.0
            )
            assert difference < 1e-9, (row["clip_id"], difference)
        rows.append(stage4.map_values(copy))
    keys = sorted(set(real) | set(point) | set().union(*(x.keys() for x in rows)))
    dump(
        target,
        (
            keys,
            real,
            point,
            np.array([[r.get(k, np.nan) for k in keys] for r in rows]).reshape(
                len(rows), len(keys)
            ),
            difference,
        ),
    )
    return difference


def main():
    rows = catalog().query("task=='sway'").to_dict("records")
    with ProcessPoolExecutor(int(os.getenv("METHOD1_WORKERS", 20))) as pool:
        worst = max(pool.map(simulation, rows))
    print(
        len(rows),
        "standing clips; largest relative difference between rebuilt and stored copy 0:",
        worst,
        flush=True,
    )


if __name__ == "__main__":
    main()
