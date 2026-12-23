"""Replay the optional walking track correction on the second half of each walk."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from standing_calibration import ACC, f, m


def score_clip(job):
    row, camera, shift_s = job
    root, frames = m.cameras(row)
    worn, base, routed = f.unpack(row)
    raw, kin = m.fusion.body(row)
    t = base["video_t"]
    grid = np.arange(t[0], t[-1] + 1e-7, 1 / 30)
    settings = m.fusion.settings()
    archive = m.p.read(m.OUT / "work" / (row["clip_id"] + ".pkl"))[0]["tracks"]

    def observations(shift):
        # Changing the query grid for this camera by -d adds d to its track
        # timestamps, retaining the original spatial projection and scale.
        return m.fusion.observations(
            row, raw, kin, grid - shift, frames, root, m.TRACKING, ("alltracker",)
        )

    original = observations(0)
    signals = {}
    for method, shift in (
        ("recorder", 0),
        ("epi_init", shift_s),
        ("reversed", -shift_s),
    ):
        views = original
        if shift and any(v["camera"] == camera for v in original):
            moved = {v["camera"]: v for v in observations(shift)}
            views = [moved[camera] if v["camera"] == camera else v for v in original]
        pos, bone, _, _ = m.fusion.solve(
            views, kin, grid, "alltracker", row["clip_id"], "fine", settings
        )
        signals[method] = m.fusion.reconstruct(base, kin, grid, pos, bone)

    errors = []
    for site in m.SITES:
        np.testing.assert_array_equal(
            archive[site][ACC], signals["recorder"][site][ACC]
        )
        current = routed["sensors"][site]["values"][ACC]
        np.testing.assert_array_equal(base["sensors"][site]["values"][ACC], current)
        ref = worn["sensors"][site]["values"][ACC]
        values = {"routed": current, **{k: v[site][ACC] for k, v in signals.items()}}
        valid = np.isfinite(ref).all(axis=1)
        for trial in (worn, base, routed):
            valid &= trial["valid"] & trial["sensors"][site]["valid"]
        assert np.isfinite(list(values.values())).all()
        sl = m.p.longest(valid)
        if sl.stop - sl.start < 2.5 * base["fs"]:
            continue
        waves = m.p.band(
            np.stack([ref, *values.values()], axis=1)[sl], base["fs"], 0.1, 6.0
        )
        y, *xs = waves.transpose(1, 0, 2)
        errors.append({k: f.rmse(x, y) for k, x in zip(values, xs)})
    if not errors:
        return []
    return [
        {"subject": row["subject"], "method": k, "rmse": v, "sites": len(errors)}
        for k, v in pd.DataFrame(errors).mean().items()
    ]


def walking_trials(catalog, fits):
    jobs = []
    for row in catalog.query("task=='walk'").to_dict("records"):
        ref = row["reference_camera"]
        if row["subject"] not in fits:
            continue
        a, b, start, d = fits[row["subject"]]
        if row["paired_start_s"] < start:
            continue
        if ref not in (a, b) or not {a, b} <= set(m.cameras(row)[1].camera):
            continue
        camera, correction = (b, d) if ref == a else (a, -d)
        jobs.append((row, camera, correction))
    results = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, batch in enumerate(pool.map(score_clip, jobs), 1):
            results.extend(batch)
            if not i % 25 or i == len(jobs):
                print("Verified walking clips", i, "of", len(jobs), flush=True)
    return pd.DataFrame(results)
