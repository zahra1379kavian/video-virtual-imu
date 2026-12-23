"""Test ReLift-style initialization on actual 3-D residuals before differentiation."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from scipy.signal import butter, sosfiltfilt

from paired import comparison

HERE = Path(__file__).resolve().parent
METHODS = ("routed", "tracks", "linear", "margin", "lowpass")


def complete(correction, cameras, margin=0):
    """Interpolate missing 3-D residuals, holding the nearest reliable endpoint.

    cameras[t, v] is the support actually used by the 3-D solve. A margin of
    three grid samples also masks 100 ms on either side of a view change.
    """
    good = cameras.any(axis=1)
    if margin:
        switch = (cameras[1:] != cameras[:-1]).any(axis=1)
        edge = np.r_[False, switch] | np.r_[switch, False]
        good &= ~binary_dilation(edge, structure=np.ones(2 * margin - 1, bool))
    keep = np.flatnonzero(good)
    if len(keep) < 2 or good.all():
        return correction.copy()
    return np.column_stack([np.interp(np.arange(len(good)), keep, y[keep]) for y in correction.T])


def support(views, grid, sites, neighbors):
    """Mirror the valid.sum() cutoff in motion_fusion/fuse_body_and_tracks.solve."""
    neighbor = [sites.index(neighbors[s]) for s in sites]
    if not views:
        empty = np.zeros((len(grid), len(sites), 0), bool)
        return empty, empty
    observed = np.stack([v["packs"]["alltracker"][1] for v in views], axis=-1)
    both = observed & observed[:, neighbor]
    return tuple(
        valid & (valid.sum(axis=0) >= max(6, 0.35 * len(grid))) for valid in (observed, both)
    )


def repair(values, masks, margin):
    return np.stack(
        [complete(x, ok, margin) for x, ok in zip(values.swapaxes(0, 1), masks.swapaxes(0, 1))],
        axis=1,
    )


def score_clip(row):
    import followup as f

    m = f.m
    real, base, routed = f.unpack(row)
    t = base["video_t"]
    grid = np.arange(t[0], t[-1] + 1e-7, 1 / 30)
    raw, kin = m.fusion.body(row)
    root, frames = m.cameras(row)
    views = m.fusion.observations(row, raw, kin, grid, frames, root, m.TRACKING, ("alltracker",))
    settings = m.fusion.settings()
    assert settings["separate_tilt"]
    pos, bone, _, _ = m.fusion.solve(
        views, kin, grid, "alltracker", row["clip_id"], "fine", settings
    )
    masks = support(views, grid, m.SITES, m.fusion.NEIGHBOR)
    original = (pos, bone)
    for values, valid in zip(original, masks):
        assert not np.any(values[~valid.any(axis=-1)])
    sos = butter(4, 4, fs=30, output="sos")
    changes = {
        "tracks": original,
        "linear": tuple(repair(x, ok, 0) for x, ok in zip(original, masks)),
        "margin": tuple(repair(x, ok, 3) for x, ok in zip(original, masks)),
        # Control for a simple low-pass applied after changes in view support.
        "lowpass": tuple(sosfiltfilt(sos, x, axis=0) for x in original),
    }
    signals = {k: m.fusion.reconstruct(base, kin, grid, *corr) for k, corr in changes.items()}
    archive = m.p.read(m.OUT / "work" / (row["clip_id"] + ".pkl"))[0]["tracks"]
    rows = []
    for j, s in enumerate(m.SITES):
        for signal in m.SIGNALS:
            camera_masks = masks if signal == "Accelerometer" else masks[1:]
            switched = any(np.diff(mask[:, j], axis=0).any() for mask in camera_masks)
            np.testing.assert_array_equal(archive[s][signal], signals["tracks"][s][signal])
            current = routed["sensors"][s]["values"][signal]
            np.testing.assert_array_equal(base["sensors"][s]["values"][signal], current)
            target = real["sensors"][s]["values"][signal]
            data = [current, *[signals[k][s][signal] for k in METHODS[1:]]]
            assert np.isfinite(data).all()
            valid = np.isfinite(target).all(1)
            for trial in (real, base, routed):
                valid &= trial["valid"] & trial["sensors"][s]["valid"]
            sl = m.p.longest(valid)
            if sl.stop - sl.start < 2.5 * base["fs"]:
                continue
            waves = m.p.band(np.stack([target, *data], axis=1)[sl], base["fs"], 0.1, 6.0)
            y, *x = waves.transpose(1, 0, 2)
            factor = 180 / np.pi if signal == "Gyroscope" else 1.0
            errors = {k: factor * f.rmse(a, y) for k, a in zip(METHODS, x)}
            rows.append(
                dict(
                    subject=row["subject"],
                    task=row["task"],
                    clip_id=row["clip_id"],
                    signal=signal,
                    switched=switched,
                    **errors,
                )
            )
    return rows


def summary(scores):
    """Equal participant weights. Report all sensors and those with support changes."""
    records = []
    for (task, signal), data in scores.groupby(["task", "signal"]):
        for scope, subset in (("all", data), ("switch", data[data.switched])):
            if subset.empty:
                continue
            people = (
                subset.groupby(["subject", "clip_id"])[list(METHODS)]
                .mean()
                .groupby("subject")
                .mean()
            )
            for method, control in [
                ("linear", "tracks"),
                ("margin", "tracks"),
                ("lowpass", "tracks"),
                ("margin", "lowpass"),
                ("tracks", "routed"),
                ("linear", "routed"),
                ("margin", "routed"),
                ("lowpass", "routed"),
            ]:
                records.append(
                    {
                        "task": task,
                        "signal": signal,
                        "scope": scope,
                        "clips": subset.clip_id.nunique(),
                        "site_clips": len(subset),
                        **comparison(people, method, control),
                    }
                )
    return pd.DataFrame(records)


def main():
    import followup as f

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    tasks = f.catalog().query("cohort == 'evaluation' and task in ['tug', 'turn_360']")
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, batch in enumerate(pool.map(score_clip, tasks.to_dict("records")), 1):
            rows.extend(batch)
            if i % 20 == 0 or i == len(tasks):
                print(f"Scored {i}/{len(tasks)} moving clips")
    results = summary(pd.DataFrame(rows))
    print(results.query("scope == 'all' and control == 'routed'").to_string(index=False))
    args.output.mkdir(exist_ok=True, parents=True)
    results.to_csv(args.output / "moving.csv", index=False)


if __name__ == "__main__":
    main()
