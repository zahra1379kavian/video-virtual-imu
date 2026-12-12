"""Estimate clock differences using only video pose trajectories.

Corrected 8 December 2026. The offsets are computed as in ../method1/stage5. What changed is the test.
The reference clocks are themselves uncertain (median 0.067 s per camera, up to 0.11 s), so a difference from
the reference smaller than that says nothing about the video offset. Each pair is now tested three ways:
within one frame (the plan's rule), within one frame plus the stated uncertainty of the two reference clocks,
and within 0.15 s (the tolerance used when the reference clocks were validated).
"""

import sys
from pathlib import Path
from itertools import combinations
import h5py
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion_workflow import *


def descriptor(path):
    with h5py.File(path) as h:
        t = h["timestamps"][:]
        xy = h["keypoints/clean_xy"][:, [5, 6, 9, 10, 11, 12, 15, 16]].astype(float)
        xy[h["track_id"][:] < 0] = np.nan
    grid = np.arange(0, t[-1], 1 / 30)
    arr = []
    for j in range(xy.shape[1]):
        good = np.isfinite(xy[:, j]).all(1)
        if good.sum() < 12:
            arr.extend([np.full(len(grid), np.nan)] * 2)
            continue
        x = interp(grid, t[good], xy[good, j])
        speed = np.gradient(gaussian_filter1d(x, 1.5, axis=0), axis=0)
        i = np.searchsorted(t[good], grid).clip(1, good.sum() - 1)
        valid = (
            (t[good][i] - t[good][i - 1] < 0.25)
            & (grid >= t[good][0])
            & (grid <= t[good][-1])
        )
        arr.extend(
            [
                np.where(valid, f, np.nan)
                for f in (speed[:, 1], np.linalg.norm(speed, axis=1))
            ]
        )
    return np.array(arr)


def match(x, y):
    # lag k means y occurs k frames earlier, so add k/30 to y's clock.
    offsets = np.arange(-150, 151)
    stats = []
    for a, b in zip(x, y):
        ma, mb = np.isfinite(a), np.isfinite(b)
        if min(ma.sum(), mb.sum()) < 60:
            continue
        av, bv = np.nan_to_num(a), np.nan_to_num(b)
        index = len(b) - 1 + offsets
        if index.min() < 0 or index.max() >= len(a) + len(b) - 1:
            continue

        def cross(u, v):
            return correlate(u, v, mode="full", method="fft")[index]

        ma, mb = ma.astype(float), mb.astype(float)
        n = cross(ma, mb)
        sa, sb = cross(av, mb), cross(ma, bv)
        cov = cross(av, bv) - sa * sb / np.maximum(n, 1)
        den = np.sqrt(
            np.maximum(0, cross(av**2, mb) - sa**2 / np.maximum(n, 1))
            * np.maximum(0, cross(ma, bv**2) - sb**2 / np.maximum(n, 1))
        )
        stats.append(
            np.where(
                (den > 1e-9) & (n >= max(60, 0.6 * n.max())),
                cov / np.maximum(den, 1e-9),
                np.nan,
            )
        )
    if not stats:
        return np.nan, np.nan, np.nan
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        curve = np.nanmedian(stats, axis=0)
    if not np.isfinite(curve).any():
        return np.nan, np.nan, np.nan
    pos = np.nanargmax(curve)
    far = abs(offsets - offsets[pos]) >= 6
    return offsets[pos] / 30, curve[pos], curve[pos] - np.nanmax(curve[far])


def session(group):
    obs = {
        r.camera: descriptor(r.pose)
        for r in group.itertuples()
        if Path(r.pose).is_file()
    }
    ref = group.reference_camera.iloc[0]
    known = group.set_index("camera").camera_offset_s.to_dict()
    unc = group.set_index("camera").clock_uncertainty_s.to_dict()
    rows = []
    for a, b in combinations(sorted(obs), 2):
        d, peak, gap = match(obs[a], obs[b])
        delta = known.get(b, np.nan) - known.get(a, np.nan)
        rows.append(
            dict(
                subject=group.subject.iloc[0],
                cohort=group.scope.iloc[0],
                task=group.task.iloc[0],
                condition=group.condition.iloc[0],
                camera_a=a,
                camera_b=b,
                reference=ref,
                offset_b_minus_a=d,
                clock_b_minus_a=delta,
                reference_uncertainty_s=unc.get(a, np.nan) + unc.get(b, np.nan),
                peak=peak,
                margin=gap,
                clear=peak >= 0.55 and gap >= 0.05,
            )
        )
    return rows


def main():
    rows = MAN.drop_duplicates(["subject", "task", "condition", "camera"])
    g = [v for _, v in rows.groupby(["subject", "task", "condition"])]
    data = pd.DataFrame([r for out in pool_map(session, g, 5) for r in out])
    data["error_s"] = (data.offset_b_minus_a - data.clock_b_minus_a).abs()
    data["within_frame"] = data.error_s <= 1 / 30 + 1e-8
    data["within_reference"] = (
        data.error_s <= 1 / 30 + data.reference_uncertainty_s + 1e-8
    )
    data["within_015"] = data.error_s <= 0.15 + 1e-8
    data.to_csv(STAGES[5] / "offsets.csv", index=False)
    test = data[data.clock_b_minus_a.notna() & data.offset_b_minus_a.notna()]
    rows = []
    for cohort in ["development", "evaluation", "all"]:
        frame = test if cohort == "all" else test[test.cohort == cohort]
        for name, g in [("all pairs", frame), ("clear matches", frame[frame.clear])]:
            rows.append(
                dict(
                    cohort=cohort,
                    pairs=name,
                    n=len(g),
                    within_frame=g.within_frame.mean(),
                    within_reference=g.within_reference.mean(),
                    within_015=g.within_015.mean(),
                    median_reference_uncertainty_s=g.reference_uncertainty_s.median(),
                    median_error_s=g.error_s.median(),
                    off_by_more_than_1s=(g.error_s > 1).mean(),
                )
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(STAGES[5] / "summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(
        "unchecked pairs:",
        int(data.clock_b_minus_a.isna().sum()),
        "of which clear:",
        int((data.clock_b_minus_a.isna() & data.clear).sum()),
    )


if __name__ == "__main__":
    main()
