"""Step C. Clock offset of every camera to the body-model camera's clock, from the tracks alone (video only).

Signal: vertical image velocity of the three midline patches (lumbar, sternum, forehead), background removed, 0.7-6 Hz,
each scaled to unit RMS. Limb patches are left out: the cameras look down by 11-25 degrees, so a swinging hand's
forward motion shows up as image-vertical motion of opposite sign in opposite views, which favours a half-stride error
(measured: a hand patch agrees at r 0.8 with the other side's patch in the opposite view; keypoint labels are not
swapped). Every roughly level camera sees the trunk's vertical motion alike, whatever its viewing direction.

Walking is periodic, so one clip cannot tell the true offset from one a stride away. Three things remove that:
  1. cameras with an offset read from the recorder's on-screen clock by the study (uncertainty about 0.1 s) are only
     refined, within +-0.35 s of that value (round 1);
  2. the other cameras are slid over +-2.5 s against the body-model camera and against every round-1 camera at once;
     non-body-model cameras were tracked 2.6 s beyond each clip, so pairs of them share the turn-arounds, which are
     not periodic (round 2);
  3. cross-products are pooled over all clips of a recording (one offset per recording and camera).
As a test of round 2, the round-1 cameras are also run through it blind (their known offset is not used) and compared.

Output: private/checks/sync_cameras.csv, one row per recording and camera:
  offset_s   camera time + offset_s = reference-clock time used by the body-model camera's tracks and the clip
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

import vimu  # noqa: E402

OUT = vimu.PRIVATE / "checks"
FS = 60.0
WIDE, NARROW = 150, 21                                                 # lags +-2.5 s and +-0.35 s on the 60 Hz grid
SITES = [0, 1, 2]                                                      # lumbar, sternum, forehead: on the midline
SOS = butter(2, [0.7, 6.0], btype="bandpass", fs=FS, output="sos")


def vertical(clip_id, camera):
    """Camera times and vertical velocity (px/s) of the midline patches, background removed, with NaN gaps."""
    with np.load(OUT / "tracks" / f"{clip_id}__{camera}.npz") as f:
        t, d, n, fps = f["camera_times"], f["deltas"].astype(float), f["counts"], float(f["fps"])
    bg = np.nan_to_num(np.nanmedian(d[:, 15:, 1], axis=1))
    v = (d[:, SITES, 1] - bg[:, None]) * fps
    v[n[:, SITES] < 4] = np.nan
    return t - 0.5 / fps, v


def on_grid(t, v, grid):
    """Resample to the grid and band-pass every finite run of every patch (runs under 1.5 s dropped); unit RMS per patch."""
    out = np.full((len(grid), v.shape[1]), np.nan)
    for j in range(v.shape[1]):
        ok = np.isfinite(v[:, j])
        if ok.sum() < 45:
            continue
        ts = t[ok]
        y = CubicSpline(ts, v[ok, j])(grid)
        pos = np.searchsorted(ts, grid).clip(1, len(ts) - 1)
        y[(grid < ts[0]) | (grid > ts[-1]) | (ts[pos] - ts[pos - 1] > 0.12)] = np.nan
        good = np.isfinite(y)
        edges = np.flatnonzero(np.diff(np.r_[False, good, False]))
        col = np.full(len(grid), np.nan)
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= 1.5 * FS:
                col[a:b] = sosfiltfilt(SOS, y[a:b] - y[a:b].mean())
        rms = np.sqrt(np.nanmean(col ** 2)) if np.isfinite(col).any() else 0.0
        if rms > 1e-9:
            out[:, j] = col / rms
    return out


def curve(job):
    """Cross-products of camera b slid against camera a for one clip: a(t) ~ b(t - lag)."""
    clip_id, cam_a, off_a, cam_b, off_b, span = job
    try:
        ta, va = vertical(clip_id, cam_a)
        tb, vb = vertical(clip_id, cam_b)
    except FileNotFoundError:
        return None
    ta, tb = ta + off_a, tb + off_b
    grid = np.arange(min(ta[0], tb[0]) - span / FS, max(ta[-1], tb[-1]) + span / FS, 1 / FS)
    a, b = on_grid(ta, va, grid), on_grid(tb, vb, grid)
    lags = np.arange(-span, span + 1)
    out = np.zeros((4, len(lags)))
    n = len(grid)
    for i, lag in enumerate(lags):
        lo, hi = max(0, lag), min(n, n + lag)
        x, y = a[lo:hi], b[lo - lag:hi - lag]
        m = np.isfinite(x) & np.isfinite(y)
        x, y = np.where(m, x, 0.0), np.where(m, y, 0.0)
        out[:, i] = np.sum(x * y), np.sum(x * x), np.sum(y * y), m.sum()
    return out


def peak(total, lags, least):
    num, ea, eb, cnt = total
    score = np.where(cnt >= least, num / np.sqrt(ea * eb + 1e-30), np.nan)
    if not np.isfinite(score).any():
        return None
    k = int(np.nanargmax(score))
    shift = 0.0
    if 0 < k < len(score) - 1 and np.isfinite(score[[k - 1, k + 1]]).all():
        y0, y1, y2 = score[k - 1], score[k], score[k + 1]
        if y0 - 2 * y1 + y2 < 0:
            shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    far = np.abs(lags - lags[k]) > 0.25 * FS
    second = float(np.nanmax(score[far])) if np.isfinite(score[far]).any() else np.nan
    return (lags[k] + shift) / FS, float(score[k]), second, float(cnt[k] / FS)


def pooled(pool, jobs, span):
    """Sum of the cross-product curves of a list of jobs, and the list of per-clip best lags."""
    total, clips = np.zeros((4, 2 * span + 1)), []
    lags = np.arange(-span, span + 1)
    for out in pool.map(curve, jobs, chunksize=4):
        if out is None:
            continue
        total += out
        p = peak(out, lags, 2.0 * FS * 1.5)
        if p is not None:
            clips.append(p[0])
    return total, clips


def main():
    inv = pd.read_csv(OUT / "inventory.csv")
    done = {p.stem for p in (OUT / "tracks").glob("*.npz")}
    inv = inv[[f"{c}__{k}" in done for c, k in zip(inv.clip_id, inv.camera)]]
    main_rows = inv[inv.camera.eq(inv.body_camera)].set_index("clip_id")
    inv = inv[inv.clip_id.isin(main_rows.index)]
    others = inv[inv.camera.ne(inv.body_camera)]
    rows = []
    with ProcessPoolExecutor(28) as pool:
        for (subject, task, body_cam), rec in others.groupby(["subject", "task", "body_camera"]):
            known = rec[rec.known_offset_s.notna()].groupby("camera").known_offset_s.median().to_dict()
            refined = {}
            for cam, part in rec.groupby("camera"):
                row = dict(subject=subject, task=task, body_camera=body_cam, camera=cam, clips=len(part),
                           known_offset_s=known.get(cam, np.nan),
                           known_uncertainty_s=part.known_uncertainty_s.median())
                guess = known.get(cam, 0.0)
                if cam in known:                                           # round 1: refine around the study's offset
                    jobs = [(c, body_cam, float(main_rows.known_offset_s[c]), cam, guess, NARROW) for c in part.clip_id]
                    total, clips = pooled(pool, jobs, NARROW)
                    p = peak(total, np.arange(-NARROW, NARROW + 1), 3.0 * FS * 1.5)
                    if p is not None:
                        refined[cam] = guess + p[0]
                        row.update(narrow_lag_s=p[0], narrow_peak=p[1], narrow_seconds=p[3])
                rows.append((row, part, guess))
            for row, part, guess in rows[-rec.camera.nunique():]:           # round 2: wide search, blind
                cam = row["camera"]
                jobs = [(c, body_cam, float(main_rows.known_offset_s[c]), cam, guess, WIDE) for c in part.clip_id]
                total, clips = pooled(pool, jobs, WIDE)
                partners = 0
                for other, off in refined.items():
                    if other == cam:
                        continue
                    shared = part.clip_id[part.clip_id.isin(rec[rec.camera.eq(other)].clip_id)]
                    if len(shared):
                        extra, _ = pooled(pool, [(c, other, off, cam, guess, WIDE) for c in shared], WIDE)
                        total += extra
                        partners += 1
                lags = np.arange(-WIDE, WIDE + 1)
                p = peak(total, lags, 3.0 * FS * 1.5)
                if p is None:
                    continue
                near = [c for c in clips if abs(c - p[0]) < 0.1]
                row.update(guess_s=guess, wide_lag_s=p[0], wide_peak=p[1], wide_second=p[2], wide_seconds=p[3],
                           partners=partners, clips_scored=len(clips), clips_agree=len(near),
                           clip_sd_ms=1000 * float(np.std(near)) if len(near) > 1 else np.nan)
    table = pd.DataFrame([r[0] for r in rows])
    # rule: a camera with a study offset keeps the refined value; any other camera takes the blind estimate
    has_narrow = table.get("narrow_lag_s", pd.Series(np.nan, index=table.index)).notna()
    table["offset_s"] = np.where(has_narrow, table.known_offset_s + table.get("narrow_lag_s", 0.0),
                                 table.get("guess_s", 0.0) + table.get("wide_lag_s", np.nan))
    table["source"] = np.where(has_narrow, "refined", "blind")
    table["peak"] = np.where(has_narrow, table.get("narrow_peak", np.nan), table.get("wide_peak", np.nan))
    table["second"] = np.where(has_narrow, -1.0, table.get("wide_second", np.nan))
    table.to_csv(OUT / "sync_cameras.csv", index=False)
    print(len(table), "recording-cameras")


if __name__ == "__main__":
    main()
