"""Local, video-only camera clock refinement for labelled 2D joints.

All corrections are in 30 Hz frames. Add d to camera B timestamps, which
samples its original trajectory at t - d on A's time axis.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.signal import savgol_filter

from GPT.GEOMVT.geometry import sampson

FPS = 30
RADIUS = 4
LAGS = np.arange(-RADIUS, RADIUS + 1)
MIN_POINTS = 60


def resample(times, xy, grid):
    """Linear interpolation in seconds. Keep missing detections and large gaps."""
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Expected strictly increasing frame timestamps")
    i = np.searchsorted(times, grid).clip(1, len(times) - 1)
    dt = times[i] - times[i - 1]
    w = (grid - times[i - 1]) / dt
    y = xy[i - 1] + w[:, None, None] * (xy[i] - xy[i - 1])
    left, right = np.abs(w) < 1e-7, np.abs(1 - w) < 1e-7
    y[left], y[right] = xy[i[left] - 1], xy[i[right]]
    y[~(left | right) & ((w < 0) | (w > 1) | (dt > 1.8 / FPS))] = np.nan
    return y


def common(a, b):
    """Use the same time/joint indices across the entire local search."""
    valid_b = minimum_filter1d(
        np.isfinite(b).all(-1).astype(np.uint8), len(LAGS), axis=0, mode="constant"
    )
    return np.isfinite(a).all(-1) & valid_b.astype(bool)


def at(x, t, joint, d):
    """Linear interpolation on common support for corrections within the search."""
    if abs(d) > RADIUS:
        raise ValueError("Correction exceeds search range")
    k = int(np.floor(d))
    y = x[t - k, joint]
    if k == d:
        return y
    return y + (d - k) * (x[t - k - 1, joint] - y)


def quadratic_time(A, B, C):
    """SyncTAP Eq. 2 and Appendix A.1, for nonzero normal velocity B."""
    disc = B * B - 4 * A * C
    root = np.sqrt(np.maximum(0, disc))
    stable = -2 * C / (B + np.copysign(root, B))
    return np.where(disc < 0, -C / B, stable)


def peak(scores, step=1.0):
    """Sub-bin maximum, declining flat curves and optima at the search limit."""
    k = int(np.argmax(scores))
    if k == 0 or k == len(scores) - 1:
        return np.nan
    left, center, right = scores[k - 1 : k + 2]
    curvature = 2 * center - left - right
    if curvature < 1e-10:
        return np.nan
    return step * (k - len(scores) // 2 + 0.5 * (right - left) / curvature)


def epi_init(F, a, b, v, acc, t, j):
    """Iterate the pairwise part of EpiInit with one fixed reference camera."""
    lines = np.column_stack([a[t, j], np.ones(len(t))]) @ F.T
    lines /= np.maximum(np.linalg.norm(lines[:, :2], axis=1, keepdims=True), 1e-12)
    normal = lines[:, :2]

    def project(x):
        return (x * normal).sum(axis=1)

    d = 0.0
    for _ in range(4):
        velocity = at(v, t, j, d)
        speed = np.linalg.norm(velocity, axis=1)
        A = 0.5 * project(at(acc, t, j, d))
        B = project(velocity)
        C = project(at(b, t, j, d)) + lines[:, 2]
        cosine = np.abs(B) / np.maximum(speed, 1e-12)
        use = (speed >= 2) & (np.abs(B) >= 1) & (cosine >= 0.25)
        if use.sum() < MIN_POINTS or len(np.unique(t[use])) < 15:
            return np.nan
        # A root T advances the sampled position in B, so subtract T from d.
        votes = d - quadratic_time(A[use], B[use], C[use])
        bins = np.arange(-8.125, 8.126, 0.25)
        hist = np.histogram(votes, bins, weights=cosine[use])[0]
        updated = peak(gaussian_filter1d(hist, 2.0), 0.25)
        if not np.isfinite(updated) or abs(updated) >= RADIUS:
            return np.nan
        if abs(updated - d) < 0.02:
            return updated
        d = updated
    return d


def velocity_control(va, vb, mask):
    """Local analogue of stage 5's median correlation of vertical speed and speed."""
    scores = []
    for j in range(mask.shape[1]):
        t = np.flatnonzero(mask[:, j])
        if len(t) < MIN_POINTS:
            continue
        x, y = va[t, j], vb[t[None, :] - LAGS[:, None], j]
        for a, b in [
            (x[:, 1], y[:, :, 1]),
            (np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1)),
        ]:
            a, b = a - a.mean(), b - b.mean(axis=1, keepdims=True)
            den = np.linalg.norm(a) * np.linalg.norm(b, axis=1)
            if np.min(den) > 1e-9:
                scores.append((b @ a) / den)
    return peak(np.median(scores, axis=0)) if scores else np.nan


def estimate(F, a, b):
    """Compare three residual estimators on a common 30 Hz grid, T x joints x 2."""

    def smooth(x, order):
        return savgol_filter(x, 7, 2, deriv=order, axis=0, mode="constant", cval=np.nan)

    pa, pb = smooth(a, 0), smooth(b, 0)
    va, vb = smooth(a, 1), smooth(b, 1)
    mask = common(pa, pb)
    t, j = np.where(mask & (np.linalg.norm(va, axis=-1) >= 2))
    estimates = {
        "velocity": velocity_control(va, vb, mask),
        "epi_init": np.nan,
        "sampson": np.nan,
    }
    if len(t) < MIN_POINTS or len(np.unique(t)) < 15:
        return estimates
    estimates["epi_init"] = epi_init(F, pa, pb, vb, smooth(b, 2), t, j)
    # Geometry-only alternative inspired by Eq. 4. Robustify the squared
    # distances at 8 native pixels to limit the influence of mislabelled joints.
    losses = []
    for lag in LAGS:
        d2, _ = sampson(F, pa[t, j], pb[t - lag, j])
        losses.append(np.mean(np.where(d2 <= 64, d2, 16 * np.sqrt(d2) - 64)))
    estimates["sampson"] = peak(-np.array(losses))
    return estimates
