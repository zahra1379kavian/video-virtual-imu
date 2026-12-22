"""Geometry experiments on cached 2D observations. No network or IMU inputs."""

from itertools import combinations

import numpy as np


def fundamental(ka, kb, a_to_b):
    """Pixel convention b.T @ F @ a = 0, given the direct rig edge a -> b."""
    x, y, z = a_to_b[:3, 3]
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    essential = cross @ a_to_b[:3, :3]
    matrix = np.linalg.inv(kb).T @ essential @ np.linalg.inv(ka)
    norm = np.linalg.norm(matrix)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Missing or degenerate camera baseline")
    return matrix / norm


def sampson(matrix, a, b):
    """GeoMVT Eq. 6 in squared pixels, plus the joint unit normal in [a,b] order."""
    a, b = (np.concatenate([p, np.ones_like(p[..., :1])], axis=-1) for p in (a, b))
    line_b, line_a = a @ matrix.T, b @ matrix
    gradient = np.concatenate([line_a[..., :2], line_b[..., :2]], axis=-1)
    norm = np.linalg.norm(gradient, axis=-1)
    norm = np.where(norm > 1e-14, norm, np.nan)
    signed = np.sum(line_b * b, axis=-1) / norm
    return signed**2, gradient / norm[..., None]


def correct_motion(pixels, valid, pairs, *, guided):
    """Remove the component incompatible with a shared *change* in position.

    Linearize at the pelvis. The static residual is never added to the motion.
    For a camera in several pairs average their corrections, applied simultaneously.
    """
    delta = np.zeros_like(pixels, dtype=float)
    count = np.zeros(valid.shape, dtype=int)
    for i, j, normal, trust in pairs:
        keep = valid[i] & valid[j]
        both = np.column_stack([pixels[i, keep], pixels[j, keep]])
        correction = (both @ normal)[:, None] * normal
        if guided:
            correction *= trust
        for k, part in zip((i, j), np.hsplit(correction, 2)):
            delta[k, keep] += part
            count[k, keep] += 1
    return pixels - delta / np.maximum(count[..., None], 1)


def planar_support(pixels, valid, axes, sigma=1.0):
    """Average peer agreement on a common planar displacement in pixel space.

    This is a planar analogue of Eq. 2. There is no fundamental matrix here.
    Average over time to avoid modulating a sub-Hz waveform at each sample.
    """
    if sigma <= 0:
        raise ValueError("Expected a positive pixel scale")
    votes = np.zeros(len(axes))
    counts = np.zeros(len(axes))
    for i, j in combinations(range(len(axes)), 2):
        keep = valid[i] & valid[j]
        if not keep.any():
            continue
        # Two views, four scalar pixel observations, two unknowns (forward, left).
        projection = np.vstack([axes[i], axes[j]])
        both = np.column_stack([pixels[i, keep], pixels[j, keep]])
        fit = np.linalg.lstsq(projection, both.T, rcond=None)[0]
        err2 = np.sum((both - (projection @ fit).T) ** 2, axis=1)
        votes[[i, j]] += np.exp(-err2 / sigma**2).mean()
        counts[[i, j]] += 1
    # Without peers, keep the original weight. A single pair is symmetric.
    support = np.divide(votes, counts, out=np.ones_like(votes), where=counts > 0)
    return np.maximum(support, 1e-8)


def combine(pixels, valid, axes, weights, *, joint):
    """Fuse C x T x 2 observations. Preserve the study's zero outside support."""
    active = valid * weights[:, None]
    observed = np.where(valid[..., None], pixels, 0.0)
    if not joint:
        paths = observed @ np.linalg.inv(axes).transpose(0, 2, 1)
        total = active.sum(axis=0)
        return (
            np.einsum("ct,ctk->tk", active, paths)
            / np.where(total > 0, total, 1.0)[:, None]
        )
    # The projection already carries the apparent size of the participant.
    # Keep the same scalar weight per view, but assign it by observed direction.
    active = active / np.sum(axes**2, axis=(1, 2))[:, None]
    lhs = np.einsum("ct,cji,cjk->tik", active, axes, axes)
    rhs = np.einsum("ct,cji,ctj->ti", active, axes, observed)
    keep = valid.any(axis=0)
    result = np.zeros_like(rhs)
    result[keep] = np.linalg.solve(lhs[keep], rhs[keep, :, None])[..., 0]
    return result
