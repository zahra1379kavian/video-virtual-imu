"""Temporal completion in the study's common forward/left displacement coordinates."""

from itertools import permutations

import numpy as np

LOCKED = [(p, p, p) for p in range(3)]
STAGGERED = list(permutations(range(3)))


def linear(t, knots, x):
    return np.column_stack([np.interp(t, knots, col) for col in x.T])


def curvature(t, path):
    """Centered second difference in metres/s² for a 10 Hz displacement track."""
    np.testing.assert_allclose(np.diff(t), 0.1, rtol=0, atol=1e-6)
    return np.diff(path, n=2, axis=0) / 0.1**2


def complete(grid, times, paths, method):
    """Correct the linear path only between real samples, using local curvature.

    For constant acceleration a, the error of the chord at t is exactly
    a*(t-left)*(t-right)/2 (true minus linear). Use a donor observed at t
    or the receiving camera's own curvature interpolated to the same t.
    """
    if method not in {"linear", "own", "cross"}:
        raise ValueError(method)
    result = []
    for i, (t, x) in enumerate(zip(times, paths)):
        y = linear(grid, t, x)
        if method != "linear":
            knots, offsets = [t], [np.zeros_like(x)]
            for j, (u, z) in enumerate(zip(times, paths)):
                if i == j:
                    continue
                keep = (u[1:-1] > t[1]) & (u[1:-1] < t[-2])
                query = u[1:-1][keep]
                idx = np.searchsorted(t, query)
                if method == "cross":
                    accel = curvature(u, z)[keep]
                else:
                    accel = linear(query, t[1:-1], curvature(t, x))
                factor = 0.5 * (query - t[idx - 1]) * (query - t[idx])
                knots.append(query)
                offsets.append(factor[:, None] * accel)
            knots = np.concatenate(knots)
            order = np.argsort(knots)
            y += linear(grid, knots[order], np.concatenate(offsets)[order])
        result.append(y)
    return np.array(result)
