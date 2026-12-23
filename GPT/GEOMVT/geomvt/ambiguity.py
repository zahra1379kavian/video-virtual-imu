"""Bounds on planar mean frequency given simultaneous bounds on bin powers.

The example uses ideal sinusoidal sway. It makes no claim about the precision
of any actual camera or the distribution of trajectories in the study.
"""

import numpy as np


def mean_frequency_range(hz, lower, upper):
    """Exact extrema over a nonnegative power box with positive minimum total."""
    f, lo, hi = (np.asarray(x, float) for x in (hz, lower, upper))
    if not (
        f.ndim == 1
        and f.shape == lo.shape == hi.shape
        and np.isfinite([f, lo, hi]).all()
        and np.all(f >= 0)
        and np.all(hi >= lo)
        and np.all(lo >= 0)
        and lo.sum() > 0
    ):
        raise ValueError(
            "Need finite bin frequencies and ordered power bounds with positive minimum total."
        )

    # At the maximum, bins above the optimal mean take upper power,
    # and bins below it take lower power. The minimum reverses this.
    def endpoint(maximize):
        a, b = f.min(), f.max()
        for _ in range(64):
            t = (a + b) / 2
            power = np.where((f > t) == maximize, hi, lo)
            if (f - t) @ power > 0:
                a = t
            else:
                b = t
        return (a + b) / 2

    return endpoint(False), endpoint(True)


if __name__ == "__main__":
    f = np.array([0.25, 1.5])
    # One-metre rigid pivot, single axis, sinusoidal peak displacements in mm.
    response = 9.80665 + (2 * np.pi * f) ** 2
    baseline = np.array([5.0, 0.0])
    fast = 0.2
    slow = np.sqrt(baseline[0] ** 2 - (fast * response[1] / response[0]) ** 2)
    alternative = np.array([slow, fast])

    def power(mm):
        return (response * mm * 1e-3) ** 2 / 2

    a, b = power(baseline), power(alternative)
    np.testing.assert_allclose(a.sum(), b.sum(), rtol=1e-12)
    bounds = mean_frequency_range(f, np.minimum(a, b), np.maximum(a, b))
    np.testing.assert_allclose(bounds, [f @ a / a.sum(), f @ b / b.sum()])
    print("Peak displacements in mm", baseline, alternative)
    print("Same force RMS (m/s²)", np.sqrt(a.sum()))
    print("Mean frequencies (Hz)", bounds)
    print(
        "Maximum absolute displacement difference bounded by (mm)",
        abs(baseline - alternative).sum(),
    )
