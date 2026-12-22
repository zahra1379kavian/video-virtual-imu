"""A fixed-gain version of QuaMo equations 4–5 for one virtual IMU.

Input and output use the study's wxyz sensor-to-world convention. The state
update is left-multiplicative, so its angular velocity is in world axes.
Only the final gyroscope samples are expressed in sensor axes.
"""

import math

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

# Optional acceleration for replays. The same implementation runs with SciPy alone.
try:
    from numba import njit
except ImportError:

    def njit(func):
        return func


@njit
def _advance(target, dt, omega, enhancement, kp, kd, ka):
    """Update the world angular rate, then apply exp(dt * omega) on the left."""
    q = target.copy()
    rates = np.empty((len(q) - 1, 3))
    rates[0] = omega
    # The first two observations initialize pose and rate instead of InitNet.
    for i in range(2, len(q)):
        w, x, y, z = q[i - 1]
        a, b, c, d = target[i]
        # Vector part of target * conjugate(state), choosing the short arc.
        sign = 1.0 if a * w + b * x + c * y + d * z >= 0 else -1.0
        error = (
            w * b - a * x - c * z + d * y,
            w * c - a * y - d * x + b * z,
            w * d - a * z - b * y + c * x,
        )
        h = dt[i - 1]
        for j in range(3):
            rate = rates[i - 2, j]
            accel = kp * sign * error[j] - kd * rate + ka * enhancement[i - 2, j]
            rates[i - 1, j] = rate + h * accel

        u, v, r = rates[i - 1]
        speed = math.sqrt(u * u + v * v + r * r)
        half = 0.5 * h * speed
        if half >= math.pi / 2:
            raise ValueError("Controller step exceeds the unambiguous rotation range")
        scale = math.sin(half) / speed if speed else 0.5 * h
        a, b, c, d = math.cos(half), scale * u, scale * v, scale * r
        q[i, 0] = a * w - b * x - c * y - d * z
        q[i, 1] = a * x + b * w + c * z - d * y
        q[i, 2] = a * y + c * w + d * x - b * z
        q[i, 3] = a * z + d * w + b * y - c * x
    return q, rates


def _pass(q, dt, frequency, alpha):
    """Track the incoming target at its timestamp. No shift fitted to the IMU."""
    state = Rotation.from_quat(q, scalar_first=True)
    increments = state[1:] * state[:-1].inv()
    initial = increments[0].as_rotvec() / dt[0]
    # The differences in Eq. 5 are unscaled differences of quaternion vectors.
    enhancement = np.diff(increments.as_quat(canonical=True)[:, :3], axis=0)
    # vec(error) ~ angle/2. Set the small-angle natural frequency in Hz,
    # damping ratio 1/sqrt(2), and an explicit enhancement-to-P gain ratio.
    wn = 2 * np.pi * frequency
    kp = 2 * wn**2
    kd = np.sqrt(2) * wn
    # Stability of semi-implicit Euler for the linearized, unforced update.
    if (wn * dt.max()) ** 2 + 2 * kd * dt.max() >= 4:
        raise ValueError("Gain too high for the sample interval")
    return _advance(q, dt, initial, enhancement, kp, kd, alpha * kp)


def _samples(intervals):
    return np.vstack(
        (intervals[0], (intervals[1:] + intervals[:-1]) / 2, intervals[-1])
    )


def estimate(t, wxyz, frequency, *, alpha=0.0, backward=False, lowpass=False):
    """Return a SciPy Rotation and centered sensor rates (rad/s).

    frequency sets the PD natural frequency or the comparison filter cutoff.
    backward adds an offline reverse pass. lowpass instead applies a zero-phase
    order-two Butterworth to sign-continuous quaternions and normalizes them.
    """
    t, q = np.asarray(t, float), np.asarray(wxyz, float)
    if t.ndim != 1 or len(t) < 3 or q.shape != (len(t), 4):
        raise ValueError(
            "Expected at least three timestamps and an N x 4 quaternion array"
        )
    dt = np.diff(t)
    if (
        not np.isfinite(dt).all()
        or dt.min() <= 0
        or not np.allclose(dt, dt.mean(), rtol=0.01, atol=1e-7)
    ):
        raise ValueError("Use a contiguous, uniformly sampled interval")
    if not np.isfinite(q).all() or not 0 < frequency < 0.5 / dt.max():
        raise ValueError("Check orientation and frequency")
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("Expected a nonnegative enhancement ratio")
    q = Rotation.from_quat(q, scalar_first=True).as_quat(scalar_first=True)
    flips = np.sum(q[1:] * q[:-1], axis=1) < 0
    q[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
    if lowpass:
        if backward or alpha:
            raise ValueError("The Butterworth control already runs in both directions")
        sos = butter(2, frequency, fs=1 / dt.mean(), output="sos")
        filtered = sosfiltfilt(sos, q, axis=0)
        rot = Rotation.from_quat(filtered, scalar_first=True)
        rates = (rot[:-1].inv() * rot[1:]).as_rotvec() / dt[:, None]
        return rot, _samples(rates)
    q, rates = _pass(q, dt, frequency, alpha)
    if backward:
        q, rates = _pass(q[::-1].copy(), dt[::-1].copy(), frequency, alpha)
        q, rates = q[::-1], -rates[::-1]
    rot = Rotation.from_quat(q, scalar_first=True)
    # A constant interval rotation leaves its own axis unchanged, so the
    # sensor rate is the same at either end of that interval.
    return rot, _samples(rot[:-1].inv().apply(rates))
