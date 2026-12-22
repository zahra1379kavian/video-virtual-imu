"""Continuous horizontal lumbar motion from a contiguous, fused standing track.

Trace Anything, Appendix B, motivates a cubic control-point representation.
Here observations are already metric. Fit them in seconds so that the second
derivative is in m/s². This module does not run the authors' network.
"""

import numpy as np
from scipy.interpolate import BSpline, make_smoothing_spline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation


def paper_position(t, xy):
    """Least-squares position diagnostic with the ten controls in Eq. 24."""
    u = (t - t[0]) / (t[-1] - t[0])
    knots = np.repeat([0, 1 / 3, 2 / 3, 1], [4, 3, 3, 4])
    basis = BSpline.design_matrix(u, knots, 3)
    controls = np.linalg.lstsq(basis.toarray(), xy, rcond=None)[0]
    # Triple interior knots only guarantee C0. Do not differentiate this fit.
    return basis @ controls


def trajectory(t, xy, cutoff_hz, *, finite_difference=False):
    """Return fitted displacement and acceleration on one continuous time grid.

    The natural cubic smoothing spline has simple interior knots (C2).
    Divide the data term by sample rate to approximate an integral in seconds.
    For a sinusoid away from boundaries the resulting amplitude response is
    approximately 1 / (1 + (f / cutoff_hz)**4). A forward-backward order-two
    Butterworth filter gives a comparable control for numerical differentiation.
    """
    t, xy = np.asarray(t, float), np.asarray(xy, float)
    if t.ndim != 1 or len(t) < 16 or xy.shape != (len(t), 2):
        raise ValueError("Expected at least 16 timestamps and an N by 2 track")
    if not (np.isfinite(t).all() and np.isfinite(xy).all()):
        raise ValueError("Fit only finite, contiguous observations")
    dt = np.diff(t)
    step = np.median(dt)
    if step <= 0 or not np.allclose(dt, step, rtol=0.01, atol=1e-7):
        raise ValueError("Expected a continuous, uniformly sampled IMU clock")
    fs = 1 / step
    if not 0 < cutoff_hz < fs / 2:
        raise ValueError("Cutoff must be positive and below Nyquist")
    if finite_difference:
        sos = butter(2, cutoff_hz, fs=fs, output="sos")
        position = sosfiltfilt(sos, xy, axis=0)
        velocity = np.gradient(position, t, axis=0)
        return position, np.gradient(velocity, t, axis=0)

    lam = fs / (2 * np.pi * cutoff_hz) ** 4
    seconds = t - t[0]
    curves = [make_smoothing_spline(seconds, x, lam=lam) for x in xy.T]
    position = np.column_stack([curve(seconds) for curve in curves])
    acceleration = np.column_stack([curve(seconds, nu=2) for curve in curves])
    return position, acceleration


def add_translation(tilt, reference_quat, acceleration):
    """Add horizontal acceleration in the sensor frame to gravity from tilt.

    The track is forward/left in the ground plane. Use the mean reference
    heading to orient those axes in world coordinates. As in standing_values,
    quaternions are stored scalar-first and map sensor to world.
    """
    reference = Rotation.from_quat(reference_quat, scalar_first=True).mean()
    forward = reference.apply([1, 0, 0])
    heading = Rotation.from_euler("z", np.arctan2(forward[1], forward[0]))
    world = heading.apply(np.column_stack((acceleration, np.zeros(len(acceleration)))))
    sensor = Rotation.from_quat(tilt["Orientation"], scalar_first=True)
    return tilt | {"Accelerometer": tilt["Accelerometer"] + sensor.inv().apply(world)}
