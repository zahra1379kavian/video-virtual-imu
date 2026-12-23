"""Tracked sway in forward, left, up axes. SI units, scalar-first quaternions."""

import itertools

import numpy as np
from scipy.fft import dct, dst, idst
from scipy.spatial.transform import Rotation

G = 9.80665
UP = np.array([0.0, 0.0, G])
EDGES = np.array([0.1, 0.5, 1.0, 1.5, 2.0])
CENTERS = (EDGES[1:] + EDGES[:-1]) / 2
ACC, GYRO = "Accelerometer", "Gyroscope"


def trajectory(xy, dt, gains=1.0):
    """One continuous sine series for displacement, velocity and acceleration.

    Remove the endpoint line for odd reflection. Derivatives are analytic
    on the uniform grid. Interpolate to and from it for uneven clock ticks.
    """
    xy = np.asarray(xy, dtype=float)
    n = len(xy)
    dt = np.asarray(dt, dtype=float)
    if (
        xy.shape != (n, 2)
        or n < 4
        or dt.shape != (n - 1,)
        or not np.isfinite(xy).all()
        or not np.isfinite(dt).all()
        or min(dt) <= 0
    ):
        raise ValueError("Expected finite horizontal metres and positive clock steps")
    t = np.r_[0.0, np.cumsum(dt)]
    grid = np.linspace(0, t[-1], n)
    uneven = not np.allclose(t, grid, atol=1e-9, rtol=0)

    def interp(to, source, values):
        return np.column_stack([np.interp(to, source, col) for col in values.T])

    if uneven:
        xy = interp(grid, t, xy)
    gains = np.broadcast_to(gains, (2, len(CENTERS)))
    if not np.isfinite(gains).all() or (gains < 0).any():
        raise ValueError("Gains must be finite and nonnegative")
    f = np.arange(1, n - 1) / (2 * grid[-1])
    taper = np.clip((f - CENTERS[-1]) / (EDGES[-1] - CENTERS[-1]), 0, 1)
    weights = np.column_stack([np.interp(f, CENTERS, g) for g in gains])
    weights *= (0.5 + 0.5 * np.cos(np.pi * taper))[:, None]
    line = np.linspace(xy[0], xy[-1], n)
    coef = dst((xy - line)[1:-1], type=1, axis=0) * weights
    w = (2 * np.pi * f)[:, None]
    position = line * gains[:, 0]
    position[1:-1] += idst(coef, type=1, axis=0)
    # Type I cosine series with zero DC and Nyquist coefficients.
    velocity = dct(np.pad(coef * w, ((1, 1), (0, 0))), type=1, axis=0) / (2 * (n - 1))
    velocity += (xy[-1] - xy[0]) * gains[:, 0] / grid[-1]
    acceleration = np.zeros_like(position)
    acceleration[1:-1] = idst(-coef * w**2, type=1, axis=0)
    outputs = position, velocity, acceleration
    return tuple(interp(t, grid, v) for v in outputs) if uneven else outputs


def readings(rot, force, gyro):
    yaw, pitch, roll = rot.as_euler("ZYX", degrees=True).T
    tilt = np.degrees(np.arccos(np.clip(rot.as_matrix()[:, 2, 2], -1, 1)))
    angles = np.column_stack([pitch, -roll, np.degrees(np.unwrap(np.radians(yaw - yaw[0]))), tilt])
    return {ACC: force, GYRO: gyro, "Orientation": rot.as_quat()[:, [3, 0, 1, 2]], "Angles": angles}


def neutral(base):
    return Rotation.from_quat(base["Orientation"][:, [1, 2, 3, 0]]).mean()


def tilt_only(base, xy, height, dt, gain, corrected=False):
    """Reproduce the pre-d09d527 rotation, optionally reversing only its sign."""
    a = (-1 if corrected else 1) * gain * xy / height
    rot = neutral(base) * Rotation.from_rotvec(np.c_[a[:, 1], -a[:, 0], np.zeros(len(a))])
    rate = (rot[:-1].inv() * rot[1:]).as_rotvec() / dt[:, None]
    gyro = np.vstack([rate[0], (rate[:-1] + rate[1:]) / 2, rate[-1]])
    return readings(rot, rot.inv().apply(UP), gyro)


def reconstruct(base, xy, height, dt, gains=1.0, *, translation=True):
    """Exact rigid lever from horizontal metres, with one static mount.

    The shortest rotation carrying up to u = (x, y, z)/height has quaternion
    (1 + u_z, up cross u) normalized. Its time derivative gives world
    angular velocity 2 vec(q_dot * q_conjugate), expressed below in closed form.
    """
    p, v, a = trajectory(xy, dt, gains)
    z2 = height**2 - (p**2).sum(1)
    if not np.isfinite(height) or height <= 0 or (z2 <= 0).any():
        raise ValueError("Horizontal motion exceeds the positive lever height")
    z = np.sqrt(z2)
    dz = -(p * v).sum(1) / z
    ddz = -((v * v + p * a).sum(1) + dz**2) / z
    cross = np.c_[-p[:, 1], p[:, 0], np.zeros(len(p))]
    dcross = np.c_[-v[:, 1], v[:, 0], np.zeros(len(p))]
    lean = Rotation.from_quat(np.c_[cross, height + z])
    omega = (
        dcross + (np.cross(cross, dcross) - cross * dz[:, None]) / (height + z)[:, None]
    ) / height
    mount = neutral(base)
    forward = mount.apply([1.0, 0.0, 0.0])
    heading = Rotation.from_euler("z", np.arctan2(forward[1], forward[0]))
    local = lean * heading.inv() * mount
    # The gravity-only control keeps the orientation and gyro identical.
    force = local.inv().apply(np.c_[a, ddz] + UP if translation else UP)
    return readings(heading * local, force, local.inv().apply(omega))


def band_stats(predicted, worn, fs):
    """Return band, horizontal motion axis, channel, RMS ratio and signed r."""
    n = len(worn[ACC])
    hz = np.fft.rfftfreq(n, 1 / fs)
    for signal in (ACC, GYRO):
        # AP displacement produces rotation about left, ML about forward.
        axes = [0, 1] if signal == ACC else [1, 0]
        waves = np.stack([a[signal][:, axes] for a in (predicted, worn)], axis=1)
        waves = (waves - waves.mean(0)) * np.hanning(n)[:, None, None]
        fft = np.fft.rfft(waves, axis=0) / n
        for band, (lo, hi) in enumerate(itertools.pairwise(EDGES)):
            bins = fft[(hz >= lo) & (hz < hi)]
            for axis in (0, 1):
                x, y = bins[:, :, axis].T
                p, t = np.linalg.norm(x), np.linalg.norm(y)
                if min(p, t) > 1e-9:
                    yield {
                        "band": band,
                        "axis": axis,
                        "signal": signal,
                        "ratio": t / p,
                        "r": np.clip(np.vdot(x, y).real / (p * t), -1, 1),
                    }


def joint_gains(stats):
    """Fit shared motion gains. A development participant gets one vote per band.

    Minimize equal parts squared waveform error and squared norm error,
    both divided by worn energy, over force and angular rate. Shrink the
    resulting gain toward unity by squared positive signed agreement.
    """
    if set(stats.cohort) != {"development"}:
        raise ValueError("Only development recordings may calibrate the model")
    keys = ["sensor", "axis", "band"]
    group = keys + ["subject", "clip_id"]
    q = 1 / stats.ratio
    pairs = stats.assign(num=q * (1 + stats.r) / 2, den=q**2).groupby(group)
    totals = pairs[["num", "den"]].sum()
    totals["gain"] = totals.num / totals.den
    totals["r"] = pairs.r.mean()
    paired = totals.loc[pairs.signal.nunique() == 2, ["gain", "r"]]
    people = paired.groupby(keys + ["subject"]).median()
    estimates = people.groupby(keys).median()
    estimates["people"] = people.groupby(keys).size()
    weight = estimates.r.clip(0, 1) ** 2
    estimates["joint"] = 1 + weight * (estimates.gain - 1)
    estimates.loc[estimates.people < 3, "joint"] = 1
    return estimates.reset_index()
