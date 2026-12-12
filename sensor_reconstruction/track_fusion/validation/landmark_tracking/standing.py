"""Convert the enhancement study's camera-clocked torso tracks into lumbar motion."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

GRAVITY = 9.81
BODY_HEIGHT_M = 1.6  # Same nominal stature as the upstream pixel-to-mm conversion.


def ground_axes(xy, usable):
    """Image pixels per metre of forward and leftward motion, estimated for this view."""
    good = usable[:, [5, 6]].all(1) & np.isfinite(xy[:, [5, 6]]).all((1, 2))
    if not good.any():
        raise ValueError('No shoulder span for anatomical axes')
    leftward = np.median((xy[:, 5] - xy[:, 6])[good], axis=0)
    feet = []
    for toes, heel in [([17, 18], 19), ([20, 21], 22)]:
        joints = toes + [heel]
        good = usable[:, joints].all(1) & np.isfinite(xy[:, joints]).all((1, 2))
        if good.any():
            feet.append(np.median(xy[good][:, toes].mean(axis=1) - xy[good, heel], axis=0))
    if not feet:
        raise ValueError('No heel-to-toe direction for anatomical axes')
    forward = np.mean(feet, axis=0)
    axes = np.column_stack([forward / (.15 * BODY_HEIGHT_M), leftward / (.23 * BODY_HEIGHT_M)])
    if np.linalg.cond(axes) > 10:
        raise ValueError('Projected forward and left axes cannot be separated reliably')
    return axes


def filtered_track(times, values, grid, upper_hz):
    # Match the enhancement tracker QC before interpolating onto the uniform video grid.
    filled = []
    for x in values.T:
        good = np.isfinite(x)
        if good.mean() < .9:
            raise ValueError('Fewer than 90% valid observations')
        observed = times[good]
        gaps = np.diff(np.r_[times[0], observed, times[-1]])
        if gaps.max() > .12 + 1e-8:
            raise ValueError('Tracking gap exceeds 0.12 s')
        filled.append(np.interp(grid, observed, x[good]))
    sos = butter(4, [.1, upper_hz], btype='bandpass', fs=1 / (grid[1] - grid[0]), output='sos')
    values = np.column_stack(filled)
    return sosfiltfilt(sos, values - values.mean(0), axis=0)


def view_motion(tracks, receipt, motion, upper_hz, height):
    times = tracks['times']  # Already mapped to the reference camera by the saved clock offset.
    dt = np.diff(times)
    if not np.isfinite(times).all() or dt.min() <= 0 or dt.max() > .12 + 1e-8:
        raise ValueError('Invalid decoded frame timestamps')
    grid = np.linspace(times[0], times[-1], round((times[-1] - times[0]) / np.median(dt)) + 1)
    step = grid[1] - grid[0]
    axes = ground_axes(tracks['xy'], tracks['usable'])
    px = tracks['displacement_px']
    if motion in ('pelvis', 'both'):
        pelvis = filtered_track(times, px[:, 1], grid, upper_hz)
        pelvis = np.linalg.solve(axes, pelvis.T).T  # metres
    if motion in ('lean', 'both'):
        # Remove the static shoulder-pelvis offset from absolute keypoint positions by bandpassing.
        relative = filtered_track(times, px[:, 0] - px[:, 1], grid, upper_hz)
        body_px = receipt['body_height_px']
        if not body_px or not receipt['trunk_length_px']:
            raise ValueError('Image stature and trunk length are required for lean')
        trunk_m = BODY_HEIGHT_M * receipt['trunk_length_px'] / body_px
        lean = np.linalg.solve(axes, relative.T).T / trunk_m  # small-angle slope
    if motion == 'pelvis':
        lean = pelvis / height
    if motion == 'lean':
        pelvis = height * lean
    velocity = np.gradient(pelvis, step, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, step, axis=0, edge_order=2)
    return grid, np.column_stack([pelvis, lean, acceleration]), axes


def average_views(views, native_times):
    start, end = max(grid[0] for grid, _ in views), min(grid[-1] for grid, _ in views)
    selected = (native_times >= start) & (native_times <= end)
    times = native_times[selected]
    if len(times) < 3 or times[-1] - times[0] < 2.5:
        raise ValueError('Insufficient common camera coverage for standing features')
    samples = [np.column_stack([np.interp(times, grid, x) for x in values.T]) for grid, values in views]
    return selected, np.mean(samples, axis=0)


def pendulum(times, motion):
    lean, translation_acc = motion[:, 2:4], motion[:, 4:]
    zeros = np.zeros(len(times))
    rotation = Rotation.from_rotvec(np.column_stack([lean[:, 1], -lean[:, 0], zeros]))
    increments = (rotation[:-1].inv() * rotation[1:]).as_rotvec() / np.diff(times)[:, None]
    gyro = np.vstack([increments[0], .5 * (increments[:-1] + increments[1:]), increments[-1]])
    yaw, pitch, roll = rotation.as_euler('ZYX', degrees=True).T
    inclination = np.degrees(rotation.magnitude())
    angles = np.column_stack([pitch, -roll, np.degrees(np.unwrap(np.radians(yaw - yaw[0]))), inclination])
    acc = np.column_stack([translation_acc + GRAVITY * lean, zeros + GRAVITY])
    return dict(Accelerometer=acc, Gyroscope=gyro, Angles=angles, Orientation=rotation.as_quat()[:, [3, 0, 1, 2]])
