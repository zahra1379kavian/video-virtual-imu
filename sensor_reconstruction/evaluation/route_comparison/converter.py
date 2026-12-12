"""Phase 1, step 3: put a method's virtual IMU into the extractor's file layout.

Only the format changes here (PLAN.md section 2): the time base (cubic interpolation onto the
recorded 128 Hz timestamps, which adds no bandwidth) and the file layout (the frozen
`export_hdf5()` writer of R0). Units and the axis frame must already be the extractor's:
acceleration in m/s^2 including gravity (a sensor at rest reads +9.81 on its up axis), angular
rate in rad/s, both in the segment frame X forward, Y left, Z up, and orientation as wxyz
body-to-world quaternions.
"""
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import CubicSpline

from . import paths


def native_times(aligned, start, end):
    """The recorded IMU timestamps (video clock) inside [start, end]."""
    with h5py.File(aligned, 'r') as handle:
        times = handle['Native/timestamps'][:]
    return times[(times >= start - 1e-9) & (times <= end + 1e-9)]


def continuous_quaternions(q):
    """Flip signs so that neighbouring quaternions lie in the same hemisphere."""
    q = np.array(q, float)
    flips = np.sign(np.einsum('ij,ij->i', q[1:], q[:-1]))
    flips[flips == 0] = 1
    q[1:] *= np.cumprod(flips)[:, None]
    return q


def resample(method_times, values, target_times, quaternion=False):
    """Cubic interpolation from the method's own time stamps to the recorded time stamps."""
    method_times, values = np.asarray(method_times, float), np.asarray(values, float)
    if len(method_times) == len(target_times) and np.array_equal(method_times, target_times):
        return values.copy()                      # already on the recorded time base: nothing to interpolate
    if target_times[0] < method_times[0] - 1e-6 or target_times[-1] > method_times[-1] + 1e-6:
        raise ValueError('Target time stamps lie outside the method output; nothing is extrapolated')
    if quaternion:
        values = continuous_quaternions(values)
    out = CubicSpline(method_times, values, axis=0)(np.clip(target_times, method_times[0], method_times[-1]))
    if quaternion:
        out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def to_native(method_times, sensors, target_times):
    """Resample every sensor of one unit. `sensors`: id -> dict(acceleration, gyroscope, orientation)."""
    missing = set(paths.SENSOR_SITES) - set(sensors)
    if missing:
        raise ValueError(f'Method output lacks sensors {sorted(missing)}')
    out = {}
    for sid in paths.SENSOR_SITES:
        values = sensors[sid]
        out[sid] = dict(acceleration=resample(method_times, values['acceleration'], target_times),
                        gyroscope=resample(method_times, values['gyroscope'], target_times),
                        orientation=resample(method_times, values['orientation'], target_times, quaternion=True))
        for name, array in out[sid].items():
            if not np.isfinite(array).all():
                raise ValueError(f'Nonfinite {name} for sensor {sid}')
    return out


def export_unit(folder, base_clip, times, sensors, provenance, edge_guard=0.0, extra=None):
    """Write one unit (whole clip, A piece or B window) as `clip.json` + `simulation/simulated_imu.h5`.

    `base_clip` is R0's clip.json for the same clip; the recorded file and its hash are taken from it,
    so the frozen comparison checks the same recorded source as R0 did.
    """
    paths.use_frozen_project()
    from sensor_reconstruction.virtual_imu import export_hdf5

    folder = Path(folder)
    (folder / 'simulation').mkdir(parents=True, exist_ok=False)
    clip = dict(base_clip)
    clip.update(model_interval_s=[float(times[0]), float(times[-1])], route=provenance.get('route'),
                route_unit=provenance.get('unit'), r0_clip=base_clip.get('input'), **(extra or {}))
    paths.write_json(folder / 'clip.json', clip)
    export_hdf5(folder / 'simulation/simulated_imu.h5', np.asarray(times, float), sensors, clip['aligned'], provenance, edge_guard)
    paths.write_json(folder / 'simulation/provenance.json', provenance)
    return folder


def read_exported(path):
    """Read a `simulated_imu.h5` back as (times, sensors) in the converter's own input format."""
    with h5py.File(path, 'r') as handle:
        times = handle['Native/timestamps'][:]
        sensors = {sid: dict(acceleration=group['Accelerometer'][:], gyroscope=group['Gyroscope'][:], orientation=group['Orientation'][:])
                   for sid, group in handle['Native/Sensors'].items()}
        provenance = json.loads(handle.attrs['simulation_provenance'])
    return times, sensors, provenance
