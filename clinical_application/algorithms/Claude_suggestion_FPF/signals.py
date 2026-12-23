"""Turn one recording into the input the published UniMTS encoder expects.

One recording belongs to one participant, one task and one source (worn sensors or
camera-derived signals). Nothing here reads fall labels.
"""

from pathlib import Path

import h5py
import numpy as np
from scipy.signal import resample_poly


# Joint numbers of the UniMTS skeleton graph (joint_assignment.png of the release).
SMPL_TO_UNIMTS = {'PELVIS': 0, 'L_HIP': 1, 'L_KNEE': 2, 'L_ANKLE': 3, 'L_FOOT': 4, 'R_HIP': 5, 'R_KNEE': 6, 'R_ANKLE': 7, 'R_FOOT': 8, 'SPINE1': 9, 'SPINE2': 10, 'SPINE3': 11, 'NECK': 12, 'HEAD': 13, 'L_COLLAR': 14, 'L_SHOULDER': 15, 'L_ELBOW': 16, 'L_WRIST': 17, 'R_COLLAR': 18, 'R_SHOULDER': 19, 'R_ELBOW': 20, 'R_WRIST': 21}
# Sensor site -> joint, by the rule of the UniMTS paper: the nearest joint of the body model.
# Distances were measured on the rest pose of the body model (see PROTOCOL.md). Shank and hand
# sensors are left out on purpose: their nearest joint (ankle, wrist) already holds the foot and
# wrist sensor, and one joint takes one signal.
SITE_TO_SMPL = {'Lumbar': 'SPINE1', 'Sternum': 'SPINE3', 'Forehead': 'HEAD', 'Left Upper Leg': 'L_HIP', 'Right Upper Leg': 'R_HIP', 'Left Foot': 'L_ANKLE', 'Right Foot': 'R_ANKLE', 'Left Upper Arm': 'L_SHOULDER', 'Right Upper Arm': 'R_SHOULDER', 'Left Wrist': 'L_WRIST', 'Right Wrist': 'R_WRIST'}
SITE_TO_JOINT = {site: SMPL_TO_UNIMTS[joint] for site, joint in SITE_TO_SMPL.items()}
# UniMTS was pre-trained with one to five sensors present at a time, so a model input holds at most five.
MAXIMUM_SITES = 5
CORE = ['Lumbar', 'Sternum', 'Left Foot', 'Right Foot']
LUMBAR_ONLY = ['Lumbar']

# task name used in the classification tables -> (task, condition) written in the recordings
TASKS = {'walking': ('walk', '6min'), 'turn_360': ('turn_360', '1x'), 'sit_to_stand': ('sit_to_stand', '5x'), 'tug': ('tug', '3m_walkway'), 'sway_eyes_open': ('sway', 'eyes_open'), 'sway_eyes_closed': ('sway', 'eyes_closed')}

JOINTS = 22
MODEL_HZ = 20
WINDOW = 200          # 10 s, the length the encoder was trained and released for
MINIMUM = 60          # a recording piece shorter than 3 s is not used
NATIVE_HZ = 128
GAP_FACTOR = 1.5

assert len(set(SITE_TO_JOINT.values())) == len(SITE_TO_JOINT)


def valid_blocks(times, valid, gap_factor=GAP_FACTOR):
    """Start and stop of every run of valid samples without a time gap."""
    times, valid = np.asarray(times, dtype=float), np.asarray(valid, dtype=bool)
    if len(times) != len(valid) or len(times) < 2:
        return []
    step = np.median(np.diff(times))
    breaks = np.flatnonzero((valid[1:] != valid[:-1]) | (np.diff(times) > gap_factor * step)) + 1
    edges = np.r_[0, breaks, len(times)]
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if valid[a]]


def to_model_rate(block, native_hz=NATIVE_HZ):
    """Anti-aliased resampling of one continuous block to 20 Hz."""
    if abs(native_hz - round(native_hz)) > .05:
        raise ValueError(f'Unexpected sampling rate {native_hz}.')
    native = int(round(native_hz))
    divisor = np.gcd(MODEL_HZ, native)
    # padtype='line': the default pads with zeros, which bends the first and last samples of a
    # signal that carries gravity (about 9.8 m/s^2) by several m/s^2.
    return resample_poly(block, MODEL_HZ // divisor, native // divisor, axis=0, padtype='line')


def cut_windows(block):
    """10 s windows that together cover the whole piece.

    Windows start every 10 s. If a tail is left, one more window is taken from the last 10 s, so
    nothing is dropped. Only a piece shorter than 10 s is repeated to 10 s (the UniMTS release rule).
    """
    count = len(block)
    if count < MINIMUM:
        return []
    if count < WINDOW:
        pad = [(0, WINDOW - count)] + [(0, 0)] * (block.ndim - 1)
        return [np.pad(block, pad, mode='wrap')]
    pieces = [block[start:start + WINDOW] for start in range(0, count - WINDOW + 1, WINDOW)]
    if count % WINDOW:
        pieces.append(block[count - WINDOW:])
    return pieces


def recording_windows(times, acceleration, valid, sites, native_hz):
    """Windows of shape (3, 200, 22, 1) from acceleration[site] arrays of shape (samples, 3)."""
    unknown = [site for site in sites if site not in SITE_TO_JOINT]
    if unknown:
        raise KeyError(f'No joint for {unknown}.')
    if len(sites) > MAXIMUM_SITES:
        raise ValueError(f'The encoder was pre-trained with at most {MAXIMUM_SITES} sensors at a time.')
    stacked = np.stack([acceleration[site] for site in sites], axis=1)  # samples, sites, 3
    usable = np.asarray(valid, dtype=bool) & np.isfinite(stacked).all(axis=(1, 2))
    windows, seconds = [], 0.
    for start, stop in valid_blocks(times, usable):
        block = to_model_rate(stacked[start:stop], native_hz)
        for piece in cut_windows(block):
            frame = np.zeros((WINDOW, JOINTS, 3), dtype=np.float32)
            for index, site in enumerate(sites):
                frame[:, SITE_TO_JOINT[site]] = piece[:, index]
            windows.append(frame.transpose(2, 0, 1)[..., None])
        seconds += (stop - start) / native_hz
    if not windows:
        return np.empty((0, 3, WINDOW, JOINTS, 1), dtype=np.float32), seconds
    return np.stack(windows), seconds


def read_worn(path, sites):
    """Clean worn-sensor recording: body-frame acceleration in m/s^2, gravity included."""
    with h5py.File(path) as source:
        times = source['t'][:]
        valid = source['valid'][:].astype(bool) if 'valid' in source else np.ones(len(times), dtype=bool)
        positions = {str(group.attrs['position']): name for name, group in source['Sensors'].items()}
        acceleration = {}
        for site in sites:
            group = source['Sensors'][positions[site]]
            if not bool(group.attrs['frame_ok']):
                raise ValueError(f'{path}: {site} has no valid body frame.')
            acceleration[site] = group['Accelerometer'][:]
            if 'valid' in group:
                valid &= group['valid'][:].astype(bool)
        identity = dict(subject=str(source.attrs['subject']), task=str(source.attrs['task']), condition=str(source.attrs['condition']), status=str(source.attrs['status']), native_hz=float(source.attrs['fs_hz']))
    return times, acceleration, valid, identity
