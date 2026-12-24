"""Re-simulate the 15 virtual IMUs from the raw 30 frame/s body motion stored in the cache.

The study's simulation (sensor_reconstruction/baselines/gvhmr_wimusim/pipeline/virtual_imu.py) low-passes the
body translation and joint quaternions at 6 Hz (order 4, zero phase) on the 30 Hz timeline, splines them to the
worn sensor's 128 Hz samples and lets WIMUSim differentiate. This module repeats those steps with numpy so that
the cut-off, the differentiation scheme and the root translation can be changed one at a time. Nothing is fitted.

`simulate(clip)` with the defaults reproduces the cached `body_*` arrays (checked in experiments/12_frequency/a_resim_check.py).
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation, RotationSpline

WORLD_FROM_SMPL = np.array([[0., 0, 1], [1., 0, 0], [0., 1, 0]])
G = np.array([0.0, 0.0, -9.80665])
# site id -> (joint, endpoint, fraction, offset) exactly as in the study's placements()
SENSORS = {'6306': (1, 4, .5, [0, 0, .04]), '6307': (2, 5, .5, [0, 0, .04]), '6360': (3, 3, 0, [0, 0, -.08]),
           '7445': (21, 19, -.2, [0, 0, .02]), '7449': (20, 18, -.2, [0, 0, .02]), '7450': (4, 7, .65, [0, 0, .035]),
           '7452': (8, 11, .5, [0, .02, 0]), '7457': (16, 18, .5, [0, 0, .025]), '7461': (17, 19, .5, [0, 0, .025]),
           '7464': (5, 8, .65, [0, 0, .035]), '7467': (19, 21, .9, [0, 0, .02]), '7468': (18, 20, .9, [0, 0, .02]),
           '7469': (7, 10, .5, [0, .02, 0]), '7490': (9, 9, 0, [0, 0, .10]), '7507': (15, 15, 0, [0, .08, .08])}
LEFT = {'7449', '7457', '7468', '7469', '6306', '7450'}
SITES = ["6360", "7490", "7507", "6306", "6307", "7450", "7464", "7469", "7452",
         "7457", "7461", "7468", "7467", "7449", "7445"]


def placement(site, rest):
    joint, endpoint, fraction, offset = SENSORS[site]
    position = fraction * (rest[endpoint] - rest[joint]) + np.array(offset, float)
    matrix = WORLD_FROM_SMPL.T.copy()
    if joint >= 16:
        up = np.array([-1., 0, 0]) if site in LEFT else np.array([1., 0, 0])
        forward = np.array([0., 0, 1])
        matrix = np.column_stack([forward, np.cross(up, forward), up])
    return joint, position, Rotation.from_matrix(matrix)


def grid(clip, fs):
    """128 Hz sample times covering the motion, phase-locked to the clip's own samples; and the clip's slice in it."""
    t0, times = clip["video_t"][0], clip["mot_times"]
    before = int(np.floor((t0 - times[0]) * fs + 1e-6))
    after = int(np.floor((times[-1] - clip["video_t"][-1]) * fs + 1e-6))
    n = len(clip["video_t"])
    target = t0 + np.arange(-before, n + after) / fs
    return target, slice(before, before + n)


def lowpass(x, cutoff, fs_in, order=4):
    if cutoff is None:
        return x
    return sosfiltfilt(butter(order, cutoff, fs=fs_in, output="sos"), x, axis=0)


def kinematics(clip, cutoff=6.0, translation=None, cutoff_rot="same", order=4, native=False):
    """Sensor positions (15, T, 3) and orientations (list of Rotation) on the clip's 128 Hz samples.

    translation: optional replacement for the root translation, (frames, 3) on mot_times, SMPL axes.
    Also returns the spline objects' analytic acceleration for the root (world axes) for differentiation variants.
    """
    fs = float(clip["fs"])
    times, rest, parents = clip["mot_times"], clip["mot_rest"], clip["mot_parents"]
    fs_in = 1.0 / np.median(np.diff(times))
    target, cut = grid(clip, fs)
    if native:                                   # stay on the 30 Hz frames (for differentiation variants)
        target, cut, fs = times, slice(0, len(times)), fs_in
    trans = clip["mot_translation"] if translation is None else translation
    trans = lowpass(np.asarray(trans, float), cutoff, fs_in, order)
    root = CubicSpline(times, trans, axis=0)(target)
    cr = cutoff if cutoff_rot == "same" else cutoff_rot
    glob = []
    for j in range(22):
        q = Rotation.from_rotvec(clip["mot_rotations"][:, j]).as_quat()
        flip = np.cumprod(np.where(np.einsum("ij,ij->i", q[1:], q[:-1]) < 0, -1.0, 1.0))
        q[1:] *= flip[:, None]
        if cr is not None:
            q = lowpass(q, cr, fs_in, order)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
        local = RotationSpline(times, Rotation.from_quat(q))(target)
        if j == 0:
            local = Rotation.from_matrix(WORLD_FROM_SMPL) * local
        glob.append(local if parents[j] < 0 else glob[parents[j]] * local)
    joints = [(root + rest[0]) @ WORLD_FROM_SMPL.T]
    for j in range(1, 22):
        joints.append(joints[parents[j]] + glob[parents[j]].apply(rest[j] - rest[parents[j]]))
    pos, ori = [], []
    for site in SITES:
        joint, offset, mount = placement(site, rest)
        pos.append(joints[joint] + glob[joint].apply(offset))
        ori.append(glob[joint] * mount)
    return dict(target=target, cut=cut, pos=np.array(pos), ori=ori, joints=np.array(joints), glob=glob, fs=fs)


def second_difference(p, fs):
    a = np.empty_like(p)
    a[:, 1:-1] = (p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]) * fs * fs
    a[:, 0], a[:, -1] = a[:, 1], a[:, -2]
    return a


def gyro(rot, fs):
    """Angular velocity in the sensor frame from consecutive orientations (central difference)."""
    step = (rot[:-2].inv() * rot[2:]).as_rotvec() * fs / 2
    return np.concatenate([step[:1], step, step[-1:]])


def readings(kin):
    """Accelerometer (specific force) and gyroscope in each sensor's frame, cut to the clip's samples."""
    fs, cut = kin["fs"], kin["cut"]
    lin = second_difference(kin["pos"], fs)
    acc = np.stack([kin["ori"][s].inv().apply(lin[s] - G) for s in range(15)])
    gyr = np.stack([gyro(kin["ori"][s], fs) for s in range(15)])
    quat = np.stack([kin["ori"][s].as_quat()[:, [3, 0, 1, 2]] for s in range(15)])
    return dict(acc=acc[:, cut], gyr=gyr[:, cut], quat=quat[:, cut], pos=kin["pos"][:, cut], lin_world=lin[:, cut])


def simulate(clip, cutoff=6.0, translation=None, cutoff_rot="same", order=4):
    return readings(kinematics(clip, cutoff, translation, cutoff_rot, order))


def has_motion(clip):
    return "mot_times" in clip and len(clip["mot_times"]) >= 32
