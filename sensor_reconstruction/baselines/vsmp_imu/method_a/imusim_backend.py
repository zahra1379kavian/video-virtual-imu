"""A8: generated motion -> virtual IMU with IMUSim (environment: envs/vsmp).

IMUSim itself does the physics: the 22-joint motion becomes a `SampledBodyModel`, IMUSim fits its
own splines (`SplinedBodyModel`, default settings), every sensor is an `IdealIMU` on an
`OffsetTrajectory` (attachment point + mounting rotation), and the readings are IMUSim's own
accelerometer and gyroscope models evaluated at the requested sample times. The build is the
Python 3 copy shipped with POSE2IMU-Framework (the paper names IMUSim but not a build).

Frames
    HY-Motion world      X left, Y up, Z forward          (metres)
    IMUSim world         X forward, Y right, Z down       (IMUSim's gravity points along +Z)
    sensor frame         X forward, Y left, Z up          (known convention = the extractor's frame)
The accelerometer reads acceleration minus gravity in the sensor frame, so a sensor at rest reads
+9.81 m/s^2 on its up axis. No noise and no bias are added here (route A-camera).
"""
import numpy as np
from scipy.spatial.transform import Rotation

from sensor_reconstruction.evaluation.route_comparison import sensor_layout

IMUSIM_FROM_HY = np.array([[0., 0, 1], [-1., 0, 0], [0., -1, 0]])      # forward = +Z_hy, right = -X_hy, down = -Y_hy
ZUP_FROM_IMUSIM = np.diag([1., -1, -1])                                 # extractor world: X forward, Y left, Z up


def quaternion_array(matrices):
    """Rotation matrices (N, 3, 3) -> IMUSim QuaternionArray (w, x, y, z), sign-continuous."""
    from imusim.maths.quaternions import QuaternionArray
    q = Rotation.from_matrix(matrices).as_quat()[:, [3, 0, 1, 2]]
    flips = np.sign(np.einsum('ij,ij->i', q[1:], q[:-1]))
    flips[flips == 0] = 1
    q[1:] *= np.cumprod(flips)[:, None]
    return QuaternionArray(q)


def build_model(world_positions, world_rotations, rest, parents, times):
    """IMUSim body model from world joint positions (L, 22, 3) and world joint rotations (L, 22, 3, 3) in HY axes."""
    from imusim.trajectories.rigid_body import SampledBodyModel, SampledJoint, SplinedBodyModel
    from imusim.utilities.time_series import TimeSeries
    times = np.asarray(times, float)
    rotations = np.einsum('ij,tkjl->tkil', IMUSIM_FROM_HY, world_rotations)       # joint-local axes stay SMPL axes
    root = SampledBodyModel(sensor_layout.JOINTS[0])
    root.positionKeyFrames = TimeSeries(times, (world_positions[:, 0] @ IMUSIM_FROM_HY.T).T)
    root.rotationKeyFrames = TimeSeries(times, quaternion_array(rotations[:, 0]))
    nodes = {0: root}
    for joint in range(1, 22):
        parent = int(parents[joint])
        node = SampledJoint(nodes[parent], sensor_layout.JOINTS[joint], offset=(rest[joint] - rest[parent]).reshape(3, 1))
        node.rotationKeyFrames = TimeSeries(times, quaternion_array(rotations[:, joint]))
        nodes[joint] = node
    return SplinedBodyModel(root)


def simulate(world_positions, world_rotations, rest, parents, motion_times, sample_times):
    """Ideal 15-sensor readings at `sample_times` (must lie inside IMUSim's valid range; see `valid_range`).

    Returns sensor id -> dict(acceleration (N,3) m/s^2 incl. gravity, gyroscope (N,3) rad/s,
    orientation (N,4) wxyz sensor-to-world with world Z up, position (N,3) m in the same world).
    """
    from imusim.maths.quaternions import Quaternion
    from imusim.platforms.imus import IdealIMU
    from imusim.simulation.base import Simulation
    from imusim.trajectories.offset import OffsetTrajectory
    model = build_model(world_positions, world_rotations, rest, parents, motion_times)
    start, end = model.startTime, model.endTime
    sample_times = np.asarray(sample_times, float)
    if sample_times[0] < start - 1e-9 or sample_times[-1] > end + 1e-9:
        raise ValueError(f'Sample times {sample_times[0]:.3f}..{sample_times[-1]:.3f} outside IMUSim valid range {start:.3f}..{end:.3f}')
    simulation = Simulation()
    simulation.time = start
    layout = sensor_layout.imusim_layout(rest)
    out = {}
    for sid, item in layout.items():
        joint = model.getJoint(sensor_layout.JOINTS[item['joint']])
        w, x, y, z = Rotation.from_matrix(item['mounting']).as_quat()[[3, 0, 1, 2]]
        trajectory = OffsetTrajectory(joint, item['offset'].reshape(3, 1), Quaternion(w, x, y, z))
        imu = IdealIMU(simulation, trajectory)
        acceleration = np.asarray(imu.accelerometer.trueValues(sample_times)).T
        gyroscope = np.asarray(imu.gyroscope.trueValues(sample_times)).T
        rotation = np.asarray(trajectory.rotation(sample_times).array)                    # (N, 4) w, x, y, z; sensor -> IMUSim world
        matrices = ZUP_FROM_IMUSIM @ Rotation.from_quat(rotation[:, [1, 2, 3, 0]]).as_matrix()
        orientation = Rotation.from_matrix(matrices).as_quat()[:, [3, 0, 1, 2]]
        position = np.asarray(trajectory.position(sample_times)).T @ ZUP_FROM_IMUSIM.T
        out[sid] = dict(acceleration=acceleration, gyroscope=gyroscope, orientation=orientation, position=position)
    return out, (float(start), float(end))


def valid_range(world_positions, world_rotations, rest, parents, motion_times):
    model = build_model(world_positions, world_rotations, rest, parents, motion_times)
    return float(model.startTime), float(model.endTime)
