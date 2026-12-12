"""Phase 1, step 2: the 15 sensor positions, written once and exported in each method's format.

The anatomical definitions are R0's `SENSORS` table (frozen `virtual_imu.py`): for every sensor a
joint, a second joint that fixes the segment direction, a fraction along that segment, and an
offset in metres, all in SMPL joint-local axes (X left, Y up, Z forward in the rest pose).
`tests/test_layout.py` checks that this copy equals the frozen table.

    A (VSMP-IMU, IMUSim)        `imusim_layout()`   offset vector + mounting rotation per sensor
    B (POSE2IMU pipeline 2)     `pose2imu_layout()` the `sensor_layout.yaml` structure of upstream

Target sensor frame for every route (the extractor's frame): X forward, Y left, Z up when the
person stands with the arms hanging down.
"""
import numpy as np

JOINTS = ['Pelvis', 'L_Hip', 'R_Hip', 'Spine1', 'L_Knee', 'R_Knee', 'Spine2', 'L_Ankle', 'R_Ankle', 'Spine3', 'L_Foot', 'R_Foot',
          'Neck', 'L_Collar', 'R_Collar', 'Head', 'L_Shoulder', 'R_Shoulder', 'L_Elbow', 'R_Elbow', 'L_Wrist', 'R_Wrist']
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# sensor id: (body location, joint, segment end joint, fraction along the segment, offset [m] in joint-local SMPL axes)
SENSORS = {'6306': ('Left Upper Leg', 1, 4, .5, [0, 0, .04]), '6307': ('Right Upper Leg', 2, 5, .5, [0, 0, .04]),
           '6360': ('Lumbar', 3, 3, 0, [0, 0, -.08]), '7445': ('Right Hand', 21, 19, -.2, [0, 0, .02]),
           '7449': ('Left Hand', 20, 18, -.2, [0, 0, .02]), '7450': ('Left Lower Leg', 4, 7, .65, [0, 0, .035]),
           '7452': ('Right Foot', 8, 11, .5, [0, .02, 0]), '7457': ('Left Upper Arm', 16, 18, .5, [0, 0, .025]),
           '7461': ('Right Upper Arm', 17, 19, .5, [0, 0, .025]), '7464': ('Right Lower Leg', 5, 8, .65, [0, 0, .035]),
           '7467': ('Right Wrist', 19, 21, .9, [0, 0, .02]), '7468': ('Left Wrist', 18, 20, .9, [0, 0, .02]),
           '7469': ('Left Foot', 7, 10, .5, [0, .02, 0]), '7490': ('Sternum', 9, 9, 0, [0, 0, .10]),
           '7507': ('Forehead', 15, 15, 0, [0, .08, .08])}
# Columns: sensor X (forward), Y (left), Z (up) written in SMPL joint-local axes (X left, Y up, Z forward).
SMPL_FROM_SENSOR = np.array([[0., 1, 0], [0., 0, 1], [1., 0, 0]])


def mounting(sensor_id):
    """Rotation sensor frame -> joint-local SMPL frame (same rule as R0's `placements()`).

    Arm joints are defined in the T-pose, where the arm points sideways; with the arm hanging down the
    sensor's up axis is the arm axis pointing to the shoulder.
    """
    label, joint, _, _, _ = SENSORS[sensor_id]
    if joint >= 16:
        up = np.array([-1., 0, 0]) if label.startswith('Left') else np.array([1., 0, 0])
        forward = np.array([0., 0, 1])
        return np.column_stack([forward, np.cross(up, forward), up])
    return SMPL_FROM_SENSOR.copy()


def offset(sensor_id, rest):
    """Sensor position relative to its joint, in joint-local SMPL axes, for a given 22-joint rest skeleton."""
    _, joint, end, fraction, extra = SENSORS[sensor_id]
    return fraction * (np.asarray(rest[end], float) - np.asarray(rest[joint], float)) + np.asarray(extra, float)


def imusim_layout(rest):
    """A: per sensor the joint index, the offset vector and the mounting rotation for IMUSim's OffsetTrajectory."""
    return {sid: dict(site=SENSORS[sid][0], joint=SENSORS[sid][1], offset=offset(sid, rest), mounting=mounting(sid)) for sid in SENSORS}


def standing_positions(rest, arms_down=True):
    """Sensor positions on a standing body, relative to the pelvis, in the extractor's axes (X forward, Y left, Z up).

    The rest pose is a T-pose; `arms_down` rotates both shoulders by 90 degrees so that the arms hang.
    Used to compare layouts between skeletons.
    """
    rest = np.asarray(rest, float)
    world = {0: np.eye(3)}
    position = {0: rest[0] - rest[0]}
    for joint in range(1, 22):
        parent = PARENTS[joint]
        local = np.eye(3)
        if arms_down and joint in (16, 17):
            angle = -np.pi / 2 if joint == 16 else np.pi / 2            # rotation about Z (forward): left arm down, right arm down
            c, s = np.cos(angle), np.sin(angle)
            local = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        position[joint] = position[parent] + world[parent] @ (rest[joint] - rest[parent])
        world[joint] = world[parent] @ local
    out = {}
    for sid, (_, joint, _, _, _) in SENSORS.items():
        smpl = position[joint] + world[joint] @ offset(sid, rest)
        out[sid] = SMPL_FROM_SENSOR.T @ smpl
    return out


# ----------------------------------------------------------------------------- B: POSE2IMU `sensor_layout.yaml`

# POSE2IMU names its 22 joints differently (IMUGPT order, same hierarchy).
P2I_JOINTS = ['Pelvis', 'Left_hip', 'Right_hip', 'Spine1', 'Left_knee', 'Right_knee', 'Spine2', 'Left_ankle', 'Right_ankle', 'Spine3',
              'Left_foot', 'Right_foot', 'Neck', 'Left_collar', 'Right_collar', 'Head', 'Left_shoulder', 'Right_shoulder',
              'Left_elbow', 'Right_elbow', 'Left_wrist', 'Right_wrist']


def pose2imu_layout(axes_from_smpl):
    """B: upstream's layout structure for our 15 sensors.

    Upstream offers two forms: a point along a parent->child segment (`segment_fraction`), or a joint plus a
    fixed offset in metres in that joint's frame (`offset_m`). A sensor defined by fraction AND offset in R0
    cannot be written exactly in either form, so each sensor uses `attach_joint` + `offset_m` when R0's
    fraction is 0, and the segment form otherwise. Remaining differences to R0: the surface offset of 2-4 cm
    is dropped for segment sensors, and the two hand sensors sit at the wrist joint instead of about 5 cm
    beyond it (`layout_differences()` gives the distances on a standing body).
    `axes_from_smpl` (3x3) converts SMPL joint-local axes to the axes of upstream's body frame.
    """
    sensors = []
    for sid, (label, joint, end, fraction, extra) in SENSORS.items():
        if fraction == 0:
            sensors.append(dict(name=sid, attach_joint=P2I_JOINTS[joint], offset_m=[float(v) for v in axes_from_smpl @ np.asarray(extra, float)]))
        elif fraction > 0:
            sensors.append(dict(name=sid, segment_start_joint=P2I_JOINTS[joint], segment_end_joint=P2I_JOINTS[end],
                                segment_fraction=float(fraction), orientation_joint=P2I_JOINTS[joint]))
        else:   # hand sensors: R0 places them 20 % of the forearm length beyond the wrist. Upstream accepts only points
            # between a joint and its child (fraction 0..1), so the sensor sits at the wrist joint, on the forearm segment.
            sensors.append(dict(name=sid, segment_start_joint=P2I_JOINTS[end], segment_end_joint=P2I_JOINTS[joint],
                                segment_fraction=1.0, orientation_joint=P2I_JOINTS[end]))
    return dict(dataset='FallStudy15', gravity_m_s2=[0.0, -9.81, 0.0], default_acc_noise_std_m_s2=0.0,
                default_gyro_noise_std_rad_s=0.0, sensors=sensors)


def layout_differences(rest):
    """Distance [m] between each sensor's position in R0's layout and in the layout upstream's format can express."""
    rest = np.asarray(rest, float)
    out = {}
    for sid, (label, joint, end, fraction, extra) in SENSORS.items():
        exact = offset(sid, rest)
        if fraction == 0:
            written = np.asarray(extra, float)
        elif fraction > 0:
            written = fraction * (rest[end] - rest[joint])
        else:
            written = np.zeros(3)
        out[sid] = dict(site=label, distance_m=float(np.linalg.norm(exact - written)))
    return out
