"""Metric SMPL-X motion to WIMUSim, with explicit body frames and native-clock export."""

import argparse
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation, RotationSpline

from .common import sha256, write_csv, write_json
from .setup_pilot import REVISIONS, STORAGE

from study_paths import configured_path

VENDOR = configured_path('VIRTUAL_IMU_VENDOR', Path(__file__).resolve().parents[1] / 'dependencies/vendor')
for name in ('GVHMR', 'WIMUSim'):
    sys.path.insert(0, str(VENDOR / name))


WORLD_FROM_SMPL = np.array([[0., 0, 1], [1., 0, 0], [0., 1, 0]])
NAMES = ['BASE', 'L_HIP', 'R_HIP', 'SPINE1', 'L_KNEE', 'R_KNEE', 'SPINE2', 'L_ANKLE', 'R_ANKLE', 'SPINE3', 'L_FOOT', 'R_FOOT', 'NECK', 'L_COLLAR', 'R_COLLAR', 'HEAD', 'L_SHOULDER', 'R_SHOULDER', 'L_ELBOW', 'R_ELBOW', 'L_WRIST', 'R_WRIST']
SENSORS = {'6306': ('Left Upper Leg', 1, 4, .5, [0, 0, .04]), '6307': ('Right Upper Leg', 2, 5, .5, [0, 0, .04]), '6360': ('Lumbar', 3, 3, 0, [0, 0, -.08]), '7445': ('Right Hand', 21, 19, -.2, [0, 0, .02]), '7449': ('Left Hand', 20, 18, -.2, [0, 0, .02]), '7450': ('Left Lower Leg', 4, 7, .65, [0, 0, .035]), '7452': ('Right Foot', 8, 11, .5, [0, .02, 0]), '7457': ('Left Upper Arm', 16, 18, .5, [0, 0, .025]), '7461': ('Right Upper Arm', 17, 19, .5, [0, 0, .025]), '7464': ('Right Lower Leg', 5, 8, .65, [0, 0, .035]), '7467': ('Right Wrist', 19, 21, .9, [0, 0, .02]), '7468': ('Left Wrist', 18, 20, .9, [0, 0, .02]), '7469': ('Left Foot', 7, 10, .5, [0, .02, 0]), '7490': ('Sternum', 9, 9, 0, [0, 0, .10]), '7507': ('Forehead', 15, 15, 0, [0, .08, .08])}


def validate_motion(times, translation, rotations, rest, parents):
    arrays = [times, translation, rotations, rest]
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError('Motion contains nonfinite values')
    if len(times) < 32 or np.any(np.diff(times) <= 0) or np.max(np.diff(times)) > .1:
        raise ValueError('Motion needs at least 32 increasing timestamps without gaps above 0.1 s')
    if translation.shape != (len(times), 3) or rotations.shape != (len(times), 22, 3) or rest.shape != (22, 3):
        raise ValueError('Expected metric translation, 22 local axis-angle joints, and a 22-joint rest skeleton')
    if parents.shape != (22,) or parents[0] != -1 or any(not 0 <= p < j for j, p in enumerate(parents[1:], 1)):
        raise ValueError('SMPL-X joint hierarchy is not topologically ordered')
    lengths = np.linalg.norm(rest[1:] - rest[parents[1:]], axis=1)
    if not .5 < np.ptp(rest[:, 1]) < 2.5 or np.any((lengths <= .001) | (lengths > 1.5)):
        raise ValueError('Skeleton scale is incompatible with metres; do not silently rescale')


def load_gvhmr(result, timing, model_path):
    import torch
    from hmr4d.utils.body_model.smplx_lite import SmplxLite

    prediction = torch.load(result, map_location='cpu')['smpl_params_global']
    values = {k: v.detach().cpu().numpy() for k, v in prediction.items()}
    body = SmplxLite(model_path=model_path)
    betas = prediction['betas'].reshape(-1, 10).mean(dim=0).cpu()
    rest = body.get_skeleton(betas).detach().numpy()[:22].astype(float)
    parents = body.parents.numpy()[:22].copy()
    times = np.load(timing)['model_timestamps']
    rotations = np.concatenate([values['global_orient'][:, None], values['body_pose'].reshape(-1, 21, 3)], axis=1).astype(float)
    translation = values['transl'].astype(float)
    validate_motion(times, translation, rotations, rest, parents)
    return dict(times=times, translation=translation, rotations=rotations, rest=rest, parents=parents, betas=betas.numpy(), units='m')


def sample_motion(motion, rate=128, cutoff=6, target_times=None):
    times, translation, rotations, rest, parents = [motion[k] for k in ['times', 'translation', 'rotations', 'rest', 'parents']]
    validate_motion(times, translation, rotations, rest, parents)
    if rate <= 2 * 20 or cutoff is not None and not 0 < cutoff < .5 / np.max(np.diff(times)):
        raise ValueError('Sampling/filter settings are incompatible with the source or feature extractor')
    target = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * rate + 1e-6)) + 1) / rate
    if target_times is not None:
        target = np.asarray(target_times, float)
        if target[0] < times[0] or target[-1] > times[-1] or not np.allclose(np.diff(target), 1 / rate, atol=1e-7, rtol=0):
            raise ValueError('WIMUSim target timestamps must be uniform and inside recovered motion coverage')
    if cutoff is not None:
        if not np.allclose(np.diff(times), np.median(np.diff(times)), atol=1e-5, rtol=0):
            raise ValueError('Filtering requires the explicitly resampled regular GVHMR timeline')
        sos = butter(4, cutoff, fs=1 / np.median(np.diff(times)), output='sos')
        translation = sosfiltfilt(sos, translation, axis=0)
    translation = CubicSpline(times, translation, axis=0)(target)
    orientation = {}
    for index, name in enumerate(NAMES):
        rotation = Rotation.from_rotvec(rotations[:, index])
        q = rotation.as_quat()
        for frame in range(1, len(q)):
            if np.dot(q[frame - 1], q[frame]) < 0:
                q[frame] *= -1
        if cutoff is not None:
            q = sosfiltfilt(sos, q, axis=0)
            q /= np.linalg.norm(q, axis=1, keepdims=True)
        rotation = RotationSpline(times, Rotation.from_quat(q))(target)
        if index == 0:
            rotation = Rotation.from_matrix(WORLD_FROM_SMPL) * rotation
        orientation[name] = rotation.as_quat()[:, [3, 0, 1, 2]]
    positions = (translation + rest[0]) @ WORLD_FROM_SMPL.T
    relative = {(NAMES[parents[j]], NAMES[j]): rest[j] - rest[parents[j]] for j in range(1, 22)}
    return target, relative, orientation, positions


def stabilize_feet(motion, probability):
    rotations = motion['rotations'].copy()
    global_rotations = []
    for index, parent in enumerate(motion['parents']):
        local = Rotation.from_rotvec(rotations[:, index])
        global_rotations.append(local if parent == -1 else global_rotations[parent] * local)
    corrected = {}
    for joint, columns in [(7, [0, 1]), (8, [2, 3])]:
        selected = probability[:, columns].min(1) > .8
        edges = np.flatnonzero(np.diff(np.r_[False, selected, False].astype(int)))
        global_rotation = global_rotations[joint]
        quaternions = global_rotation.as_quat()
        changed = np.zeros(len(quaternions), bool)
        corrected[joint] = 0
        for start, end in zip(edges[::2], edges[1::2]):
            if end - start < 7:
                continue
            local = global_rotation[start:end]
            mean = local.mean()
            ramp = np.minimum(np.arange(end - start), np.arange(end - start)[::-1]) / 3
            weight = .5 - .5 * np.cos(np.pi * np.minimum(ramp, 1))
            residual = (local.inv() * mean).as_rotvec()
            quaternions[start:end] = (local * Rotation.from_rotvec(residual * weight[:, None])).as_quat()
            changed[start:end] = weight > 0
            corrected[joint] += int((weight == 1).sum())
        local = (global_rotations[motion['parents'][joint]].inv() * Rotation.from_quat(quaternions)).as_rotvec()
        rotations[changed, joint] = local[changed]
    return motion | dict(rotations=rotations), corrected


def placements(rest):
    positions, orientations, rows = {}, {}, []
    for sid, (label, joint, endpoint, fraction, offset) in SENSORS.items():
        position = fraction * (rest[endpoint] - rest[joint]) + offset
        matrix = WORLD_FROM_SMPL.T.copy()
        if joint >= 16:
            up = np.array([-1., 0, 0]) if label.startswith('Left') else np.array([1., 0, 0])
            forward = np.array([0., 0, 1])
            matrix = np.column_stack([forward, np.cross(up, forward), up])
        euler = Rotation.from_matrix(matrix).as_euler('XYZ')
        key = (NAMES[joint], sid)
        positions[key], orientations[key] = position, euler
        rows.append(dict(sensor=sid, position=label, joint=NAMES[joint], offset_x_m=position[0], offset_y_m=position[1], offset_z_m=position[2], orientation_x_rad=euler[0], orientation_y_rad=euler[1], orientation_z_rad=euler[2], status='nominal_anatomical_placement_requires_pilot_review', frame='SMPL-X joint local coordinates'))
    return positions, orientations, rows


def simulate(motion, rate=128, cutoff=6, target_times=None):
    import torch
    from wimusim.wimusim import WIMUSim
    from wimusim.utils import resolve_child_pose

    class SMPLXWIMUSim(WIMUSim):
        def validate_P_params(self):
            # Upstream otherwise checks a hardcoded H36M rendering rig, even without rendering.
            joints = {'BASE'} | {child for _, child in self.B.rp}
            if self.P.rp.keys() != self.P.ro.keys() or any(joint not in joints for joint, _ in self.P.rp):
                raise ValueError('Sensor placement does not match the supplied SMPL-X skeleton')

    target, relative, orientation, positions = sample_motion(motion, rate, cutoff, target_times)
    offsets, angles, placement_rows = placements(motion['rest'])
    zeros = {sid: np.zeros(3) for sid in SENSORS}
    body = WIMUSim.Body(rp=relative, device='cpu')
    dynamics = WIMUSim.Dynamics(orientation=orientation, sample_rate=rate, translation={'XYZ': positions}, device='cpu')
    placement = WIMUSim.Placement(rp=offsets, ro=angles, device='cpu')
    hardware = WIMUSim.Hardware(ba=zeros, bg=zeros, sa=zeros, sg=zeros, requires_grad=False)
    environment = WIMUSim.Environment(g=torch.tensor([0., 0, -9.80665], dtype=torch.float64), device='cpu')
    engine = SMPLXWIMUSim(body, dynamics, placement, hardware, environment, device='cpu')
    with torch.no_grad():
        readings = engine.simulate(mode='generate')
        joints = {'BASE': (dynamics.translation['XYZ'], dynamics.orientation['BASE'])}
        for child, parent in body.child_parent_pairs:
            joints[child] = resolve_child_pose(*joints[parent], body.rp[parent, child], dynamics.orientation[child])
        sensors = {}
        for joint, sid in placement.joint_imu_pairs:
            point, quaternion = resolve_child_pose(*joints[joint], placement.rp[joint, sid], placement.ro[joint, sid], child_ori_type='euler')
            acc, gyro = readings[sid]
            sensors[sid] = dict(acceleration=acc.numpy(), gyroscope=gyro.numpy(), orientation=quaternion.numpy(), position=point.numpy())
    joint_positions = np.stack([joints[name][0].numpy() for name in NAMES], axis=1)
    return target, sensors, placement_rows, joint_positions


def motion_quality(times, joints):
    delta = np.diff(joints[:, 0, :2], axis=0)
    speed = np.linalg.norm(delta, axis=1) / np.diff(times)
    feet = joints[:, [10, 11]]
    floor = float(np.percentile(feet[:, :, 2], 2))
    foot_speed = np.linalg.norm(np.gradient(feet[:, :, :2], times, axis=0), axis=2)
    near_ground = feet[:, :, 2] < floor + .04
    sliding = foot_speed[near_ground]
    return dict(horizontal_pelvis_path_m=float(np.linalg.norm(delta, axis=1).sum()), pelvis_displacement_m=float(np.linalg.norm(joints[-1, 0, :2] - joints[0, 0, :2])), maximum_speed_m_s=float(speed.max()), inferred_foot_joint_floor_m=floor, near_floor_foot_speed_median_m_s=float(np.median(sliding)) if len(sliding) else None, near_floor_foot_speed_p95_m_s=float(np.percentile(sliding, 95)) if len(sliding) else None, foot_height_range_m=[float(feet[:, :, 2].min()), float(feet[:, :, 2].max())], interpretation='Foot-joint proximity is a review heuristic, not measured contact or validated ground height.', metric_distance_validated=False, visual_review_completed=False)


def export_hdf5(path, times, sensors, reference, provenance, edge_guard=.25):
    from extract_imu_features import load_trial

    real = load_trial(reference)
    if times[0] < real['video_t'][0] or times[-1] > real['video_t'][-1]:
        raise ValueError('Simulation extends beyond the paired reference coverage')
    elapsed = np.interp(times, real['video_t'], real['t'])
    epoch = real['time_us'][0] + np.rint(np.interp(times, real['video_t'], real['time_us'] - real['time_us'][0])).astype(np.int64)
    valid = (times >= times[0] + edge_guard) & (times <= times[-1] - edge_guard)
    if valid.sum() < 32:
        raise ValueError('Too few simulation samples remain after derivative-edge exclusion')
    with h5py.File(path, 'x') as handle:
        for key in ['subject', 'session', 'task', 'condition', 'quiet_posture', 'cut_elapsed_s', 'recording_start_us']:
            if key in real['attrs']:
                handle.attrs[key] = real['attrs'][key]
        handle.attrs.update(imu_source=str(Path(path).resolve()), status='simulated_unvalidated', stage='simulated', body_frame='X forward, Y left, Z up', simulation_provenance=json.dumps(provenance), alignment_metadata=json.dumps(dict(id=real['alignment'].get('id', real['clean_path'].stem), subject=real['subject'], task=real['task'], condition=real['condition'], independently_validated=False, simulated=True)))
        native = handle.create_group('Native')
        for name, data in dict(Time=epoch, u=elapsed + float(real['attrs']['cut_elapsed_s']), timestamps=times, source_sample_index=np.arange(len(times)), valid=valid).items():
            native.create_dataset(name, data=data)
        for sid, values in sensors.items():
            sensor = native.create_group('Sensors/' + sid)
            rotation = Rotation.from_quat(values['orientation'][:, [1, 2, 3, 0]])
            yaw, pitch, roll = rotation.as_euler('ZYX', degrees=True).T
            yaw = np.degrees(np.unwrap(np.radians(yaw)))
            inclination = np.degrees(np.arccos(np.clip(rotation.as_matrix()[:, 2, 2], -1, 1)))
            angles = np.column_stack([pitch, -roll, yaw - yaw[0], inclination])
            for name, data in dict(Accelerometer=values['acceleration'], Gyroscope=values['gyroscope'], Orientation=values['orientation'], Angles=angles, valid=valid).items():
                sensor.create_dataset(name, data=data, compression='gzip')
            sensor.attrs.update(position=SENSORS[sid][0], frame_ok=True, placement_status='nominal_unvalidated', standing_ref_file='SMPL-X canonical standing axes; no real sensor calibration used', quiet_pitch_vs_standing_deg=0., quiet_roll_vs_standing_deg=0., orientation_order='wxyz', acceleration_unit='m/s^2', gyroscope_unit='rad/s')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--cutoff', type=float, default=6)
    parser.add_argument('--stabilize-feet', action='store_true', help='Pilot sensitivity: constrain ankle orientation inside model-predicted stationary periods')
    args = parser.parse_args()
    folder = args.clip.resolve()
    clip = json.loads((folder / 'clip.json').read_text())
    result = folder / 'gvhmr/hmr4d_results.pt'
    model = STORAGE / 'checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz'
    motion = load_gvhmr(result, folder / 'timing.npz', model)
    contact_correction = None
    if args.stabilize_feet:
        import torch
        prediction = torch.load(result, map_location='cpu')
        probability = prediction['net_outputs']['static_conf_logits'].sigmoid().numpy().reshape(-1, 6)
        motion, contact_correction = stabilize_feet(motion, probability)
    with h5py.File(clip['aligned']) as handle:
        native_times = handle['Native/timestamps'][:]
        rate = 1 / np.median(np.diff(native_times))
    target = native_times[(native_times >= motion['times'][0]) & (native_times <= motion['times'][-1])]
    times, sensors, placement_rows, joints = simulate(motion, rate, args.cutoff, target)
    output = folder / 'simulation'
    output.mkdir(exist_ok=False)
    np.savez_compressed(output / 'motion.npz', **motion)
    np.savez_compressed(output / 'kinematics.npz', times=times, joints=joints, **{f'{sid}_{key}': value for sid, values in sensors.items() for key, value in values.items()})
    write_csv(output / 'placements.csv', placement_rows)
    quality = motion_quality(times, joints)
    write_json(output / 'motion_quality.json', quality)
    report = dict(wimusim_revision=REVISIONS['WIMUSim'], result_sha256=sha256(result), body_model_sha256=sha256(model), timing_sha256=sha256(folder / 'timing.npz'), cutoff_hz=args.cutoff, sampling_rate_hz=rate, units='m, s, m/s^2, rad/s', world_from_smpl=WORLD_FROM_SMPL.tolist(), quaternion_order='wxyz', rotation_interpolation='RotationSpline; continuous angular rate and acceleration', hardware='zero noise and bias; no fitted real-IMU parameters', placement='nominal anatomical offsets; pilot review required', interpolated_rate_does_not_restore_video_bandwidth=True, quality=quality)
    report['foot_stationary_sensitivity'] = dict(enabled=args.stabilize_feet, probability_threshold=.8, minimum_frames=7, boundary_blend_frames=3, corrected_interior_frames=contact_correction, method='Constant mean global ankle orientation during model-predicted stationary ankle and toe periods; cosine blend at boundaries; no real IMU fitting')
    export_hdf5(output / 'simulated_imu.h5', times, sensors, clip['aligned'], report)
    write_json(output / 'provenance.json', report)
    print(json.dumps(quality, indent=2))


if __name__ == '__main__':
    main()
