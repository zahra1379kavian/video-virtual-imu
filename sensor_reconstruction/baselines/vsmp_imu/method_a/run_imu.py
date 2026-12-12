"""A8 job (CPU): HY-Motion motion -> IMUSim -> 15-sensor virtual IMU on the recorded time stamps.

Two kinds of units are written for every seed (PLAN.md section 3):
  pieces   each piece of at most 12 s, simulated on its own
  clips    one continuous motion per clip: the pieces joined with a 0.5 s crossfade (HY-Motion takes
           no keyframes), then simulated as a whole. A clip that is a single piece is not joined.

Output (float32 npz, all seeds in one file):
  outputs/<route>/<scope>/imu/pieces/<part_id>.npz
  outputs/<route>/<scope>/imu/clips/<clip_id>.npz
     times (N,)  acc (S,15,N,3)  gyro (S,15,N,3)  orientation (S,15,N,4)  seeds (S,)
     max_joint_jump_m (S,)  skeleton_height_m   joined (bool)   trimmed_start_s, trimmed_end_s

Run:  $PY -m method_a.run_imu --scope dev --workers 24        (envs/vsmp)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import traceback

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from sensor_reconstruction.evaluation.route_comparison import manifest, paths, real_bank

from . import hymotion_backend as hy, imusim_backend as im

SENSOR_IDS = list(paths.SENSOR_SITES)


def native_samples(scope, clip_id, start, end):
    times = np.load(real_bank.bank_folder(scope) / f'{clip_id}.npz')['times']
    return times[(times >= start - 1e-9) & (times <= end + 1e-9)]


def simulate_motion(local_rotations, translation, rest, parents, frame_times, wanted_times):
    """IMUSim on one motion; returns arrays on the wanted time stamps that lie inside IMUSim's valid range."""
    positions, rotations = hy.forward_kinematics(local_rotations.astype(float), translation.astype(float), rest, parents)
    low, high = im.valid_range(positions, rotations, rest, parents, frame_times)
    times = wanted_times[(wanted_times >= low) & (wanted_times <= high)]
    sensors, _ = im.simulate(positions, rotations, rest, parents, frame_times, times)
    jump = float(np.linalg.norm(np.diff(positions, axis=0), axis=2).max())
    return times, sensors, jump


def pack(results, seeds, extra):
    """Stack the per-seed sensor dictionaries; all seeds share the same time stamps."""
    times = results[0][0]
    if any(len(r[0]) != len(times) or not np.allclose(r[0], times) for r in results):
        raise ValueError('Seeds of one unit ended on different time stamps')
    stack = {key: np.stack([np.stack([r[1][sid][key] for sid in SENSOR_IDS]) for r in results]).astype(np.float32)
             for key in ['acceleration', 'gyroscope', 'orientation']}
    return dict(times=times, acc=stack['acceleration'], gyro=stack['gyroscope'], orientation=stack['orientation'], seeds=np.array(seeds),
                sensors=np.array(SENSOR_IDS), max_joint_jump_m=np.array([r[2] for r in results]), **extra)


def skeleton_height(rest):
    return float(rest[15, 1] - rest[[10, 11], 1].min())


def run_piece(job):
    scope, route, part = job
    try:
        target = paths.ROUTES / route / scope / 'imu/pieces' / f'{part["part_id"]}.npz'
        if target.is_file():
            return part['part_id'], 'reused'
        motion = np.load(paths.ROUTES / route / scope / 'motion' / f'{part["part_id"]}.npz')
        wanted = native_samples(scope, part['clip_id'], part['start_s'], part['end_s'])
        results = [simulate_motion(motion['local_rotations'][s], motion['translation'][s], motion['rest'], motion['parents'], motion['frame_times'], wanted)
                   for s in range(len(motion['seeds']))]
        times = results[0][0]
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **pack(results, motion['seeds'], dict(
            joined=False, skeleton_height_m=skeleton_height(motion['rest']), trimmed_start_s=float(times[0] - wanted[0]), trimmed_end_s=float(wanted[-1] - times[-1]))))
        return part['part_id'], 'written'
    except Exception:
        return part['part_id'], 'FAILED ' + traceback.format_exc()[-600:]


# ----------------------------------------------------------------------------- joining pieces into one clip motion

def heading(rotation_matrix):
    """Yaw of the body about the vertical (Y) axis from the pelvis orientation."""
    forward = rotation_matrix @ np.array([0., 0, 1])
    return float(np.arctan2(forward[0], forward[2]))


def rotate_about_vertical(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class PieceMotion:
    """One seed of one piece, evaluable at any time (poses are held beyond the generated frames)."""

    def __init__(self, local_rotations, translation, frame_times):
        self.times = np.asarray(frame_times, float)
        self.rotations = np.asarray(local_rotations, float)        # (L, 22, 3, 3)
        self.translation = np.asarray(translation, float)          # (L, 3)
        self._slerp = None

    def transform(self, yaw, pivot, target):
        """Turn the whole piece about the vertical axis through `pivot` and move the pivot to `target` (heights unchanged)."""
        turn = rotate_about_vertical(yaw)
        self.rotations[:, 0] = turn @ self.rotations[:, 0]
        moved = (self.translation - pivot) @ turn.T + target
        moved[:, 1] = self.translation[:, 1]
        self.translation = moved
        self._slerp = None

    def at(self, times):
        clipped = np.clip(times, self.times[0], self.times[-1])
        if self._slerp is None:
            self._slerp = [Slerp(self.times, Rotation.from_matrix(self.rotations[:, joint])) for joint in range(22)]
        rotations = np.stack([s(clipped).as_matrix() for s in self._slerp], axis=1)
        translation = np.stack([np.interp(clipped, self.times, self.translation[:, axis]) for axis in range(3)], axis=1)
        return rotations, translation


def join_pieces(pieces, boundaries, start, end, crossfade=paths.CROSSFADE_S):
    """One continuous motion over [start, end] (+ IMUSim margins) from consecutive pieces.

    At every boundary the next piece is turned and shifted so that the pelvis heading and floor position
    continue from the previous piece, then the two are blended over `crossfade` seconds centred on the boundary.
    """
    for previous, current, boundary in zip(pieces[:-1], pieces[1:], boundaries):
        rot_a, pos_a = previous.at(np.array([boundary]))
        rot_b, pos_b = current.at(np.array([boundary]))
        current.transform(heading(rot_a[0, 0]) - heading(rot_b[0, 0]), pos_b[0], pos_a[0])
    count = int(np.ceil((end - start) * hy.FPS - 1e-9)) + 1 + 7
    usable = (count - 8) / hy.FPS
    times = start - 4 / hy.FPS - (usable - (end - start)) / 2 + np.arange(count) / hy.FPS
    rotations, translation = pieces[0].at(times)
    for current, boundary in zip(pieces[1:], boundaries):
        weight = np.clip((times - (boundary - crossfade / 2)) / crossfade, 0, 1)
        weight = weight * weight * (3 - 2 * weight)                                  # smooth step
        rot_b, pos_b = current.at(times)
        mixing = (weight > 0) & (weight < 1)
        for joint in range(22):
            a, b = Rotation.from_matrix(rotations[mixing, joint]), Rotation.from_matrix(rot_b[mixing, joint])
            rotations[mixing, joint] = (a * Rotation.from_rotvec((a.inv() * b).as_rotvec() * weight[mixing, None])).as_matrix()
        rotations[weight >= 1] = rot_b[weight >= 1]
        translation = translation * (1 - weight[:, None]) + pos_b * weight[:, None]
    return rotations, translation, times


def run_clip(job):
    scope, route, clip, parts = job
    try:
        target = paths.ROUTES / route / scope / 'imu/clips' / f'{clip["clip_id"]}.npz'
        if target.is_file():
            return clip['clip_id'], 'reused'
        target.parent.mkdir(parents=True, exist_ok=True)
        if len(parts) == 1:
            source = paths.ROUTES / route / scope / 'imu/pieces' / f'{parts[0]["part_id"]}.npz'
            data = dict(np.load(source))
            data['joined'] = False
            np.savez_compressed(target, **data)
            return clip['clip_id'], 'copied from its single piece'
        motions = [np.load(paths.ROUTES / route / scope / 'motion' / f'{part["part_id"]}.npz') for part in parts]
        wanted = native_samples(scope, clip['clip_id'], clip['paired_start_s'], clip['paired_end_s'])
        boundaries = [part['end_s'] for part in parts[:-1]]
        results = []
        for s in range(len(motions[0]['seeds'])):
            pieces = [PieceMotion(m['local_rotations'][s], m['translation'][s], m['frame_times']) for m in motions]
            rotations, translation, times = join_pieces(pieces, boundaries, clip['paired_start_s'], clip['paired_end_s'])
            results.append(simulate_motion(rotations, translation, motions[0]['rest'], motions[0]['parents'], times, wanted))
        times = results[0][0]
        np.savez_compressed(target, **pack(results, motions[0]['seeds'], dict(
            joined=True, pieces=len(parts), boundaries_s=np.array(boundaries), crossfade_s=paths.CROSSFADE_S,
            skeleton_height_m=skeleton_height(motions[0]['rest']), trimmed_start_s=float(times[0] - wanted[0]), trimmed_end_s=float(wanted[-1] - times[-1]))))
        return clip['clip_id'], 'written'
    except Exception:
        return clip['clip_id'], 'FAILED ' + traceback.format_exc()[-600:]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--route', choices=['A', 'A-text'], default='A')
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    pieces = manifest.load('a_pieces', args.scope)
    clips = manifest.load('clips', args.scope)
    motion = paths.ROUTES / args.route / args.scope / 'motion'
    ready = pieces[[(motion / f'{p}.npz').is_file() for p in pieces.part_id]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        piece_results = list(pool.map(run_piece, [(args.scope, args.route, row) for row in ready.to_dict('records')]))
        clip_jobs = []
        for clip in clips.to_dict('records'):
            parts = pieces[pieces.clip_id == clip['clip_id']].sort_values('part').to_dict('records')
            if all((motion / f'{part["part_id"]}.npz').is_file() for part in parts):
                clip_jobs.append((args.scope, args.route, clip, parts))
        clip_results = list(pool.map(run_clip, clip_jobs))
    status = dict(pieces_total=len(pieces), pieces_with_motion=len(ready), pieces=dict(piece_results), clips_total=len(clips), clips=dict(clip_results))
    paths.write_json(paths.ROUTES / args.route / args.scope / 'imu_status.json', status)
    failed = [k for k, v in list(piece_results) + list(clip_results) if v.startswith('FAILED')]
    print(f'pieces {len(piece_results)}/{len(pieces)}, clips {len(clip_results)}/{len(clips)}, failed {len(failed)}')
    for name in failed[:10]:
        print('FAILED', name, dict(piece_results + clip_results)[name][-300:])


if __name__ == '__main__':
    main()
