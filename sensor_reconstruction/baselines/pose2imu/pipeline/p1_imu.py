"""Diagnostic route P1: POSE2IMU pipeline 1, the pose from the video straight to virtual IMU, no generator.

Question it answers (PLAN.md section 4): how much does upstream's own pose step (ViTPose + MotionBERT, metric
scaling, root estimation) lose against GVHMR before any motion is generated?

The pose of B1 goes through upstream's IK and virtual-IMU adapter (`pose_module.pipeline._run_imu_stages`, the
function behind `export-virtual-imu`) with the 15-sensor layout, at the pose's 20 frames/s. Camera-only: the
fixed rotation from upstream's body axes to the sensor axes, no alignment to recorded IMU, no calibration.
The result is deterministic, so the same signals are stored under every seed id to keep one file format.

Run:  $PY -m POSE2IMU.p1_imu --scope dev --workers 20        (envs/kimodo, CPU)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import shutil
import tempfile
import traceback

import numpy as np

from . import b1_pose, b5_imu, common
from sensor_reconstruction.evaluation.route_comparison import inputs, paths


def clip_unit(job):
    scope, row, layout = job
    target = paths.ROUTES / 'P1' / scope / 'imu/clips' / f'{row["clip_id"]}.npz'
    if target.is_file():
        return row['clip_id'], 'reused'
    receipt = common.route_root(scope) / 'pose' / row['domain'] / f'user_{row["user_id"]:02d}' / row['b_clip_id'] / 'b1_receipt.json'
    if not receipt.is_file() or paths.read_json(receipt)['status'] != 'ok':
        return row['clip_id'], 'no pose'
    common.use_upstream()
    from pose_module.interfaces import PoseSequence3D
    from pose_module.pipeline import _run_imu_stages
    scratch = paths.Path(tempfile.mkdtemp(dir=paths.STORAGE / 'tmp', prefix='p1_'))
    try:
        with np.load(paths.read_json(receipt)['pose3d_npz_path'], allow_pickle=False) as payload:
            pose = PoseSequence3D.from_npz_payload({key: payload[key] for key in payload.files})
        result = _run_imu_stages(clip_id=row['b_clip_id'], pose_sequence=pose, output_dir=scratch, ik_output_dir=scratch / 'ik',
                                 virtual_imu_output_dir=scratch / 'virtual_imu', sensor_layout_path=str(layout),
                                 imu_acc_noise_std_m_s2=None, imu_gyro_noise_std_rad_s=None, imu_random_seed=0)
        sequence = result['virtual_imu_sequence']
        times = np.asarray(sequence.timestamps_sec, float)
        raw = dict(acc=np.asarray(sequence.acc, float), gyro=np.asarray(sequence.gyro, float), timestamps_sec=times - times[0],
                   rotations=np.asarray(result['imusim_result']['sensor_rotation_global_matrices'], float), fps=float(sequence.fps))
        start = inputs.load_meta(scope, row['clip_id'])['start_s'] + float(times[0])
        unit = dict(row, unit=row['clip_id'], start_s=start)
        one = b5_imu.to_units(raw, unit, raw['acc'] @ b5_imu.EXTRACTOR_FROM_UP.T, raw['gyro'] @ b5_imu.GYRO_FROM_UP.T, scope)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **b5_imu.stack([one] * len(paths.SEEDS), paths.SEEDS), deterministic=True, source_fps=raw['fps'])
        return row['clip_id'], 'written'
    except Exception:
        return row['clip_id'], 'FAILED ' + traceback.format_exc()[-500:]
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--workers', type=int, default=20)
    args = parser.parse_args()
    (paths.STORAGE / 'tmp').mkdir(exist_ok=True)
    layout = b5_imu.layout_file()
    rows = common.clip_table(args.scope).to_dict('records')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(clip_unit, [(args.scope, row, layout) for row in rows], chunksize=2))
    counts = {}
    for _, status in results:
        counts[status.split(' ')[0]] = counts.get(status.split(' ')[0], 0) + 1
    print(f'P1 {args.scope}: {counts}')
    for clip, status in results:
        if status.startswith('FAILED'):
            print(clip, status[-300:])


if __name__ == '__main__':
    main()
