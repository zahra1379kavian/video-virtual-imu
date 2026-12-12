"""B5 + B6: Kimodo motion -> virtual IMU (upstream chain) -> the three post-processing variants.

Stage `raw`   upstream `run_virtual_imu_from_kimodo`, unchanged: metric normalisation -> root estimation -> IK ->
              upstream's virtual IMU adapter, with our 15-sensor layout file, at the motion's 30 frames/s.
Stage `apply` the variants of PLAN.md section 4, all from the same raw signals:
    B         as published: geometric alignment fitted on the unit's OWN recorded IMU (time lag up to 20 samples,
              rotation, per-axis scale; upstream `fit_sensor_subject_transforms`), then percentile calibration
              of the accelerometer against training participants (upstream `_percentile_map_virtual_to_real`,
              100 points, per task). Uses the answer; reported as an upper bound.
    B-camera  no recorded IMU: one fixed axis transform from upstream's (mirrored) body axes to the sensor axes, no calibration.
    B-folds   alignment transforms learned on the training participants of the fold, then the same calibration.

One correction to upstream's driver is needed and recorded as a deviation: upstream aligns every generated
window against the first seconds of the reference recording; here the recorded IMU is cut to the window itself.

Units: `windows` (upstream 5 s windows, 2.5 s hop) and `clips` (joined version, one motion per clip).
Output stacks follow `route_comparison.units`: times, acc/gyro (seeds, 15, N, 3), orientation (seeds, 15, N, 4).

Run (envs/kimodo, CPU):
    $PY -m POSE2IMU.b5_imu --scope dev --stage raw --kinds windows clips --workers 24
    $PY -m POSE2IMU.b5_imu --scope dev --stage apply --kinds windows clips --workers 24
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import shutil
import tempfile
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

from . import b34_generate, common
from sensor_reconstruction.evaluation.route_comparison import converter, folds, inputs, manifest, paths, real_bank, sensor_layout

SENSOR_IDS = list(paths.SENSOR_SITES)
# Upstream body axes, measured on its pose output (toes lie at +z, the neck at +y, the right hip at +x):
# x = right, y = up, z = forward. That triple is LEFT-handed: upstream's 3D world is a mirror image of the real one
# (its lifter output is permuted with a reflection). Two consequences for the fixed, camera-only transform:
#   * vectors (acceleration, positions) map with the reflection EXTRACTOR_FROM_UP below;
#   * angular rate is a pseudovector, so it maps with minus that matrix (verified on the recorded leg sensors:
#     with the plain matrix every angular-rate axis is anti-correlated with the recording).
UP_FROM_SMPL = np.diag([-1., 1., 1.])                                    # SMPL joint axes (left, up, forward) -> upstream axes
EXTRACTOR_FROM_UP = np.array([[0., 0, 1], [-1., 0, 0], [0., 1, 0]])       # sensor axes (forward, left, up) from upstream axes
GYRO_FROM_UP = -EXTRACTOR_FROM_UP
TASK_OF = {'walk': 'walk', 'turn_360': 'turn_360', 'sit_to_stand': 'sit_to_stand', 'tug': 'tug', 'sway': 'sway'}
CALIBRATION_POINTS = 100


def layout_file():
    path = common.HERE / 'sensor_layout_15.yaml'
    layout = sensor_layout.pose2imu_layout(UP_FROM_SMPL)
    path.write_text(json.dumps(layout, indent=2) + '\n')                  # JSON is valid YAML; same structure as upstream's file
    return path


def unit_table(scope, kind):
    """Units with our ids, their clip, task, and interval on the recorded clock."""
    lookup = common.lookup(scope)
    rows = []
    if kind == 'windows':
        for entry in common.read_jsonl(b34_generate.anchors_folder(scope) / 'kimodo_anchor_catalog.jsonl'):
            clip = lookup.loc[entry['reference_clip_id']]
            start = inputs.load_meta(scope, clip.clip_id)['start_s']
            rows.append(dict(unit=f'{clip.clip_id}__w{entry["window"]["window_index"]:03d}', prompt_id=entry['prompt_id'], b_clip_id=entry['reference_clip_id'],
                             clip_id=clip.clip_id, subject=clip.subject, task=clip.task, condition=clip.condition,
                             start_s=start + entry['window']['start_sec'], end_s=start + entry['window']['end_sec']))
    else:
        for b_clip_id, clip in lookup.iterrows():
            start = inputs.load_meta(scope, clip.clip_id)['start_s']
            rows.append(dict(unit=clip.clip_id, prompt_id=b_clip_id, b_clip_id=b_clip_id, clip_id=clip.clip_id, subject=clip.subject, task=clip.task,
                             condition=clip.condition, start_s=start, end_s=clip.paired_end_s))
    import pandas as pd
    return pd.DataFrame(rows)


def kimodo_motion(scope, kind, seed, row):
    if kind == 'windows':
        folder = b34_generate.kimodo_folder(scope, seed) / row['b_clip_id'] / row['prompt_id']
    else:
        folder = common.route_root(scope) / 'kimodo_joined' / f'seed_{seed}' / row['b_clip_id']
    return folder / 'motion.npz', folder / 'generation_config.json'


def raw_path(scope, kind, seed, unit):
    return common.route_root(scope) / 'imu_raw' / kind / f'seed_{seed}' / f'{unit}.npz'


def raw_unit(job):
    """Upstream chain for one unit and seed; only the signals and sensor rotations are kept."""
    scope, kind, seed, row, layout = job
    target = raw_path(scope, kind, seed, row['unit'])
    if target.is_file():
        return row['unit'], seed, 'reused'
    motion, config = kimodo_motion(scope, kind, seed, row)
    if not motion.is_file():
        return row['unit'], seed, 'no motion'
    common.use_upstream()
    from pose_module.pipeline import run_virtual_imu_from_kimodo
    scratch = tempfile.mkdtemp(dir=paths.STORAGE / 'tmp', prefix='b5_')
    try:
        result = run_virtual_imu_from_kimodo(clip_id=row['prompt_id'], kimodo_npz_path=str(motion), output_dir=scratch,
                                             generation_config_path=str(config) if config.is_file() else None, sensor_layout_path=str(layout))
        sequence = result['virtual_imu_sequence']
        if list(sequence.sensor_names) != SENSOR_IDS:
            raise ValueError('Upstream returned other sensors than the 15-sensor layout')
        rotations = result['imu_result']['imusim_result']['sensor_rotation_global_matrices']
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, acc=np.asarray(sequence.acc, np.float32), gyro=np.asarray(sequence.gyro, np.float32),
                            rotations=np.asarray(rotations, np.float32), timestamps_sec=np.asarray(sequence.timestamps_sec, np.float64),
                            fps=float(sequence.fps), start_s=row['start_s'], end_s=row['end_s'])
        return row['unit'], seed, 'written'
    except Exception:
        return row['unit'], seed, 'FAILED ' + traceback.format_exc()[-500:]
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# ----------------------------------------------------------------------------- recorded IMU cut to a unit

def real_sequence(scope, row, subject_id, duration):
    """The recorded IMU of the unit's own interval as upstream's IMUSequence (time starts at 0)."""
    from pose_module.imu_alignment.interfaces import IMUSequence
    data = real_bank.load(scope, row['clip_id'])
    keep = (data['times'] >= row['start_s'] - 1e-9) & (data['times'] <= row['start_s'] + duration + 1e-9)
    times = data['times'][keep]
    return IMUSequence(subject_id=subject_id, capture_id=row['unit'], sensor_names=SENSOR_IDS, fps=float(data['rate_hz']),
                       timestamps=times - row['start_s'], acc=data['acc'][:, keep].transpose(1, 0, 2), gyro=data['gyro'][:, keep].transpose(1, 0, 2))


def virtual_sequence(raw, row, subject_id):
    from pose_module.imu_alignment.interfaces import IMUSequence
    return IMUSequence(subject_id=subject_id, capture_id=row['unit'], sensor_names=SENSOR_IDS, fps=float(raw['fps']),
                       timestamps=raw['timestamps_sec'], acc=raw['acc'], gyro=raw['gyro'])


def alignment_config():
    from pose_module.imu_alignment import load_alignment_runtime_settings
    from pose_module.imu_alignment.io_utils import build_alignment_config
    return build_alignment_config(load_alignment_runtime_settings(None))      # upstream's imu_alignment_config.yaml, unchanged


def apply_transforms(sequence, transforms):
    """Upstream `apply_transforms_to_imu_sequence`; also returns the fitted rotation per sensor."""
    from pose_module.imu_alignment.apply import apply_transforms_to_imu_sequence
    aligned = apply_transforms_to_imu_sequence(sequence, transforms)
    rotations = np.stack([np.asarray(transforms[sequence.subject_id, sid].rotation, float) for sid in SENSOR_IDS])
    return np.asarray(aligned.acc, float), np.asarray(aligned.gyro, float), rotations


def calibrate(acc, reference):
    """Upstream percentile calibration of one capture: accelerometer only, 100 points, every sensor axis on its own."""
    from pose_module.processing.imu_calibration import _percentile_map_virtual_to_real
    frames = acc.shape[0]
    out = _percentile_map_virtual_to_real(virtual_matrix=acc.reshape(frames, -1).astype(np.float64), real_matrix=reference,
                                          virtual_labels=None, real_labels=None, percentile_resolution=CALIBRATION_POINTS,
                                          per_class=False, fallback_to_global=True, activity_label=None)
    return np.asarray(out['transformed_matrix'], float).reshape(acc.shape)


def to_units(raw, row, acc, gyro, scope):
    """Resample one seed to the recorded time stamps. The orientation channel is the sensor orientation of the method's
    own motion, written in the extractor's axes (M R M^T: world and sensor axes both converted, a proper rotation)."""
    times = row['start_s'] + raw['timestamps_sec']
    native = real_bank.load(scope, row['clip_id'])['times']
    native = native[(native >= times[0] - 1e-9) & (native <= times[-1] + 1e-9)]
    world = np.einsum('ij,tsjk,lk->tsil', EXTRACTOR_FROM_UP, raw['rotations'].astype(float), EXTRACTOR_FROM_UP)
    sensors = {}
    for s, sid in enumerate(SENSOR_IDS):
        quaternion = Rotation.from_matrix(orthonormal(world[:, s])).as_quat()[:, [3, 0, 1, 2]]
        sensors[sid] = dict(acceleration=acc[:, s], gyroscope=gyro[:, s], orientation=quaternion)
    out = converter.to_native(times, sensors, native)
    return native, out


def orthonormal(matrices):
    """Nearest rotation matrices (a fitted alignment rotation is a rotation already; this removes rounding only)."""
    u, _, vt = np.linalg.svd(matrices)
    fix = np.linalg.det(u @ vt)
    u[..., -1] *= fix[..., None]
    return u @ vt


def stack(per_seed, seeds):
    times = per_seed[0][0]
    pack = lambda key: np.stack([np.stack([sensors[sid][key] for sid in SENSOR_IDS]) for _, sensors in per_seed]).astype(np.float32)
    return dict(times=times, acc=pack('acceleration'), gyro=pack('gyroscope'), orientation=pack('orientation'), seeds=np.array(seeds), sensors=np.array(SENSOR_IDS))


# ----------------------------------------------------------------------------- stage: apply

STATE = {}


def load_raw(scope, kind, row):
    out = {}
    for seed in paths.SEEDS:
        path = raw_path(scope, kind, seed, row['unit'])
        if path.is_file():
            out[seed] = dict(np.load(path))
    return out


def camera_unit(job):
    """B-camera: fixed rotation from the known axes, no recorded IMU."""
    scope, kind, row = job
    target = paths.ROUTES / 'B-camera' / scope / 'imu' / kind / f'{row["unit"]}.npz'
    raws = load_raw(scope, kind, row)
    if target.is_file() or len(raws) < len(paths.SEEDS):
        return row['unit'], 'reused' if target.is_file() else 'incomplete'
    per_seed = [to_units(raw, row, raw['acc'] @ EXTRACTOR_FROM_UP.T, raw['gyro'] @ GYRO_FROM_UP.T, scope) for raw in raws.values()]
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **stack(per_seed, list(raws)))
    return row['unit'], 'written'


def fitted_unit(job):
    """B (own-IMU alignment) and B-folds (fold transforms), both followed by the fold's percentile calibration."""
    scope, kind, row, fold = job
    common.use_upstream()
    from pose_module.imu_alignment.fit import fit_sensor_subject_transforms
    fit = STATE['fit']
    raws = load_raw(scope, kind, row)
    targets = {route: paths.ROUTES / route / scope / 'fitted' / f'fold_{fold}' / kind / f'{row["unit"]}.npz' for route in ['B', 'B-folds']}
    if all(t.is_file() for t in targets.values()):
        return row['unit'], 'reused', {}
    if len(raws) < len(paths.SEEDS):
        return row['unit'], 'incomplete', {}
    reference = fit['reference'][row['task']]
    results, info = {route: [] for route in targets}, dict(unit=row['unit'], fold=fold, lags=[], acc_scale=[], failed=[])
    for seed, raw in raws.items():
        virtual = virtual_sequence(raw, row, 'pooled')
        duration = float(raw['timestamps_sec'][-1])
        try:
            own = fit_sensor_subject_transforms([real_sequence(scope, row, 'pooled', duration)], [virtual], fit['config'])
            acc, gyro, rotation = apply_transforms(virtual, own)
            results['B'].append(to_units(raw, row, calibrate(acc, reference), gyro, scope))
            info['lags'].append([int(c['lag_samples']) for sid in SENSOR_IDS for c in own['pooled', sid].diagnostics['capture_diagnostics']])
            info['acc_scale'].append(np.mean([np.asarray(own['pooled', sid].acc_scale, float) for sid in SENSOR_IDS], axis=0).tolist())
        except Exception as error:
            info['failed'].append(f'seed {seed}: {type(error).__name__}: {error}'[:200])
        acc, gyro, rotation = apply_transforms(virtual, fit['transforms'])
        results['B-folds'].append(to_units(raw, row, calibrate(acc, reference), gyro, scope))
    for route, per_seed in results.items():
        if len(per_seed) == len(raws):
            targets[route].parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(targets[route], **stack(per_seed, list(raws)), fold=fold)
    return row['unit'], 'written' if not info['failed'] else 'B alignment failed', info


def fit_fold(scope, fold, units, kind):
    """Calibration reference and fold transforms from TRAINING participants only."""
    common.use_upstream()
    from pose_module.imu_alignment.fit import fit_sensor_subject_transforms
    train = folds.training_subjects(scope, fold)
    heldout = set(folds.heldout_subjects(scope, fold))
    clips = manifest.load('clips', scope)
    clips = clips[clips.subject.isin(train)]
    if set(clips.subject) & heldout:
        raise RuntimeError('A held-out participant reached the fold fit')
    reference = {}
    for task in sorted(set(clips.task)):
        parts = [real_bank.load(scope, clip_id)['acc'].transpose(1, 0, 2).reshape(-1, 45) for clip_id in clips[clips.task == task].clip_id]
        reference[task] = np.concatenate(parts).astype(np.float64)
    config = alignment_config()
    real, virtual = [], []
    first_seed = paths.SEEDS[0]
    for row in units[units.subject.isin(train)].to_dict('records'):
        path = raw_path(scope, 'windows', first_seed, row['unit']) if kind == 'windows' else raw_path(scope, kind, first_seed, row['unit'])
        if not path.is_file():
            continue
        raw = dict(np.load(path))
        virtual.append(virtual_sequence(raw, row, 'pooled'))
        real.append(real_sequence(scope, row, 'pooled', float(raw['timestamps_sec'][-1])))
    transforms = fit_sensor_subject_transforms(real, virtual, config)
    return dict(reference=reference, config=config, transforms=transforms, train=train, heldout=sorted(heldout), pairs=len(real))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--stage', choices=['raw', 'apply'], required=True)
    parser.add_argument('--kinds', nargs='+', default=['windows'])
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    (paths.STORAGE / 'tmp').mkdir(exist_ok=True)
    layout = layout_file()
    report = {}
    for kind in args.kinds:
        units = unit_table(args.scope, kind)
        if args.stage == 'raw':
            jobs = [(args.scope, kind, seed, row, layout) for seed in paths.SEEDS for row in units.to_dict('records')]
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                results = list(pool.map(raw_unit, jobs, chunksize=4))
            counts = {}
            for _, _, status in results:
                counts[status.split(' ')[0]] = counts.get(status.split(' ')[0], 0) + 1
            failed = [r for r in results if r[2].startswith('FAILED')]
            print(f'{kind}: {len(units)} units x {len(paths.SEEDS)} seeds: {counts}', flush=True)
            for unit, seed, status in failed[:5]:
                print('  ', unit, seed, status[-300:], flush=True)
            report[kind] = dict(units=len(units), counts=counts, failed=[(u, s, t[-200:]) for u, s, t in failed])
            continue
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            camera = list(pool.map(camera_unit, [(args.scope, kind, row) for row in units.to_dict('records')], chunksize=4))
        print(f'{kind}: B-camera {sum(s == "written" for _, s in camera)} written, {sum(s == "reused" for _, s in camera)} reused', flush=True)
        fold_of = folds.fold_of(args.scope)
        infos = []
        for fold in folds.fold_ids(args.scope):
            # windows: only held-out participants; clips: everyone (the classifier arms need every fold)
            selected = units if kind == 'clips' else units[units.subject.map(fold_of) == fold]
            fit_units = unit_table(args.scope, 'windows')
            STATE['fit'] = fit_fold(args.scope, fold, fit_units, 'windows')
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                results = list(pool.map(fitted_unit, [(args.scope, kind, row, fold) for row in selected.to_dict('records')], chunksize=2))
            infos += [info for _, _, info in results if info]
            print(f'{kind} fold {fold}: {len(results)} units, alignment failures {sum(s == "B alignment failed" for _, s, _ in results)}, '
                  f'fold transforms fitted on {STATE["fit"]["pairs"]} training pairs', flush=True)
        report[kind] = dict(units=len(units), infos=infos)
    paths.write_json(paths.RESULTS / 'POSE2IMU' / f'{args.scope}_b5_{args.stage}.json', report)
    print('B5 DONE', flush=True)


if __name__ == '__main__':
    main()
