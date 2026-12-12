"""A9 job (CPU): fit the real-IMU steps on the training participants of one fold and apply them.

For fold k (training participants = everyone outside fold k; `route_comparison.folds`):
  targets      D_stat / D_rank from the training participants' recorded 2 s windows, per sensor and task
  convention   one of the 96 axis/sign/gravity conventions per sensor
  eta          bounded CEM per generated unit (piece or joined clip), seed and sensor
  rank maps    per sensor, task and channel; synthetic side = the training participants' pieces after eta

Saved (float32):
  outputs/A/<scope>/grounded/fold_<k>/clips/<clip_id>.npz     all participants  (classifier arms need every fold)
  outputs/A/<scope>/grounded/fold_<k>/pieces/<part_id>.npz    held-out participants only
  results/method_a/<scope>_grounding_fold_<k>.json            convention report, losses, noise levels

Run:  $PY -m method_a.run_grounding --scope dev --workers 26          (any environment with numpy/scipy)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from sensor_reconstruction.evaluation.route_comparison import folds, manifest, paths, real_bank

from . import grounding as g

SENSOR_IDS = list(paths.SENSOR_SITES)
TASKS = ['walk', 'turn_360', 'sit_to_stand', 'tug', 'sway']
FIT = {}                                                    # filled before the worker pool starts (inherited by fork)
ROUTE = ['A']                                               # source of the simulated IMU: 'A' or 'A-text'; set in main()
OUT = ['A']                                                 # output route: 'A' (convention chosen from data) or 'A-known'


def stable_seed(*parts):
    return int(hashlib.sha1('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16)


def gravity_in_sensor(orientation):
    """(..., N, 4) wxyz sensor-to-world (Z up) -> what a resting accelerometer would read, (..., N, 3)."""
    shape = orientation.shape[:-1]
    matrices = Rotation.from_quat(orientation.reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix()
    return (matrices[:, 2, :] * g.GRAVITY).reshape(*shape, 3)


def fit_targets(scope, fold):
    """Everything that is estimated from recorded IMU. Only training participants are read."""
    train = folds.training_subjects(scope, fold)
    heldout = set(folds.heldout_subjects(scope, fold))
    if heldout & set(train):
        raise RuntimeError('A held-out participant is in the training list')
    targets, d_rank, noise, windows_used = {}, {}, {}, {}
    for s, sid in enumerate(SENSOR_IDS):
        quiet = {}
        for task in TASKS:
            windows, owners = real_bank.training_windows(scope, train, task, s)
            if set(owners) & heldout:
                raise RuntimeError('Recorded windows of a held-out participant reached the fit')
            d_stat, d_rest = g.split_windows(windows, stable_seed('split', scope, fold, sid, task))
            targets[s, task] = g.stat_target(d_stat)
            d_rank[s, task] = d_rest.reshape(-1, 6)
            windows_used[sid, task] = (len(d_stat), len(d_rest))
            if task == 'sway':
                owners = np.array(owners)
                quiet = {subject: windows[owners == subject] for subject in sorted(set(owners))}
        noise[s] = g.nominal_noise(quiet)
    return dict(scope=scope, fold=fold, train=train, heldout=sorted(heldout), targets=targets, d_rank=d_rank, noise=noise, windows_used=windows_used)


def load_unit(scope, kind, name):
    data = np.load(paths.ROUTES / ROUTE[0] / scope / 'imu' / kind / f'{name}.npz')
    return dict(times=data['times'], acc=data['acc'].astype(float), gyro=data['gyro'].astype(float), orientation=data['orientation'].astype(float), seeds=data['seeds'])


def fit_conventions(fit, pieces, limit=6000):
    """One convention per sensor from pooled synthetic samples of the training participants (first seed of each piece)."""
    train = pieces[pieces.subject.isin(fit['train'])]
    pooled = {task: [] for task in TASKS}
    for row in train.itertuples():
        unit = load_unit(fit['scope'], 'pieces', row.part_id)
        pooled[row.task].append((np.concatenate([unit['acc'][0], unit['gyro'][0]], axis=-1), gravity_in_sensor(unit['orientation'][0])))
    chosen, report = {}, {}
    for s, sid in enumerate(SENSOR_IDS):
        synthetic, gravity = {}, {}
        for task in TASKS:
            if not pooled[task]:
                continue
            signal = np.concatenate([item[0][s] for item in pooled[task]])
            grav = np.concatenate([item[1][s] for item in pooled[task]])
            step = max(1, len(signal) // limit)                      # keep whole 2 s windows: thin by taking every step-th window
            keep = (np.arange(len(signal)) // g.WINDOW) % step == 0
            synthetic[task], gravity[task] = signal[keep], grav[keep]
        chosen[s], info = g.choose_convention(synthetic, gravity, {task: fit['targets'][s, task] for task in synthetic})
        report[sid] = info | dict(order=list(chosen[s]['order']), signs=list(chosen[s]['signs']), gravity=chosen[s]['gravity'])
    return chosen, report


def eta_unit(job):
    """Simulation-in-the-loop for one unit: every seed and sensor. Returns signals before rank grounding."""
    kind, name, task = job
    fit = FIT['fit']
    unit = load_unit(fit['scope'], kind, name)
    seeds, sensors, samples = unit['acc'].shape[:3]
    aligned = np.zeros((seeds, sensors, samples, 6), np.float32)
    etas = np.zeros((seeds, sensors, 11))
    losses = np.zeros((seeds, sensors, 2))
    gravity = gravity_in_sensor(unit['orientation'])
    for seed in range(seeds):
        for s in range(sensors):
            signal = np.concatenate([unit['acc'][seed, s], unit['gyro'][seed, s]], axis=-1)
            eta, final, info = g.fit_eta(signal, gravity[seed, s], fit['conventions'][s], fit['targets'][s, task], fit['noise'][s],
                                         stable_seed('eta', fit['scope'], fit['fold'], name, seed, s))
            aligned[seed, s], etas[seed, s], losses[seed, s] = final, eta, (info['loss_start'], info['loss_end'])
    return kind, name, aligned, etas, losses


def grounded_orientation(orientation, etas, conventions):
    """Sensor orientation after the fitted mounting offset and axis convention (kept when the convention is a rotation)."""
    out = np.empty_like(orientation)
    for seed in range(orientation.shape[0]):
        for s in range(orientation.shape[1]):
            base = Rotation.from_quat(orientation[seed, s][:, [1, 2, 3, 0]])
            offset = Rotation.from_euler('xyz', etas[seed, s, :3], degrees=True)
            matrix = conventions[s]['matrix']
            turned = base * offset
            if np.linalg.det(matrix) > 0:
                turned = turned * Rotation.from_matrix(matrix.T)
            out[seed, s] = turned.as_quat()[:, [3, 0, 1, 2]]
    return out


def run_fold(scope, fold, workers):
    pieces = manifest.load('a_pieces', scope)
    clips = manifest.load('clips', scope)
    base = paths.ROUTES / ROUTE[0] / scope
    pieces = pieces[[(base / 'imu/pieces' / f'{p}.npz').is_file() for p in pieces.part_id]]
    clips = clips[[(base / 'imu/clips' / f'{c}.npz').is_file() for c in clips.clip_id]]
    fit = fit_targets(scope, fold)
    fit['conventions'], convention_report = fit_conventions(fit, pieces)
    if OUT[0].endswith('-known'):          # labelled variant: the axis convention is set to the known one instead of chosen from data
        known = next(c for c in g.conventions() if all(c[k] == g.KNOWN_CONVENTION[k] for k in g.KNOWN_CONVENTION))
        fit['conventions'] = {s: known for s in fit['conventions']}
    FIT['fit'] = fit
    jobs = [('pieces', row.part_id, row.task) for row in pieces.itertuples()] + [('clips', row.clip_id, row.task) for row in clips.itertuples()]
    task_of = {(kind, name): task for kind, name, task in jobs}
    subject_of = {('pieces', r.part_id): r.subject for r in pieces.itertuples()} | {('clips', r.clip_id): r.subject for r in clips.itertuples()}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = {(kind, name): (aligned, etas, losses) for kind, name, aligned, etas, losses in pool.map(eta_unit, jobs, chunksize=2)}
    # Rank maps: synthetic side = training participants' pieces after eta (all seeds); real side = D_rank.
    maps = {}
    for s in range(len(SENSOR_IDS)):
        for task in TASKS:
            synthetic = [results[key][0][:, s].reshape(-1, 6) for key in results
                         if key[0] == 'pieces' and task_of[key] == task and subject_of[key] in fit['train']]
            if synthetic and len(fit['d_rank'][s, task]):
                maps[s, task] = g.RankMap(np.concatenate(synthetic), fit['d_rank'][s, task])
    heldout = set(fit['heldout'])
    loss_rows = []
    for (kind, name), (aligned, etas, losses) in results.items():
        task, subject = task_of[kind, name], subject_of[kind, name]
        loss_rows.append(dict(kind=kind, unit=name, subject=subject, task=task, heldout=subject in heldout,
                              loss_start=float(losses[..., 0].mean()), loss_end=float(losses[..., 1].mean()),
                              mean_abs_angle_deg=float(np.abs(etas[..., :3]).mean()), mean_noise_scale=float(etas[..., 9:].mean())))
        if kind == 'pieces' and subject not in heldout:
            continue                                                    # training pieces only feed the rank maps
        unit = load_unit(scope, kind, name)
        final = np.stack([maps[s, task](aligned[:, s].astype(float)) if (s, task) in maps else aligned[:, s] for s in range(len(SENSOR_IDS))], axis=1)
        target = paths.ROUTES / OUT[0] / scope / 'grounded' / f'fold_{fold}' / kind / f'{name}.npz'
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, times=unit['times'], acc=final[..., :3].astype(np.float32), gyro=final[..., 3:].astype(np.float32),
                            orientation=grounded_orientation(unit['orientation'], etas, fit['conventions']).astype(np.float32),
                            seeds=unit['seeds'], sensors=np.array(SENSOR_IDS), eta=etas, fold=fold, heldout=subject in heldout)
    import pandas as pd
    table = pd.DataFrame(loss_rows)
    report = dict(route=OUT[0], motion_and_imu_from=ROUTE[0], convention='known (set)' if OUT[0].endswith('-known') else 'chosen from D_stat', scope=scope, fold=fold, training_participants=fit['train'], heldout_participants=fit['heldout'],
                  units=len(results), conventions=convention_report,
                  sensors_with_known_convention=int(sum(v['equals_known_convention'] for v in convention_report.values())),
                  nominal_noise={sid: dict(acc_m_s2=float(fit['noise'][s][0]), gyro_rad_s=float(fit['noise'][s][1])) for s, sid in enumerate(SENSOR_IDS)},
                  real_windows_stat_rank={f'{sid}|{task}': list(v) for (sid, task), v in fit['windows_used'].items()},
                  loss_start_mean=float(table.loss_start.mean()), loss_end_mean=float(table.loss_end.mean()),
                  loss_by_task={task: dict(start=float(part.loss_start.mean()), end=float(part.loss_end.mean())) for task, part in table.groupby('task')},
                  settings=dict(cem=g.CEM, bounds={k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in g.BOUNDS.items()},
                                initial_std=g.INITIAL_STD, weights=g.WEIGHTS, bands_hz=g.BANDS, lags=g.LAGS, window_samples=g.WINDOW))
    output = paths.RESULTS / 'method_a'
    output.mkdir(parents=True, exist_ok=True)
    paths.write_json(output / f'{scope}_{OUT[0]}_grounding_fold_{fold}.json', report)
    table.to_csv(output / f'{scope}_{OUT[0]}_grounding_fold_{fold}_units.csv', index=False)
    print(f'fold {fold}: {len(results)} units, known convention chosen for {report["sensors_with_known_convention"]}/15 sensors, '
          f'loss {report["loss_start_mean"]:.3f} -> {report["loss_end_mean"]:.3f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--route', choices=['A', 'A-text'], default='A')
    parser.add_argument('--known-convention', action='store_true', help='variant A-known: set the known axis convention instead of choosing it')
    parser.add_argument('--folds', type=int, nargs='*')
    parser.add_argument('--workers', type=int, default=26)
    args = parser.parse_args()
    ROUTE[0] = args.route
    OUT[0] = args.route + ('-known' if args.known_convention else '')
    for fold in args.folds or folds.fold_ids(args.scope):
        run_fold(args.scope, fold, args.workers)
    print('GROUNDING DONE', flush=True)


if __name__ == '__main__':
    main()
