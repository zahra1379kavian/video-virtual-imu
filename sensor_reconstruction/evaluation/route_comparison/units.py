"""Turn a route's virtual IMU arrays into extractor units and run the frozen extraction on them.

A route stores its virtual IMU as npz stacks (all seeds of one unit in one file):
    times (N,)  acc (S,15,N,3) m/s^2 incl. gravity  gyro (S,15,N,3) rad/s  orientation (S,15,N,4) wxyz  seeds (S,)
in the extractor's sensor frame and already on recorded time stamps. This module writes one unit folder
per seed (`clip.json` + `simulation/simulated_imu.h5`, frozen writer) and extracts features (frozen code).

    <ROUTES>/<route>/<scope>/<source>/<kind>/<unit>.npz
 -> <ROUTES>/<route>/<scope>/units/<tag>/<kind>/seed_<seed>/<unit>/

Run (extractor environment):
    $PY -m route_comparison.units --route A-camera --scope dev --source ../../A/dev/imu --workers 24
    $PY -m route_comparison.units --route A --scope dev --source grounded/fold_1 --tag fold_1 --kinds clips
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import shutil

import numpy as np

from . import converter, harness, manifest, paths

SENSOR_IDS = list(paths.SENSOR_SITES)


def unit_root(route, scope, tag=''):
    root = paths.ROUTES / route / scope / 'units'
    return root / tag if tag else root


def export_stack(job):
    source, target_root, kind, unit, base_folder, route, extra = job
    data = np.load(source)
    if list(data['sensors']) != SENSOR_IDS:
        raise ValueError(f'{source}: sensor order differs from the 15-sensor list')
    base = paths.read_json(paths.Path(base_folder) / 'clip.json')
    written = 0
    for index, seed in enumerate(data['seeds']):
        folder = target_root / kind / f'seed_{int(seed)}' / unit
        if (folder / 'simulation/simulated_imu.h5').is_file():
            continue
        if folder.exists():
            shutil.rmtree(folder)
        sensors = {sid: dict(acceleration=data['acc'][index, s].astype(float), gyroscope=data['gyro'][index, s].astype(float),
                             orientation=data['orientation'][index, s].astype(float)) for s, sid in enumerate(SENSOR_IDS)}
        for values in sensors.values():
            values['orientation'] /= np.linalg.norm(values['orientation'], axis=1, keepdims=True)
        provenance = dict(route=route, unit=unit, kind=kind, seed=int(seed), source=str(source), **extra)
        converter.export_unit(folder, base, data['times'].astype(float), sensors, provenance, edge_guard=0.0,
                              extra=dict(route_kind=kind, route_seed=int(seed)))
        written += 1
    return unit, written


def export_route(route, scope, source, tag, kinds, workers, subjects=None, extra=None):
    """Export every npz stack under `source`; returns the list of unit folders (existing ones are kept)."""
    clips = manifest.load('clips', scope).set_index('clip_id')
    target_root = unit_root(route, scope, tag)
    jobs = []
    for kind in kinds:
        for path in sorted((source / kind).glob('*.npz')):
            unit = path.stem
            clip_id = unit.split('__')[0]
            if clip_id not in clips.index or (subjects is not None and clips.loc[clip_id, 'subject'] not in subjects):
                continue
            jobs.append((path, target_root, kind, unit, clips.loc[clip_id, 'r0_folder'], route, extra or {}))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(export_stack, jobs, chunksize=4))
    print(f'{route}/{scope}/{tag}: {len(jobs)} stacks, {sum(r[1] for r in results)} unit folders written', flush=True)
    return sorted(path.parent for kind in kinds for path in (target_root / kind).glob('seed_*/*/clip.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--route', required=True)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--source', required=True, help='folder with <kind>/<unit>.npz, relative to <ROUTES>/<route>/<scope>')
    parser.add_argument('--tag', default='')
    parser.add_argument('--kinds', nargs='+', default=['clips', 'pieces'])
    parser.add_argument('--heldout-fold', type=int, help='export only the participants held out in this fold')
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--no-extract', action='store_true')
    args = parser.parse_args()
    source = (paths.ROUTES / args.route / args.scope / args.source).resolve()
    subjects = None
    if args.heldout_fold is not None:
        from . import folds
        subjects = set(folds.heldout_subjects(args.scope, args.heldout_fold))
    folders = export_route(args.route, args.scope, source, args.tag, args.kinds, args.workers, subjects)
    if not args.no_extract:
        results = harness.extract_all(folders, args.workers)
        name = 'extraction' + ('_' + args.tag.replace('/', '_') if args.tag else '') + '.json'
        paths.write_json(paths.ROUTES / args.route / args.scope / name, results)


if __name__ == '__main__':
    main()
