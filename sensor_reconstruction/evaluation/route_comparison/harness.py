"""Phase 1, step 4: extraction and pooling exactly as in the main report.

Every unit folder (a whole clip, an A piece or a B window) holds `clip.json` and
`simulation/simulated_imu.h5`. The frozen modules do the rest, unchanged:

    compare_pilot            real + virtual features on the identical recorded interval
    report_pilot.report      participant pooling and the five primary features
    finish_study.secondary   chair-rise, TUG and sway agreement
    classify_reconstruction  frozen A/B/C classifier arms (evaluation participants only)

Usage (from the VSMP_IMU folder, extractor environment):
    $PY -m route_comparison.harness extract --route R0_check --scope dev --workers 24
    $PY -m route_comparison.harness pool    --route R0_check --scope dev
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
import time

from . import paths


def route_root(route, scope):
    return paths.ROUTES / route / scope


def unit_folder(route, scope, group, unit_id):
    """group: 'clips' (whole clip), 'pieces' or 'windows', optionally with a seed, e.g. 'clips/seed_20261110'."""
    return route_root(route, scope) / group / unit_id


def unit_folders(route, scope, group):
    return sorted(path.parent for path in (route_root(route, scope) / group).glob('*/clip.json'))


def extract_unit(folder, redo=False):
    """Run the frozen comparison on one unit as its own process, the way R0's batch did."""
    folder = Path(folder)
    done = folder / 'comparison/report.json'
    if done.is_file() and not redo:
        return dict(folder=str(folder), status='reused')
    if (folder / 'comparison').exists():
        shutil.rmtree(folder / 'comparison')
    environment = os.environ | dict(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
    command = [str(paths.PY_EXTRACT), '-m', 'reconstruct_sensors_by_camera.compare_pilot', str(folder)]
    started = time.time()
    with (folder / 'compare_pilot.log').open('w') as log:
        completed = subprocess.run(command, cwd=paths.FROZEN, env=environment, stdout=log, stderr=subprocess.STDOUT)
    status = 'completed' if completed.returncode == 0 and done.is_file() else 'failed'
    return dict(folder=str(folder), status=status, seconds=round(time.time() - started, 1))


def extract_all(folders, workers=24, redo=False):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda folder: extract_unit(folder, redo), folders))
    failed = [r for r in results if r['status'] == 'failed']
    print(f'extracted {len(results) - len(failed)}/{len(results)} units; {len(failed)} failed', flush=True)
    for row in failed[:20]:
        print('  FAILED', row['folder'], flush=True)
    return results


def pool(folders, output, scope, classify=True):
    """Participant pooling, secondary agreement and (evaluation only) the frozen classifier arms."""
    paths.use_frozen_project()
    from sensor_reconstruction import common, finish_study
    from sensor_reconstruction.classify_reconstruction import compare
    from sensor_reconstruction.report_pilot import agreement, report

    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    report([Path(f) for f in folders], output / 'report', 'pilot' if scope == 'dev' else 'main')
    secondary = finish_study.secondary(output, common, agreement)
    results = dict(primary=paths.read_json(output / 'report/summary.json')['primary'], secondary=secondary)
    if classify and scope == 'eval':
        compare(output / 'report/primary_by_participant.csv', paths.MAIN / 'cohort_reference.csv', output / 'classification')
        results['classification'] = paths.read_json(output / 'classification/results.json')
    paths.write_json(output / 'pooled.json', results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['extract', 'pool'])
    parser.add_argument('--route', required=True)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--group', default='clips')
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--redo', action='store_true')
    args = parser.parse_args()
    folders = unit_folders(args.route, args.scope, args.group)
    if not folders:
        raise SystemExit('No unit folders for this route, scope and group')
    if args.action == 'extract':
        results = extract_all(folders, args.workers, args.redo)
        paths.write_json(route_root(args.route, args.scope) / (args.group.replace('/', '_') + '_extraction.json'), results)
        raise SystemExit(int(any(r['status'] == 'failed' for r in results)))
    pool(folders, route_root(args.route, args.scope) / (args.group.replace('/', '_') + '_pooled'), args.scope)


if __name__ == '__main__':
    main()
