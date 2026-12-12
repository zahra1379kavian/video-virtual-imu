"""Run independently reviewed pilot clips with bounded GPU workers and per-stage logs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import HERE, PROJECT, sha256, write_json
from .pilot import PILOTS


def stage_ready(folder, stage):
    paths = {'recover': 'gvhmr/status.json', 'virtual_imu': 'simulation/provenance.json', 'compare_pilot': 'comparison/report.json'}
    if stage == 'review_pilot':
        return all((folder / name).is_file() for name in ['world_review.png', 'overlay_review.png', 'comparison/signals.png'])
    path = folder / paths[stage]
    if not path.is_file():
        return False
    report = json.loads(path.read_text())
    result = folder / 'gvhmr/hmr4d_results.pt'
    if stage == 'recover':
        return report.get('recovery_completed') is True and result.is_file() and report.get('result_sha256') == sha256(result) and report.get('source_timing_sha256') == sha256(folder / 'timing.npz')
    simulation = folder / 'simulation/simulated_imu.h5'
    if stage == 'virtual_imu':
        return simulation.is_file() and report.get('result_sha256') == sha256(result) and report.get('timing_sha256') == sha256(folder / 'timing.npz')
    clip = json.loads((folder / 'clip.json').read_text())
    return all((folder / 'comparison' / name).is_file() for name in ['signal_comparison.csv', 'feature_comparison.csv']) and report.get('simulated_sha256') == sha256(simulation) and report.get('real_sha256') == sha256(clip['aligned'])


def run_worker(clips, gpu, render, scope='pilot'):
    results = []
    environment = os.environ | dict(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
    stages = [('recover', 'gvhmr/status.json'), ('virtual_imu', 'simulation/provenance.json'), ('compare_pilot', 'comparison/report.json')]
    if render:
        stages.append(('review_pilot', 'world_review.png'))
    for folder in clips:
        metadata = json.loads((folder / 'clip.json').read_text())
        if (scope == 'pilot') != (metadata['subject'] in PILOTS):
            raise ValueError('The runner scope must match the locked participant cohort')
        if scope == 'main':
            from .study import validate_procedure
            validate_procedure(folder.parent)
        report = dict(clip=str(folder), subject=metadata['subject'], task=metadata['task'], gpu=gpu, stages=[], status='running')
        started = time.monotonic()
        for stage, completed in stages:
            if stage_ready(folder, stage):
                report['stages'].append(dict(stage=stage, status='reused_existing_output'))
                continue
            if stage in ['virtual_imu', 'compare_pilot']:
                directory = folder / ('simulation' if stage == 'virtual_imu' else 'comparison')
                if directory.exists():
                    directory.rename(directory.with_name(directory.name + '_superseded_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')))
            print(f'{folder.name}: {stage} on GPU {gpu}', flush=True)
            with (folder / f'{stage}.log').open('w') as log:
                result = subprocess.run([sys.executable, '-m', 'reconstruct_sensors_by_camera.' + stage, str(folder)], cwd=PROJECT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            report['stages'].append(dict(stage=stage, returncode=result.returncode, log=str(folder / f'{stage}.log')))
            if result.returncode:
                report['status'] = 'failed_' + stage
                break
        else:
            report['status'] = 'completed_pending_scientific_review'
        report['elapsed_s'] = time.monotonic() - started
        write_json(folder / 'run_status.json', report)
        results.append(report)
        print(f'{folder.name}: {report["status"]}', flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clips', type=Path, nargs='+')
    parser.add_argument('--gpus', default='0')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    clips = [p.resolve() for p in args.clips]
    if len(set(clips)) != len(clips):
        raise ValueError('A clip must have exactly one writer')
    gpus = [int(value) for value in args.gpus.split(',')]
    if len(set(gpus)) != len(gpus):
        raise ValueError('Use one worker per GPU')
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(run_worker, clips[index::len(gpus)], gpu, args.render) for index, gpu in enumerate(gpus)]
        reports = [row for future in futures for row in future.result()]
    code = {p.name: sha256(p) for p in HERE.glob('*.py')}
    write_json(args.report, dict(clips=reports, code_sha256=code, pilot_subjects=sorted(PILOTS)))
    raise SystemExit(int(any(row['status'].startswith('failed') for row in reports)))


if __name__ == '__main__':
    main()
