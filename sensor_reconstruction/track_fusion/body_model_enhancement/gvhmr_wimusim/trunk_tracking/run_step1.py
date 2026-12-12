"""Resume the complete step-1 study with one writer per tracker/view and a development lock."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

from . import step1


def stage(name, commands):
    logs = step1.HERE / 'logs/step1'
    logs.mkdir(parents=True, exist_ok=True)
    step1.write_json(step1.RESULTS / 'run_status.json', dict(stage=name, status='running', updated_utc=datetime.now(timezone.utc).isoformat(), commands=commands))
    children, handles = [], []
    for index, command in enumerate(commands):
        handle = (logs / f'{name}_{index}.log').open('a')
        handle.write('\n' + datetime.now(timezone.utc).isoformat() + '\n')
        handle.flush()
        environment = os.environ | dict(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', PYTHONUNBUFFERED='1')
        children.append(subprocess.Popen(command, cwd=step1.PROJECT, env=environment, stdout=handle, stderr=subprocess.STDOUT))
        handles.append(handle)
    codes = [child.wait() for child in children]
    for handle in handles:
        handle.close()
    if any(codes):
        step1.write_json(step1.RESULTS / 'run_status.json', dict(stage=name, status='failed', returncodes=codes))
        raise RuntimeError(f'{name} failed; inspect logs/step1/{name}_*.log')
    print(name + ' finished', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrate-clocks', action='store_true')
    args = parser.parse_args()
    step1.RESULTS.mkdir(parents=True, exist_ok=True)
    python = sys.executable
    module = 'reconstruct_sensors_by_camera.enhanced_virtual_imu.plan1.step1'
    if not (step1.RESULTS / 'procedure_lock.json').exists():
        if args.calibrate_clocks:
            stage('prepare_clocks', [[python, '-m', module, 'prepare']])
            clock_python = str(step1.STORAGE / 'envs/clock_ocr/bin/python')
            command = [clock_python, '-m', 'reconstruct_sensors_by_camera.clock_overlay', '--jobs', str(step1.RESULTS / 'clock_jobs.json'), '--output', str(step1.OUT / 'clocks'), '--workers', '6']
            stage('clocks', [command])
        stage('prepare', [[python, '-m', module, 'prepare']])
        stage('tests', [[python, '-m', 'unittest', 'reconstruct_sensors_by_camera.enhanced_virtual_imu.plan1.test_step1', '-v']])
    else:
        step1.validate_lock()
    for scope in ['dev', 'eval']:
        commands = [[python, '-m', module, 'run', '--scope', scope, '--tracker', tracker, '--workers', '4'] for tracker in ['lk', 'keypoints']]
        for shard in range(2):
            commands.append([python, '-m', module, 'run', '--scope', scope, '--tracker', 'cotracker', '--device', f'cuda:{shard}', '--shard', str(shard), '--shards', '2'])
        stage(scope, commands)
        stage(scope + '_report', [[python, '-m', module, 'report']])
        if scope == 'dev':
            stage('lock', [[python, '-m', module, 'lock']])
    gates = step1.read_json(step1.RESULTS / 'gate.json')['gates']
    original = [gate for gate in gates if gate['scope'] == 'all' and gate['tracker'] in ['lk', 'cotracker']]
    if len(original) == 2 and all(gate['status'] == 'fail' for gate in original):
        commands = [[python, '-m', module, 'run', '--scope', scope, '--tracker', 'phase', '--workers', '4'] for scope in ['dev', 'eval']]
        stage('phase', commands)
        stage('phase_report', [[python, '-m', module, 'report']])
    stage('figures', [[python, '-m', 'reconstruct_sensors_by_camera.enhanced_virtual_imu.plan1.plot_step1']])
    step1.write_json(step1.RESULTS / 'run_status.json', dict(stage='finished', status='completed', updated_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
