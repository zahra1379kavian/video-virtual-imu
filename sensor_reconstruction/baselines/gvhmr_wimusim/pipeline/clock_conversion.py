"""Reuse recovered frames while converting camera time into the existing reference clock."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .common import HERE, PROJECT, sha256, write_json
from .pilot import PILOTS
from .run_pilot import stage_ready


def clock_mapping(clip, clocks):
    reference, camera = clip['reference_camera'], clip['camera']
    if reference == camera:
        return dict(offset_s=0., uncertainty_bound_s=0., method='Same camera as the existing alignedData reference', source_camera=camera, reference_camera=reference, imu_signals_used=False, clock_records={})
    records, identities = [], {}
    for selected in [camera, reference]:
        key = '_'.join([clip['subject'], clip['task'], clip['condition'], selected])
        path = clocks / key / 'clock.json'
        value = json.loads(path.read_text())
        if value['status'] != 'accepted' or value['code_sha256'] != sha256(HERE / 'Code/GVHMR_WIMUSim/pipeline/clock_overlay.py'):
            raise ValueError('No accepted clock calibration from the fixed reader: ' + key)
        if selected == camera and value['video_sha256'] != clip['input_sha256'][clip['source_video']]:
            raise ValueError('Clock calibration uses a different source video')
        records.append(value)
        identities[str(path)] = sha256(path)
    offset = records[0]['clock_origin_epoch_s'] - records[1]['clock_origin_epoch_s']
    uncertainty = sum(value['uncertainty_bound_s'] for value in records)
    if abs(offset) > 5 or uncertainty > .100001:
        raise ValueError('Camera clock offset or uncertainty exceeds the fixed input-QC limits')
    return dict(offset_s=offset, uncertainty_bound_s=uncertainty, method='Median recorder-display tick origins; reference_time = camera_time + source_origin - reference_origin', source_camera=camera, reference_camera=reference, imu_signals_used=False, model_or_feature_outcomes_used=False, clock_records=identities, clock_origins_epoch_s=[value['clock_origin_epoch_s'] for value in records], interpretation='Uses the common recorder display as a clock reference; not an independent exposure/IMU synchronization experiment')


def shift_timing(values, offset):
    shifted = dict(values)
    shifted['model_timestamps'] = values['model_timestamps'] + offset
    if not np.allclose(np.diff(shifted['model_timestamps']), np.diff(values['model_timestamps']), atol=1e-10, rtol=0):
        raise ValueError('Clock conversion changed relative frame timing')
    return shifted


def prepare(source, output, clocks, scope):
    clip = json.loads((source / 'clip.json').read_text())
    if (scope == 'pilot') != (clip['subject'] in PILOTS):
        raise ValueError('Pilot and main-evaluation participants must remain separate')
    if scope == 'main':
        from .study import validate_procedure
        validate_procedure(output)
    mapping = clock_mapping(clip, clocks)
    result = source / 'gvhmr/hmr4d_results.pt'
    recovered = json.loads((source / 'gvhmr/status.json').read_text())
    if not recovered.get('recovery_completed') or recovered['result_sha256'] != sha256(result) or recovered['source_timing_sha256'] != sha256(source / 'timing.npz'):
        raise ValueError('Source recovery receipt does not match its movement and frame timing')
    if sha256(source / 'input.mp4') != clip['clip_sha256'] or sha256(source / 'timing.npz') != clip['timing_sha256']:
        raise ValueError('Source clip or decoded timing changed')
    folder = output / source.name
    if (folder / 'clock_conversion.json').exists():
        previous = json.loads((folder / 'clock_conversion.json').read_text())
        if previous['mapping'] != mapping or previous['source_result_sha256'] != recovered['result_sha256']:
            raise ValueError('Existing conversion belongs to different clocks or recovered movement')
        return folder
    if folder.exists():
        folder.rename(folder.with_name(folder.name + '_incomplete_' + datetime.now(timezone.utc).strftime('%H%M%S%f')))
    folder.mkdir(parents=True)
    for name in ['input.mp4', 'gvhmr', 'input_review.png', 'overlay_review.png', 'world_review.png']:
        if (source / name).exists():
            (folder / name).symlink_to(source / name, target_is_directory=(source / name).is_dir())
    values = dict(np.load(source / 'timing.npz'))
    np.savez_compressed(folder / 'timing.npz', **shift_timing(values, mapping['offset_s']))
    camera_interval = clip['model_interval_s']
    clip.update(input=str(folder / 'input.mp4'), source_recovery_clip=str(source), camera_model_interval_s=camera_interval, model_interval_s=[value + mapping['offset_s'] for value in camera_interval], model_clock='existing alignedData reference-camera video PTS', source_decoded_clock='original source-camera video PTS', clock_conversion=mapping, original_timing_sha256=clip['timing_sha256'], timing_sha256=sha256(folder / 'timing.npz'), recovery_reused_without_modifying_frames=True)
    if scope == 'main':
        clip['procedure_sha256'] = sha256(output / 'procedure_lock.json')
    write_json(folder / 'clip.json', clip)
    receipt = dict(mapping=mapping, source_clip=str(source), source_clip_sha256=clip['clip_sha256'], source_timing_sha256=clip['original_timing_sha256'], converted_timing_sha256=clip['timing_sha256'], source_result_sha256=recovered['result_sha256'], body_recovery_reused=True, reason='GVHMR consumes the same ordered frames at 30 Hz; only the absolute output clock is translated', camera_review_figures='Reused overlays/world snapshots retain source-camera timestamp labels; new signal plots use the aligned reference clock', original_alignedData_changed=False, source_code_sha256=sha256(Path(__file__)))
    write_json(folder / 'clock_conversion.json', receipt)
    write_json(folder / 'review_manifest.json', dict(method='Reuse the reviewed camera overlays and world paths, with original camera timestamp labels; regenerate native-reference-clock signal plots', source=str(source), full_video_rendered=False, metric_distance_independently_validated=False))
    return folder


def process(source, output, clocks, scope):
    folder = output / source.name
    report = dict(clip=str(folder), source_clip=str(source), status='running', stages=[])
    try:
        folder = prepare(source, output, clocks, scope)
        clip = json.loads((folder / 'clip.json').read_text())
        report.update(subject=clip['subject'], task=clip['task'], condition=clip['condition'])
        environment = os.environ | dict(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
        for module in ['virtual_imu', 'compare_pilot', 'signal_plot']:
            ready = (folder / 'comparison/signals.png').is_file() if module == 'signal_plot' else stage_ready(folder, module)
            if ready:
                report['stages'].append(dict(stage=module, status='reused_existing_output'))
                continue
            if module in ['virtual_imu', 'compare_pilot']:
                directory = folder / ('simulation' if module == 'virtual_imu' else 'comparison')
                if directory.exists():
                    directory.rename(directory.with_name(directory.name + '_superseded_' + datetime.now(timezone.utc).strftime('%H%M%S%f')))
            command = [sys.executable, '-m', 'reconstruct_sensors_by_camera.' + module, str(folder)]
            if module == 'signal_plot':
                command = [sys.executable, '-m', 'reconstruct_sensors_by_camera.clock_conversion', 'plot', '--clip', str(folder)]
            with (folder / (module + '.log')).open('w') as log:
                completed = subprocess.run(command, cwd=PROJECT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            report['stages'].append(dict(stage=module, returncode=completed.returncode))
            if completed.returncode:
                raise RuntimeError('Failed ' + module + '; inspect its per-clip log')
        report['status'] = 'completed_pending_scientific_review'
    except Exception as error:
        report.update(status='failed_clock_conversion_or_extraction', error=repr(error))
    if folder.exists():
        write_json(folder / 'run_status.json', report)
    write_json(output / (source.name + '_processing.json'), report)
    print(source.name, report['status'], report.get('error', ''), flush=True)
    return report


def run(clips, output, clocks, workers, scope):
    output.mkdir(parents=True, exist_ok=True)
    if len({path.resolve() for path in clips}) != len(clips):
        raise ValueError('A source clip must have exactly one writer')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda path: process(path.resolve(), output, clocks, scope), clips))
    converted = sorted(str(path.parent) for path in output.glob('Sub*/clip.json'))
    write_json(output / ('pilot_clips.json' if scope == 'pilot' else 'main_clips.json'), converted)
    value = dict(source_clips=[str(path.resolve()) for path in clips], results=results, code_sha256=sha256(Path(__file__)))
    if scope == 'main':
        value['procedure_sha256'] = sha256(output / 'procedure_lock.json')
    write_json(output / 'clock_conversion_run.json', value)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run', 'plot'])
    parser.add_argument('--clips', type=Path)
    parser.add_argument('--clip', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--clocks', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--scope', choices=['pilot', 'main'], default='pilot')
    args = parser.parse_args()
    if args.action == 'plot':
        from .review_pilot import plot_signals
        plot_signals(args.clip.resolve())
    else:
        results = run([Path(value) for value in json.loads(args.clips.read_text())], args.output.resolve(), args.clocks.resolve(), args.workers, args.scope)
        raise SystemExit(int(any(row['status'] != 'completed_pending_scientific_review' for row in results)))


if __name__ == '__main__':
    main()
