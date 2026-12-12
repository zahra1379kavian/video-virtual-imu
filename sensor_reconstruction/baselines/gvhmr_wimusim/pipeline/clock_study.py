"""Freeze the pilot clock amendment and finish the held-out reconstruction study."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from .common import PROJECT, sha256, write_csv, write_json
from .finish_study import finish, read_json, status
from .pilot import PILOTS


MANIFEST = 'run_walk_turn_360_sit_to_stand_tug_sway.json'
ADDITIONS = ['clock_overlay.py', 'clock_conversion.py', 'test_clock_conversion.py', 'clock_study.py', 'test_clock_study.py', 'finish_study.py', 'retry_boundaries.py']


def freeze(output, source, pilot, development, clocks):
    original = read_json(source / 'procedure_lock.json')
    report, review = [read_json(pilot / name) for name in ['report/summary.json', 'review_receipt.json']]
    if set(report['participants']) != set(PILOTS) or report['comparisons_complete'] != 40 or not review['all_task_conditions_reviewed']:
        raise ValueError('Complete and review the 40 pilot comparisons before freezing')
    if not (pilot / 'all_checks.log').read_text().rstrip().endswith('OK'):
        raise ValueError('The development test suite must pass')
    output.mkdir(exist_ok=True, parents=True)
    if (output / 'procedure_lock.json').exists():
        raise ValueError('The amended procedure is already frozen; do not overwrite it')
    destination = output / 'frozen_project'
    destination.mkdir(exist_ok=False)
    identities = {}
    sources = {name: Path(original['frozen_project']) / name for name in original['code_sha256']}
    sources.update({'reconstruct_sensors_by_camera/' + name: development / 'reconstruct_sensors_by_camera' / name for name in ADDITIONS})
    dictionary = 'data_information/moveo_metric_data_dictionary.csv'
    sources[dictionary] = development / dictionary
    for name, path in sorted(sources.items()):
        before = sha256(path)
        if name in original['code_sha256'] and before != original['code_sha256'][name]:
            raise ValueError('Original frozen source changed: ' + name)
        target = destination / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path, target)
        if sha256(path) != before or sha256(target) != before:
            raise ValueError('Source changed while freezing: ' + name)
        identities[name] = before
    for name in ['clock_conversion.py', 'clock_overlay.py']:
        expected = review['clock_code_sha256'][name]
        if identities['reconstruct_sensors_by_camera/' + name] != expected:
            raise ValueError('The clock implementation differs from the reviewed pilots')
    package = destination / 'reconstruct_sensors_by_camera'
    for name in ['vendor', 'outputs']:
        (package / name).symlink_to(Path(original['frozen_project']) / 'reconstruct_sensors_by_camera' / name, target_is_directory=True)
    for name in ['cohort_lock.json', 'task_inventory.csv', 'environment.lock.txt', 'checkpoint_sources.json', 'body_model_sources.json', 'input_boundary_correction.json']:
        shutil.copyfile(source / name, output / name)
    shutil.copyfile(clocks.parent / 'clock_environment.lock.txt', output / 'clock_environment.lock.txt')
    shutil.copyfile(clocks / 'ocr_provenance.json', output / 'ocr_provenance.json')
    cohort = package / 'Results/GVHMR_WIMUSim/runs/preprocessed_all/snapshot/cohort.csv'
    shutil.copyfile(cohort, output / 'cohort_reference.csv')
    lock = original | dict(version=2, frozen_utc=datetime.now(timezone.utc).isoformat(), frozen_project=str(destination), source_output=str(source), source_procedure_sha256=sha256(source / 'procedure_lock.json'), pilot_output=str(pilot), pilot_report_sha256=sha256(pilot / 'report/summary.json'), pilot_review_sha256=sha256(pilot / 'review_receipt.json'), code_sha256=identities, limitations=review['limitations'])
    lock['amendment'] = dict(reason='Pilot recorder clocks disproved identity time mapping between some preprocessed camera views', development='Five pilots only; main-cohort feature agreement and classifier outcomes were not inspected for tuning', reusable_body_recovery='Original main body recovery was already running; ordered input frames, GVHMR settings and relative frame times are unchanged', preserved=['Original body-recovery procedure and receipts', 'Original real alignedData files', 'View-selection rules', 'WIMUSim parameters and nominal sensor locations', 'Native extractor and phase functions', 'Primary endpoints and classifier settings'], packaging='Restored the already snapshotted data dictionary needed by the full regression suite')
    lock['camera_clock'] = dict(method='Video-only recorder-display tick origins; reference_time = camera_time + source_origin - reference_origin', reference='Existing alignedData reference-camera clock', input_qc=dict(windows=3, window_seconds=3, minimum_ticks=4, minimum_windows=2, maximum_origin_range_s=.08, minimum_read_fraction=.8, minimum_clock_consistency=.95, minimum_ocr_confidence=.9, maximum_tick_bracket_s=.08, maximum_pair_uncertainty_s=.100001, maximum_absolute_offset_s=5), failure_policy='Preserve recovery and record exclusion; no identity fallback, no IMU-fitted lag, no relaxed thresholds', clock_source=str(clocks), environment_sha256=sha256(output / 'clock_environment.lock.txt'), ocr_provenance_sha256=sha256(output / 'ocr_provenance.json'), pilot_clock_summary_sha256=sha256(pilot / 'camera_clock_offsets.csv'))
    write_json(output / 'procedure_lock.json', lock)
    write_json(output / 'timing_diagnostic_note.json', dict(observation='Pilot source cameras and their aligned reference cameras showed different recorder-clock phases at the same video PTS.', interpretation='A video-only clock-origin translation corrects that mapping. Recorder-display phase does not independently measure camera exposure latency or physical video/IMU synchronization.', action='Use accepted fixed-QC video clock mappings, regenerate simulation on exact aligned native timestamps, and retain residual uncertainty. Original real alignedData files remain unchanged; no lag is fitted to IMU signals or feature agreement.'))
    status(output, 'frozen_waiting_for_body_recovery', source_output=str(source), procedure_sha256=sha256(output / 'procedure_lock.json'))


def alive(pid, started):
    if not pid:
        return False
    try:
        process = psutil.Process(pid)
        return abs(process.create_time() - started) < .01 and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def clocks_available(folder, clocks):
    clip = read_json(folder / 'clip.json')
    if clip['camera'] == clip['reference_camera']:
        return True
    return all((clocks / '_'.join([clip['subject'], clip['task'], clip['condition'], camera]) / 'clock.json').exists() for camera in [clip['camera'], clip['reference_camera']])


def combine_attempts(original, retries, converted):
    replaced = {r['source_clip'] for r in converted}
    attempted = {r['clip'] for r in retries.get('results', [])}
    remaining = [r for r in original if r.get('clip') not in replaced | attempted]
    remaining.extend(r for r in retries.get('results', []) if r.get('clip') not in replaced)
    return remaining + converted


def annotate_conversions(results, clocks):
    from .clock_conversion import clock_mapping

    rows = []
    for result in results:
        clip = read_json(Path(result['source_clip']) / 'clip.json')
        result.update({key: clip[key] for key in ['subject', 'task', 'condition']})
        row = {key: clip[key] for key in ['subject', 'task', 'condition', 'camera', 'reference_camera']}
        row.update(source_clip=result['source_clip'], status=result['status'])
        try:
            mapping = clock_mapping(clip, clocks)
            row.update(offset_s=mapping['offset_s'], uncertainty_bound_s=mapping['uncertainty_bound_s'], clock_status='reference_camera' if clip['camera'] == clip['reference_camera'] else 'accepted', clock_records=json.dumps(mapping['clock_records'], sort_keys=True))
        except (ValueError, FileNotFoundError) as error:
            result['failure_stage'] = 'camera_clock_quality'
            row.update(clock_status='excluded', error=repr(error))
        rows.append(row)
    return rows


def run(output, source, clocks, body_pid, body_start, clock_pid, clock_start, workers):
    from .clock_conversion import run as convert
    from .study import validate_procedure

    lock = validate_procedure(output)
    if sha256(source / 'procedure_lock.json') != lock['source_procedure_sha256']:
        raise ValueError('Original reconstruction procedure changed')
    while alive(body_pid, body_start) or alive(clock_pid, clock_start):
        ready = []
        for receipt in sorted(source.glob('Sub*/run_status.json')):
            folder = receipt.parent
            if (output / (folder.name + '_processing.json')).exists():
                continue
            if read_json(receipt)['status'] == 'completed_pending_scientific_review' and clocks_available(folder, clocks):
                ready.append(folder)
        status(output, 'converting_completed_recoveries', available_new_clips=len(ready), completed_comparisons=len(list(output.glob('Sub*/comparison/report.json'))), body_recovery_running=alive(body_pid, body_start), clock_reader_running=alive(clock_pid, clock_start))
        if ready:
            convert(ready, output, clocks, workers, 'main')
        else:
            time.sleep(30)
    original = read_json(source / MANIFEST)
    if original['procedure_sha256'] != lock['source_procedure_sha256']:
        raise ValueError('Source completion does not match the original procedure')
    clock_run = read_json(clocks / 'run.json')
    if clock_run['jobs_sha256'] != sha256(source / 'clock_jobs.json'):
        raise ValueError('The main-cohort clock reader did not finish its inventory')
    shutil.copyfile(clocks / 'run.json', output / 'camera_clock_reader_run.json')
    if any(row['status'] == 'failed' for row in clock_run['results']):
        raise ValueError('Clock-reader execution failed; inspect its failure receipts before evaluation')
    if any('Clip crosses an existing participant track break' in path.read_text() for path in source.glob('*_failure.json')):
        status(output, 'retrying_proven_rounded_endpoints')
        script = PROJECT / 'reconstruct_sensors_by_camera/retry_boundaries.py'
        with (output / 'boundary_retries.log').open('w') as log:
            subprocess.run([sys.executable, str(script), '--output', str(source)], cwd=source / 'frozen_project', stdout=log, stderr=subprocess.STDOUT, check=True)
    retries = read_json(source / 'boundary_retry_results.json') if (source / 'boundary_retry_results.json').exists() else dict(results=[], not_retried=[])
    for pattern in ['*_selection.json', 'boundary_retry_results.json', 'visual_review_log.json']:
        for path in source.glob(pattern):
            shutil.copyfile(path, output / path.name)
    status(output, 'finalizing_clock_conversions')
    results = convert([Path(name) for name in read_json(source / 'main_clips.json')], output, clocks, workers, 'main')
    rows = annotate_conversions(results, clocks)
    fields = ['subject', 'task', 'condition', 'camera', 'reference_camera', 'source_clip', 'clock_status', 'offset_s', 'uncertainty_bound_s', 'status', 'clock_records', 'error']
    write_csv(output / 'camera_clock_offsets.csv', rows, fields)
    counts = Counter(row['clock_status'] for row in rows)
    write_json(output / 'camera_clock_summary.json', dict(reference_camera_clips=counts['reference_camera'], accepted_nonreference_clips=counts['accepted'], clock_quality_excluded_clips=counts['excluded'], method=lock['camera_clock'], source_clock_statuses=dict(Counter(row['status'] for row in clock_run['results'])), body_recovery_source=str(source), original_alignedData_changed=False, excluded=[row for row in rows if row['clock_status'] == 'excluded'], paired_uncertainty_interpretation='Sum of two recorder-clock phase bounds; excludes unknown camera exposure latency and any pre-existing IMU alignment error'))
    all_results = combine_attempts(original['results'], retries, results)
    write_json(output / MANIFEST, dict(procedure_sha256=sha256(output / 'procedure_lock.json'), source_procedure_sha256=lock['source_procedure_sha256'], results=all_results))
    write_json(output / 'original_attempt_history.json', dict(source_manifest_sha256=sha256(source / MANIFEST), original=original, boundary_retries=retries))
    finish(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze', 'run'])
    for name in ['output', 'source', 'clocks', 'pilot', 'development']:
        parser.add_argument('--' + name, type=Path, required=name in ['output', 'source', 'clocks'])
    parser.add_argument('--body-pid', type=int)
    parser.add_argument('--body-start', type=float)
    parser.add_argument('--clock-pid', type=int)
    parser.add_argument('--clock-start', type=float)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    output, source, clocks = [value.resolve() for value in [args.output, args.source, args.clocks]]
    if args.action == 'freeze':
        freeze(output, source, args.pilot.resolve(), args.development.resolve(), clocks)
    else:
        if args.body_pid and args.body_start is None or args.clock_pid and args.clock_start is None:
            parser.error('Process IDs require creation timestamps to prevent waiting on reused IDs')
        try:
            run(output, source, clocks, args.body_pid, args.body_start, args.clock_pid, args.clock_start, args.workers)
        except Exception as error:
            status(output, 'failed', error=repr(error))
            raise


if __name__ == '__main__':
    main()
