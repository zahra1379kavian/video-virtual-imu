"""Freeze reviewed pilot code and run the held-out cohort from an isolated copy."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Empty, Queue
import shutil

from .common import HERE, PROJECT, read_csv, sha256, write_json
from .pilot import AUDIT, PILOTS, prepare_clip
from .select_clips import rank_trial
from .setup_pilot import STORAGE


def source_files(project):
    root = project / 'reconstruct_sensors_by_camera'
    paths = [root / '__init__.py']
    for directory in ['Code/GVHMR_WIMUSim/pipeline', 'Code/GVHMR_WIMUSim/tests', 'Evaluation/visualization', 'tmp/legacy_code', 'movement_features/main_code', 'preprocessing/imu']:
        folder = root / directory if directory.startswith(('Code/', 'Evaluation/', 'tmp/')) else project / directory
        paths.extend(folder.rglob('*.py'))
    for name in ['Code/__init__.py', 'Code/GVHMR_WIMUSim/__init__.py', 'Evaluation/__init__.py', 'Evaluation/visualization/__init__.py']:
        paths.append(root / name)
    return sorted(set(paths))


def validate_procedure(output):
    lock = json.loads((output / 'procedure_lock.json').read_text())
    if not lock.get('frozen') or Path(lock['frozen_project']).resolve() != PROJECT.resolve():
        raise ValueError('Run main evaluation from the frozen_project working directory')
    for name, expected in lock['code_sha256'].items():
        if sha256(PROJECT / name) != expected:
            raise ValueError('Frozen code changed: ' + name)
    if sha256(AUDIT / 'snapshot/snapshot.json') != lock['snapshot_sha256']:
        raise ValueError('Frozen pair snapshot changed')
    return lock


def freeze(output, pilot):
    cohort = json.loads((output / 'cohort_lock.json').read_text())
    summary = json.loads((pilot / 'report/summary.json').read_text())
    review = json.loads((pilot / 'review_receipt.json').read_text())
    if set(summary['participants']) != set(PILOTS) or summary['comparisons_complete'] != summary['clips'] or not review.get('all_task_conditions_reviewed'):
        raise ValueError('Complete and review all selected pilot comparisons before freezing')
    if (output / 'procedure_lock.json').exists():
        raise ValueError('The procedure is already frozen; do not overwrite it')
    destination = output / 'frozen_project'
    destination.mkdir(exist_ok=False)
    identities = {}
    for source in source_files(PROJECT):
        name = source.relative_to(PROJECT)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        before = sha256(source)
        shutil.copyfile(source, target)
        if before != sha256(source) or before != sha256(target):
            raise ValueError('Source changed during procedure snapshot')
        identities[str(name)] = before
    reconstruction = destination / 'reconstruct_sensors_by_camera'
    vendor = reconstruction / 'Code/GVHMR_WIMUSim/dependencies/vendor'
    vendor.parent.mkdir(parents=True, exist_ok=True)
    vendor.symlink_to(HERE / 'Code/GVHMR_WIMUSim/dependencies/vendor', target_is_directory=True)
    (reconstruction / 'outputs').symlink_to(HERE / 'Results/GVHMR_WIMUSim/runs', target_is_directory=True)
    lock = dict(frozen=True, frozen_utc=datetime.now(timezone.utc).isoformat(), frozen_project=str(destination), pilot_subjects=sorted(PILOTS), main_subjects=cohort['main_subjects'], snapshot_sha256=cohort['snapshot_sha256'], pilot_report_sha256=sha256(pilot / 'report/summary.json'), pilot_review_sha256=sha256(pilot / 'review_receipt.json'), code_sha256=identities, selection=dict(walking_camera='ch5', walking_clips=3, walking_duration_s=[4, 30], core_inside_fraction_min=.98, core_usable_fraction_min=.95, pelvis_image_excursion_min=.2, other_tasks='Highest continuous-track coverage and visibility score; partial coverage remains explicit', manual_main_reselection_from_imu_agreement=False), conversion=dict(static_camera=True, intrinsics='upstream estimate', motion_cutoff_hz=6, rotation_interpolation='RotationSpline', derivative_edge_guard_s=.25, sensor_locations='15 nominal anatomical placements', real_imu_fitted_parameters=False, stationary_foot_correction=False), evaluation=dict(primary_features=['gait_speed', 'cadence', 'stride_time_cv', 'turn_duration', 'turn_peak_angular_speed'], minimum_cv_cycles_per_side=5, bilateral_gait_speed_required=True, no_cross_gap_cycles=True, clinical_equivalence_thresholds=None, classification='5-fold stratified participant CV, seed 20261027; logistic C=1; train-fold median imputation and scaling; threshold .5'), limitations=review['limitations'])
    for source, name in [(STORAGE / 'environment.lock.txt', 'environment.lock.txt'), (STORAGE / 'checkpoints/downloads.json', 'checkpoint_sources.json'), (STORAGE / 'checkpoints/body_models/provenance.json', 'body_model_sources.json')]:
        shutil.copyfile(source, output / name)
    lock['environment_sha256'] = sha256(output / 'environment.lock.txt')
    lock['checkpoint_sources_sha256'] = sha256(output / 'checkpoint_sources.json')
    lock['body_model_sources_sha256'] = sha256(output / 'body_model_sources.json')
    write_json(output / 'procedure_lock.json', lock)
    write_json(output / 'cohort_lock.json', cohort | dict(procedure_frozen=True))
    print('Frozen procedure in', destination)


def select_trial(trial, root):
    ranked = rank_trial(trial, root)
    if trial['task'] == 'walk':
        ranked = [r for r in ranked if r['camera'] == 'ch5' and 4 <= r['duration_s'] <= 30 and r['core_inside_fraction'] >= .98 and r['core_usable_fraction'] >= .95 and r['pelvis_image_excursion_body_heights'] >= .2]
    return ranked[:3 if trial['task'] == 'walk' else 1]


def run_main(output, gpus, tasks):
    from .run_pilot import run_worker

    lock = validate_procedure(output)
    snapshot = json.loads((AUDIT / 'snapshot/snapshot.json').read_text())
    root = Path(snapshot['data_root'])
    trials = [r for r in read_csv(output / 'task_inventory.csv') if r['task'] in tasks]
    if any(r['subject'] not in lock['main_subjects'] or r['subject'] in PILOTS for r in trials):
        raise ValueError('Main inventory violates the locked cohort')

    def worker(assigned, gpu):
        results = []
        while True:
            try:
                trial = assigned.get_nowait()
            except Empty:
                break
            validate_procedure(output)
            key = trial['subject'] + '_' + trial['task'] + '_' + trial['condition']
            receipt = output / (key + '_selection.json')
            if receipt.exists():
                selection = json.loads(receipt.read_text())
            else:
                selection = select_trial(trial, root)
                write_json(receipt, selection)
            if not selection:
                results.append(dict(subject=trial['subject'], task=trial['task'], condition=trial['condition'], status='no_eligible_continuous_view'))
                continue
            for selected in selection:
                suffix = '_' + selected['condition'] if selected['task'] == 'sway' else ''
                folder = output / f'{selected["subject"]}_{selected["camera"]}_{selected["task"]}{suffix}_{selected["start_s"]:g}_{selected["end_s"]:g}'
                try:
                    if not (folder / 'clip.json').is_file():
                        if folder.exists():
                            folder.rename(folder.with_name(folder.name + '_incomplete_' + datetime.now(timezone.utc).strftime('%H%M%S%f')))
                        prepare_clip(output, selected['subject'], selected['start_s'], selected['end_s'], AUDIT, selected['camera'], selected['task'], selected['condition'])
                    clip = json.loads((folder / 'clip.json').read_text())
                    clip.update(visual_review='automated_track_QC', review_basis='Frozen pilot-derived coverage, keypoint, track-continuity and motion rules; no manual identity/occlusion validation is claimed', selection=selected, procedure_sha256=sha256(output / 'procedure_lock.json'), visibility_limitations=['Automated participant track; inspect saved overlays for identity and occlusion errors'] + (['Partial recorded task coverage'] if selected['coverage'] < .95 else []))
                    write_json(folder / 'clip.json', clip)
                    results.extend(run_worker([folder], gpu, True, scope='main'))
                except Exception as error:
                    failure = dict(subject=trial['subject'], task=trial['task'], condition=trial['condition'], clip=str(folder), status='failed_preparation_or_execution', error=repr(error))
                    write_json(output / (folder.name + '_failure.json'), failure)
                    results.append(failure)
                    print(failure, flush=True)
        return results

    assigned = Queue()
    for trial in trials:
        assigned.put(trial)
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, assigned, gpu) for gpu in gpus]
        results = [row for future in futures for row in future.result()]
    name = '_'.join(tasks)
    write_json(output / ('run_' + name + '.json'), dict(procedure_sha256=sha256(output / 'procedure_lock.json'), results=results))
    clips = sorted(str(path.parent) for path in output.glob('Sub*/clip.json'))
    write_json(output / 'main_clips.json', clips)
    print('Completed task attempt:', name, len(results), 'clips/availability records', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze', 'run'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pilot', type=Path)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--tasks', nargs='+', default=['walk', 'turn_360', 'sit_to_stand', 'tug', 'sway'])
    args = parser.parse_args()
    output = args.output.resolve()
    if args.action == 'freeze':
        freeze(output, args.pilot.resolve())
    else:
        gpus = [int(gpu) for gpu in args.gpus.split(',')]
        if len(set(gpus)) != len(gpus):
            raise ValueError('Use one worker per GPU')
        run_main(output, gpus, args.tasks)


if __name__ == '__main__':
    main()
