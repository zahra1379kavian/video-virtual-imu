"""Finish reporting after the frozen cohort batch; never change its reconstruction settings."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil


def read_json(path):
    return json.loads(path.read_text())


def status(output, stage, **details):
    value = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **details)
    target = output / 'completion_status.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(target)


def wait_for_batch(output, pid, started):
    while pid and psutil.pid_exists(pid):
        try:
            process = psutil.Process(pid)
            if abs(process.create_time() - started) > .01 or process.status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        completed = len(list(output.glob('Sub*/comparison/report.json')))
        status(output, 'waiting_for_reconstruction', process_id=pid, completed_comparisons=completed)
        time.sleep(30)


def run_module(output, module, arguments):
    status(output, module)
    with (output / (module + '.log')).open('w') as log:
        subprocess.run([sys.executable, '-m', 'reconstruct_sensors_by_camera.' + module, *map(str, arguments)], cwd=read_json(output / 'procedure_lock.json')['frozen_project'], stdout=log, stderr=subprocess.STDOUT, check=True)


def coverage(output, common):
    subjects = read_json(output / 'cohort_lock.json')['main_subjects']
    conditions = [('walk', '6min'), ('turn_360', '1x'), ('sit_to_stand', '5x'), ('tug', '3m_walkway'), ('sway', 'eyes_open'), ('sway', 'eyes_closed')]
    inventory = common.read_csv(output / 'task_inventory.csv')
    clips = [(Path(name), read_json(Path(name) / 'clip.json')) for name in read_json(output / 'main_clips.json')]
    attempts = read_json(output / 'run_walk_turn_360_sit_to_stand_tug_sway.json')['results']
    rows = []
    for subject in subjects:
        for task, condition in conditions:
            selected = output / (subject + '_' + task + '_' + condition + '_selection.json')
            planned = read_json(selected) if selected.exists() else []
            available = [r for r in inventory if (r['subject'], r['task'], r['condition']) == (subject, task, condition)]
            found = [(p, c) for p, c in clips if (c['subject'], c['task'], c['condition']) == (subject, task, condition)]
            compared = [(p, c) for p, c in found if (p / 'comparison/report.json').is_file()]
            rejected = [r for r in attempts if (r.get('subject'), r.get('task'), r.get('condition')) == (subject, task, condition) and r.get('failure_stage') == 'camera_clock_quality']
            rows.append(dict(subject=subject, task=task, condition=condition, aligned_recordings=len(available), selected_clips=len(planned), prepared_clips=len(found), completed_comparisons=len(compared), selected_partial_views=sum(r['coverage'] < .95 for r in planned), clock_quality_excluded_clips=len(rejected), status='completed' if planned and len(compared) == len(planned) else 'missing_aligned_recording' if not available else 'no_eligible_continuous_view' if not planned else 'camera_clock_quality_exclusion' if rejected else 'incomplete_execution'))
    common.write_csv(output / 'coverage_by_participant.csv', rows)
    totals = []
    for task, condition in conditions:
        selected = [r for r in rows if (r['task'], r['condition']) == (task, condition)]
        totals.append(dict(task=task, condition=condition, cohort_participants=len(subjects), participants_with_aligned_recording=sum(r['aligned_recordings'] > 0 for r in selected), participants_with_comparison=sum(r['completed_comparisons'] > 0 for r in selected), selected_clips=sum(r['selected_clips'] for r in selected), completed_comparisons=sum(r['completed_comparisons'] for r in selected), selected_partial_views=sum(r['selected_partial_views'] for r in selected), clock_quality_excluded_clips=sum(r['clock_quality_excluded_clips'] for r in selected)))
    common.write_csv(output / 'coverage_by_task.csv', totals)
    return totals


def secondary(output, common, agreement):
    rows = common.read_csv(output / 'report/features_by_clip.csv')
    targets = [('sit_to_stand', '5x', 'complete_rise_count'), ('sit_to_stand', '5x', 'five_rise_duration'), ('tug', '3m_walkway', 'tug_total_duration'), ('sway', 'eyes_open', 'sway_acceleration_rms_horizontal'), ('sway', 'eyes_closed', 'sway_acceleration_rms_horizontal')]
    results = []
    for task, condition, feature in targets:
        found = [r for r in rows if (r['task'], r['condition'], r['feature']) == (task, condition, feature)]
        if len({r['subject'] for r in found}) != len(found):
            raise ValueError('Secondary report needs one selected trial per participant and condition')
        paired = [r for r in found if common.number(r['real']) is not None and common.number(r['simulated']) is not None]
        actual, estimated = [[common.number(r[source]) for r in paired] for source in ['real', 'simulated']]
        results.append(dict(task=task, condition=condition, feature=feature, unit=found[0]['unit'] if found else '', participants_with_comparison=len(found), real_available=sum(common.number(r['real']) is not None for r in found), simulated_available=sum(common.number(r['simulated']) is not None for r in found), **agreement(actual, estimated)))
    common.write_csv(output / 'secondary_agreement.csv', results)
    return results


def signal_summary(output, common):
    groups = defaultdict(lambda: defaultdict(list))
    keys = ['task', 'condition', 'position', 'signal', 'axis', 'bandwidth', 'unit']
    for row in common.read_csv(output / 'report/signals_by_clip.csv'):
        groups[tuple(row[key] for key in keys)][row['subject']].append(row)
    result = []
    for key, participants in sorted(groups.items()):
        row = dict(zip(keys, key)) | dict(participants=len(participants))
        for metric in ['bias', 'rmse', 'correlation']:
            means = []
            for values in participants.values():
                numbers = [common.number(value[metric]) for value in values]
                numbers = [value for value in numbers if value is not None]
                if numbers:
                    means.append(sum(numbers) / len(numbers))
            row[metric + '_participant_mean'] = sum(means) / len(means) if means else None
            row[metric + '_n'] = len(means)
        result.append(row)
    common.write_csv(output / 'signal_agreement_summary.csv', result)
    return result


def motion_summary(output, common):
    from sensor_reconstruction.audit_motion import audit

    rows = []
    for name in read_json(output / 'main_clips.json'):
        folder = Path(name)
        if not (folder / 'simulation/kinematics.npz').exists():
            continue
        clip = read_json(folder / 'clip.json')
        quality = read_json(folder / 'simulation/motion_quality.json')
        contacts = audit(folder)
        for foot in contacts['feet']:
            rows.append(dict(subject=clip['subject'], task=clip['task'], condition=clip['condition'], clip=str(folder), side=foot['side'], horizontal_pelvis_path_m=quality['horizontal_pelvis_path_m'], endpoint_displacement_m=quality['pelvis_displacement_m'], foot_height_min_m=quality['foot_height_range_m'][0], foot_height_max_m=quality['foot_height_range_m'][1], predicted_stationary_samples=foot['predicted_stationary_samples'], predicted_stationary_foot_speed_p95_m_s=foot['p95_foot_speed_m_s'], predicted_stationary_foot_gyro_p95_deg_s=foot['p95_foot_gyro_deg_s'], metric_distance_independently_validated=False, independently_measured_contact_labels=False))
    common.write_csv(output / 'motion_quality.csv', rows)


def classifier_figure(output, common):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import roc_curve

    rows = common.read_csv(output / 'classification/predictions.csv')
    y = np.array([int(r['baseline_faller']) for r in rows])
    names = ['A_real_to_real', 'B_real_to_simulated', 'C_simulated_to_simulated']
    probabilities = np.array([[float(r[name]) for name in names] for r in rows])
    results = read_json(output / 'classification/results.json')
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 12}):
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for index, (name, label, color) in enumerate(zip(names, ['A: real → real', 'B: real → simulated', 'C: simulated → simulated'], ['#2866a2', '#c36236', '#538254'])):
            x, yy, _ = roc_curve(y, probabilities[:, index])
            axes[0].plot(x, yy, color=color, label=label + f' ({results["experiments"][name]["auc"]:.2f})')
        axes[0].plot([0, 1], [0, 1], '--', color='#999999', linewidth=.8)
        axes[0].set(xlabel='False positive rate', ylabel='True positive rate', xlim=(0, 1), ylim=(0, 1))
        axes[0].legend(frameon=False, fontsize=9, loc='lower right', title='Train → test (AUC)', title_fontsize=10)
        for label, color, description in [(0, '#2866a2', 'No prior-year fall'), (1, '#c36236', 'Prior-year fall')]:
            selected = y == label
            axes[1].scatter(probabilities[selected, 0], probabilities[selected, 1], color=color, s=25, label=description)
        axes[1].plot([0, 1], [0, 1], '--', color='#999999', linewidth=.8)
        axes[1].axvline(.5, color='#bbbbbb', linewidth=.6)
        axes[1].axhline(.5, color='#bbbbbb', linewidth=.6)
        axes[1].set(xlabel='Probability from real features', ylabel='Probability from simulated features', xlim=(0, 1), ylim=(0, 1))
        axes[1].legend(frameon=False, fontsize=9)
        for axis in axes:
            axis.spines[['top', 'right']].set_visible(False)
        fig.tight_layout(pad=.7)
        fig.savefig(output / 'classification/comparison.png', dpi=180)
        plt.close(fig)


def table(rows, columns):
    def cell(value):
        return 'Unavailable' if value is None else f'{value:.3g}' if isinstance(value, float) else str(value)

    header = ''.join('<th>' + escape(label) + '</th>' for _, label in columns)
    body = ''.join('<tr>' + ''.join('<td>' + escape(cell(row.get(key))) + '</td>' for key, _ in columns) + '</tr>' for row in rows)
    return '<table><thead><tr>' + header + '</tr></thead><tbody>' + body + '</tbody></table>'


def finish(output):
    project = Path(read_json(output / 'procedure_lock.json')['frozen_project'])
    sys.path.insert(0, str(project))
    from sensor_reconstruction import common
    from sensor_reconstruction.report_pilot import agreement
    from sensor_reconstruction.study import validate_procedure

    lock = validate_procedure(output)
    manifest = output / 'run_walk_turn_360_sit_to_stand_tug_sway.json'
    if not manifest.is_file() or not (output / 'main_clips.json').is_file():
        raise ValueError('The main batch ended without its completion manifests; inspect main_run.log')
    run = read_json(manifest)
    if run['procedure_sha256'] != common.sha256(output / 'procedure_lock.json'):
        raise ValueError('Batch completion refers to a different frozen procedure')
    cohort = output / 'cohort_reference.csv'
    source = project / 'reconstruct_sensors_by_camera/Results/GVHMR_WIMUSim/runs/preprocessed_all/snapshot/cohort.csv'
    if not cohort.exists():
        shutil.copyfile(source, cohort)
    if common.sha256(cohort) != common.sha256(source):
        raise ValueError('Cohort labels changed after the completion pipeline was prepared')
    if any('Clip crosses an existing participant track break' in path.read_text() for path in output.glob('*_failure.json')):
        status(output, 'retry_rounded_endpoints')
        with (output / 'boundary_retries.log').open('w') as log:
            subprocess.run([sys.executable, str(output / 'retry_boundaries.py'), '--output', str(output)], cwd=project, stdout=log, stderr=subprocess.STDOUT, check=True)
    run_module(output, 'report_pilot', ['--clips', output / 'main_clips.json', '--output', output / 'report', '--scope', 'main'])
    task_coverage = coverage(output, common)
    auxiliary = secondary(output, common, agreement)
    signal_summary(output, common)
    status(output, 'motion_quality_diagnostics')
    motion_summary(output, common)
    if not (output / 'classification/results.json').exists():
        run_module(output, 'classify_reconstruction', ['--features', output / 'report/primary_by_participant.csv', '--cohort', cohort, '--output', output / 'classification'])
    classifier = read_json(output / 'classification/results.json')
    if classifier['feature_sha256'] != common.sha256(output / 'report/primary_by_participant.csv') or classifier['cohort_sha256'] != common.sha256(cohort):
        raise ValueError('Classification belongs to different features or cohort labels')
    classifier_figure(output, common)
    report = read_json(output / 'report/summary.json')
    missing = sorted(set(lock['main_subjects']) - set(report['participants']))
    retries = read_json(output / 'boundary_retry_results.json') if (output / 'boundary_retry_results.json').exists() else dict(results=[], not_retried=[])
    repaired = {r['clip'] for r in retries['results'] if r['status'] == 'completed_pending_scientific_review'}
    failures = [r for r in run['results'] if r['status'] != 'completed_pending_scientific_review' and r.get('clip') not in repaired]
    summary = dict(procedure_sha256=common.sha256(output / 'procedure_lock.json'), main_cohort=len(lock['main_subjects']), participants_with_prepared_clips=len(report['participants']), participants_without_prepared_clips=missing, complete_comparisons=report['comparisons_complete'], prepared_clips=report['clips'], noncomplete_attempts=failures, corrected_rounded_endpoints=sorted(repaired), endpoint_retry_details=retries, primary=report['primary'], secondary=auxiliary, classification=classifier, limitations=lock['limitations'], review='Frozen automated main-cohort selection. Saved overlays support sampled visual review; completion does not certify every frame or clinical validity.')
    timing = read_json(output / 'timing_diagnostic_note.json') if (output / 'timing_diagnostic_note.json').exists() else None
    summary['pilot_timing_diagnostic'] = timing
    clocks = read_json(output / 'camera_clock_summary.json') if (output / 'camera_clock_summary.json').exists() else None
    summary['camera_clocks'] = clocks
    common.write_json(output / 'study_summary.json', summary)
    html = '<!doctype html><html lang="en"><meta charset="utf-8"><title>Video reconstruction study</title><style>body{font-family:"Times New Roman",serif;max-width:1120px;margin:28px auto;padding:0 20px;font-size:17px}table{border-collapse:collapse;margin:18px 0}td,th{padding:6px 10px;border-bottom:1px solid #ddd;text-align:left}img{max-width:100%}li{margin:5px 0}</style><h1>Video-to-IMU reconstruction study</h1>'
    html += f'<p>{summary["main_cohort"]} participants in the main cohort; {report["comparisons_complete"]}/{report["clips"]} prepared clips compared. Five development participants are excluded: ' + ', '.join(lock['pilot_subjects']) + '.</p>'
    html += '<p>Frozen GVHMR–WIMUSim reconstruction, 15 nominal sensor locations, exact matched native timestamps and the existing IMU extractor. No fitting of sensor scale, orientation or time lag to real IMUs. Differences below are simulated minus real; unavailable values are retained.</p>'
    if repaired:
        html += f'<p>{len(repaired)} preparations required a documented floating-point endpoint correction: one final frame on an invalid/different track, admitted by less than 1e-9 s of rounding, was excluded. The selected view and frozen reconstruction settings were unchanged; genuine track gaps were not bridged. <a href="boundary_retry_results.json">Correction receipts</a>.</p>'
    html += '<h2>Coverage</h2>' + table(task_coverage, [('task', 'Task'), ('condition', 'Condition'), ('participants_with_aligned_recording', 'Aligned / 35'), ('participants_with_comparison', 'Compared / 35'), ('completed_comparisons', 'Clips'), ('selected_partial_views', 'Partial views'), ('clock_quality_excluded_clips', 'Clock exclusions')])
    html += '<p><a href="coverage_by_participant.csv">Every participant and task</a>. A partial view covers less than 95% of the aligned interval; a complete view does not itself validate a full clinical task. Missing recordings and failed attempts remain in the denominator.</p>'
    html += '<h2>Primary feature agreement</h2>' + table(report['primary'], [('feature', 'Feature'), ('unit', 'Unit'), ('n', 'Paired n'), ('bias', 'Bias'), ('mae', 'MAE'), ('icc_a1', 'ICC(A,1)')])
    html += '<p>Bilateral gait speed is required; stride-time CV needs at least five complete cycles per side pooled without crossing clip gaps. Primary turns require equal counts by direction. No clinical equivalence threshold was supplied.</p><img src="report/primary_agreement.png" alt="Primary Bland–Altman plots">'
    html += '<h2>Additional tasks</h2>' + table(auxiliary, [('task', 'Task'), ('condition', 'Condition'), ('feature', 'Feature'), ('unit', 'Unit'), ('n', 'Paired n'), ('bias', 'Bias'), ('mae', 'MAE'), ('icc_a1', 'ICC(A,1)')])
    html += '<p>These are descriptive auxiliary checks. Missing full TUG or five-rise times are not replaced with partial durations. <a href="secondary_agreement.csv">Availability and all agreement statistics</a> · <a href="report/features_by_clip.csv">All extracted features</a> · <a href="signal_agreement_summary.csv">Signal agreement, equal participant weights</a> · <a href="report/signals_by_clip.csv">Signals by clip and sensor axis</a>.</p>'
    html += '<p><a href="motion_quality.csv">Walking path and foot-motion diagnostics</a> retain estimated path length, endpoint displacement, foot heights and residual motion during model-predicted stationary periods. These are reconstruction diagnostics, not independently measured distance or contact labels.</p>'
    if timing:
        html += '<p><strong>Timing uncertainty:</strong> ' + escape(timing['observation']) + ' ' + escape(timing['interpretation']) + ' ' + escape(timing['action']) + ' <a href="timing_diagnostic_note.json">Diagnostic note</a> · <a href="../pilot_tasks_20261027/pilot_timing_diagnostic.csv">Pilot-only lag diagnostics</a>.</p>'
    if clocks:
        html += f'<p>Video clock quality checks accepted {clocks["accepted_nonreference_clips"]} clips from other cameras and retained {clocks["reference_camera_clips"]} clips from the alignment reference camera. {clocks["clock_quality_excluded_clips"]} clips failed the fixed camera-clock requirements and were excluded from paired evaluation. No offset was fitted to IMU signals or feature agreement. <a href="camera_clock_offsets.csv">Every selected clock mapping</a> · <a href="camera_clock_summary.json">Clock provenance and uncertainty</a>.</p>'
    models = [dict(experiment=name, **values) for name, values in classifier['experiments'].items()]
    html += '<h2>Baseline fall-history classification</h2><p>' + escape(classifier['endpoint']) + f'. {classifier["participants"]}/{len(lock["main_subjects"])} participants eligible; identical {classifier["folds"]}-fold participant splits. Training-fold imputation and scaling, fixed logistic regression, threshold 0.5. A uses real features for training and testing; B applies A to simulated test features; C trains and tests with simulated features.</p>'
    html += '<p>Labels are derived directly from the saved prior-year fall counts. A pre-analysis correction removed the old snapshot group column’s use of follow-up codes, affecting Sub013, Sub015, Sub018, Sub039 and Sub041. The source snapshot is preserved. <a href="classification_label_amendment.json">Correction and pre-analysis freeze</a> · <a href="classification/label_audit.csv">Every participant label</a>.</p>'
    html += table(models, [('experiment', 'Experiment'), ('auc', 'AUC'), ('balanced_accuracy', 'Balanced accuracy'), ('brier', 'Brier score')])
    html += f'<p>A and B give the same decision for {100 * classifier["A_vs_B"]["same_decision_fraction"]:.1f}% of participants. ' + escape(classifier['confidence_intervals']) + '.</p><img src="classification/comparison.png" alt="Classifier comparison"><p><a href="classification/results.json">Full classifier results and 95% confidence intervals</a> · <a href="classification/predictions.csv">Participant folds and predictions</a> · <a href="classification/exclusions.csv">Classifier exclusions</a>.</p>'
    pilot_report = '../pilot_clock_checked_20261027/report/report.html' if clocks else '../pilot_tasks_20261027/report/report.html'
    html += '<h2>Interpretation and limitations</h2><ul>' + ''.join('<li>' + escape(str(value)) + '</li>' for value in lock['limitations']) + '</ul><p>Metric walking distance and exact mounting offsets remain unvalidated. Agreement and classifier consistency do not establish clinical interchangeability or prospective fall-risk prediction. No main-cohort results were used to retune the frozen procedure.</p><p><a href="report/report.html">Motion and signal review index</a> · <a href="procedure_lock.json">Frozen procedure</a> · <a href="study_summary.json">Full study summary</a> · <a href="' + pilot_report + '">Separate pilot report</a>.</p></html>'
    (output / 'study_report.html').write_text(html)
    status(output, 'complete', report=str(output / 'study_report.html'), complete_comparisons=report['comparisons_complete'], classified_participants=classifier['participants'], noncomplete_attempts=len(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--process-start', type=float)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.wait_pid and args.process_start is None:
        parser.error('--wait-pid requires --process-start to avoid waiting for a reused PID')
    try:
        wait_for_batch(output, args.wait_pid, args.process_start)
        finish(output)
    except Exception as error:
        status(output, 'failed', error=repr(error))
        raise


if __name__ == '__main__':
    main()
