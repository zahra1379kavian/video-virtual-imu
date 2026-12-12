"""Catalog completed native-layout datasets and verify their saved pairing receipts."""

import argparse
from html import escape
import json
from pathlib import Path

import h5py
import numpy as np

from .common import number, read_csv, sha256, write_csv, write_json
from .virtual_imu import SENSORS


def catalog(output, verify_sources=False):
    manifest = output / ('main_clips.json' if (output / 'main_clips.json').exists() else 'pilot_clips.json')
    folders = [Path(name) for name in json.loads(manifest.read_text())]
    procedure = output / 'procedure_lock.json'
    approved_procedures = set()
    if procedure.exists():
        lock = json.loads(procedure.read_text())
        approved_procedures.add(sha256(procedure))
        if lock.get('previous_procedure'):
            previous = sha256(Path(lock['previous_procedure']))
            if previous != lock['previous_procedure_sha256']:
                raise ValueError('Preserved procedure receipt changed')
            approved_procedures.add(previous)
        for name, expected in lock['code_sha256'].items():
            if sha256(Path(lock['frozen_project']) / name) != expected:
                raise ValueError('Frozen procedure changed: ' + name)
    planned = output / 'planned_clip_inventory.json'
    if planned.exists():
        for row in json.loads(planned.read_text())['trials']:
            key = '_'.join([row['subject'], row['task'], row['condition']])
            if json.loads((output / (key + '_selection.json')).read_text()) != row['selected']:
                raise ValueError('Executed view selection differs from the frozen plan: ' + key)
    rows, skipped, checked = [], [], {}
    for folder in folders:
        receipt = folder / 'comparison/report.json'
        if not receipt.exists():
            skipped.append(str(folder))
            continue
        clip = json.loads((folder / 'clip.json').read_text())
        if approved_procedures and clip.get('procedure_sha256') not in approved_procedures:
            raise ValueError('Clip belongs to an unexpected procedure: ' + str(folder))
        comparison = json.loads(receipt.read_text())
        simulated = folder / 'simulation/simulated_imu.h5'
        actual = Path(clip['aligned'])
        if comparison['real_sha256'] != clip['input_sha256'][str(actual)]:
            raise ValueError('Comparison and clip refer to different real inputs: ' + str(folder))
        if comparison['simulated_sha256'] != sha256(simulated):
            raise ValueError('Simulated output changed after comparison: ' + str(folder))
        if verify_sources:
            if str(actual) not in checked:
                checked[str(actual)] = sha256(actual)
            if comparison['real_sha256'] != checked[str(actual)]:
                raise ValueError('Original alignedData changed: ' + str(actual))
        with h5py.File(simulated, 'r') as estimated, h5py.File(actual, 'r') as measured:
            native = estimated['Native']
            times = native['timestamps'][:]
            reference_times = measured['Native/timestamps'][:]
            index = np.searchsorted(reference_times, times)
            if set(native['Sensors']) != set(SENSORS):
                raise ValueError('Expected all 15 recorded sensor locations')
            if np.any(index >= len(reference_times)) or not np.array_equal(native['Time'][:], measured['Native/Time'][:][index]) or not np.allclose(times, reference_times[index], atol=1e-10, rtol=0):
                raise ValueError('Export no longer refers to the same native samples')
            maximum_norm_error = 0.
            for sensor in native['Sensors'].values():
                for key, width in [('Accelerometer', 3), ('Gyroscope', 3), ('Orientation', 4)]:
                    values = sensor[key][:]
                    if values.shape != (len(times), width) or not np.isfinite(values).all():
                        raise ValueError('Nonfinite or malformed native sensor data')
                maximum_norm_error = max(maximum_norm_error, float(np.max(abs(np.linalg.norm(sensor['Orientation'][:], axis=1) - 1))))
            if maximum_norm_error > 1e-5:
                raise ValueError('Orientation quaternions are not normalized')
            row = dict(subject=clip['subject'], task=clip['task'], condition=clip['condition'], camera=clip['camera'], reference_camera=clip['reference_camera'], clip=str(folder), simulated_imu=str(simulated), real_aligned_imu=str(actual), simulated_features=str(folder / 'comparison/simulated_features.csv'), real_features=str(folder / 'comparison/real_features.csv'), feature_comparison=str(folder / 'comparison/feature_comparison.csv'), signal_comparison=str(folder / 'comparison/signal_comparison.csv'), paired_start_s=comparison['video_interval_s'][0], paired_end_s=comparison['video_interval_s'][1], paired_samples=comparison['real_samples'], exported_samples=len(times), sensors=len(native['Sensors']), camera_offset_s=clip['clock_conversion']['offset_s'], camera_clock_uncertainty_s=clip['clock_conversion']['uncertainty_bound_s'], maximum_quaternion_norm_error=maximum_norm_error, simulated_sha256=comparison['simulated_sha256'], real_sha256=comparison['real_sha256'])
            period = float(np.median(np.diff(reference_times)))
            duration = float(reference_times[-1] - reference_times[0] + period)
            paired = float(row['paired_end_s'] - row['paired_start_s'] + period)
            row.update(sample_interval_s=period, paired_duration_s=paired, reference_recorded_duration_s=duration, paired_recording_fraction=paired / duration)
            row.update(reconstruction_procedure_sha256=clip.get('procedure_sha256'), evaluation_procedure_sha256=sha256(procedure) if procedure.exists() else None)
        rows.append(row)
    write_csv(output / 'dataset_catalog.csv', rows)
    result = dict(completed_datasets=len(rows), skipped_without_comparison=skipped, sensors_per_dataset=15, finite_signals=True, normalized_quaternions=True, native_reference_samples_identical=True, source_files_rehashed=verify_sources, unique_sources_rehashed=len(checked), manifest_sha256=sha256(manifest), code_sha256=sha256(Path(__file__)), interpretation='Export and provenance validation only; does not establish signal accuracy or clinical validity')
    write_json(output / 'dataset_validation.json', result)
    if (output / 'coverage_by_participant.csv').exists():
        paired_coverage(output, rows)
        plot_coverage(output)
        classification_coverage(output)
        report = output / 'study_report.html'
        html = report.read_text()
        if 'id="dataset-exports"' not in html:
            section = '<h2 id="dataset-exports">Dataset exports</h2><p><a href="dataset_catalog.csv">Native HDF5 datasets and paired feature files</a> · <a href="dataset_validation.json">Export and source-integrity checks</a> · <a href="paired_coverage_by_participant.csv">Actual paired coverage</a>.</p><img src="coverage.png" alt="Availability of every participant and task"><p>Cells show completed / selected clips. Here, partial interval means that a completed clip contributes less than 95% of the aligned recording after camera-clock conversion and the shared derivative-edge exclusion. The earlier coverage table retains the original video-selection flags; the catalog and paired-coverage table give the actual compared duration.</p>'
            if (output / 'cohort_flow.json').exists():
                flow = json.loads((output / 'cohort_flow.json').read_text())
                section += f'<p>The frozen source cohort contains {flow["source_participants"]} participants: {flow["pilot_participants"]} pilots and {flow["main_participants"]} main participants. Sub027 has no directory in the current preprocessed dataset; this does not establish its raw-recording or enrollment status. <a href="cohort_flow.json">Cohort accounting</a>.</p>'
            if (output / 'nominal_sensor_layout.png').exists():
                section += '<h2>Virtual sensor placement</h2><img src="nominal_sensor_layout.png" alt="All 15 nominal virtual sensor locations"><p>The illustration uses one pilot canonical body shape and the frozen placement adapter. Individual clips retain their own shape and <code>simulation/placements.csv</code>. These offsets are anatomical assumptions, not measured mounting offsets. <a href="nominal_sensor_layout.json">Placement values and provenance</a>.</p>'
            if (output / 'baseline_clinical_source_check.json').exists():
                section += '<p>The saved prior-year fall counts were also checked against the reconciled clinical table before main classification. All 40 source-cohort counts agree; the correction was limited to the cached group assignments. <a href="baseline_clinical_source_check.json">Clinical-source check</a>.</p>'
            section += '<p><a href="classification/coverage.csv">Classifier eligibility for all 35 main participants</a> includes people without any paired primary-feature record, as well as feature-availability exclusions.</p>'
            report.write_text(html.replace('</html>', section + '</html>'))
    from .review_scale import review_scale
    review_scale(output, [Path(row['clip']) for row in rows])
    reporting_notes(output)
    print(json.dumps(result, indent=2))


def reporting_notes(output):
    report = output / 'study_report.html'
    if not report.exists():
        return
    html = report.read_text()
    if (output / 'input_quality_exclusions.json').exists() and 'id="native-clock-exclusion"' not in html:
        section = '<h2 id="native-clock-exclusion">Native timestamp exclusion</h2><p>Sub009 eyes-closed sway failed the existing uniform-time criterion: one mapped video-time step is 0.001792 s instead of the usual 0.007812 s, while the recorded IMU clock advances 1.992060 s at that junction. This is not floating-point rounding. The source files and frozen criterion were preserved; the missing interval was not filled. This accounts for the one prepared clip without a paired comparison, in addition to the 29 camera-clock exclusions. <a href="Sub009_native_clock_diagnostic.json">Timestamp evidence</a> · <a href="input_quality_exclusions.json">Exclusion review</a>.</p>'
        html = html.replace('</html>', section + '</html>')
    if (output / 'native_epoch_gap_check.json').exists() and 'id="native-epoch-audit"' not in html:
        check = json.loads((output / 'native_epoch_gap_check.json').read_text())
        section = f'<p id="native-epoch-audit">All {check["completed_datasets_checked"]} exported paired intervals were additionally checked for recorded-epoch reversals or steps above 100 ms: none were found. The largest recorded step is {check["maximum_epoch_step_s"]:.6f} s. <a href="native_epoch_gap_check.json">Native-clock audit</a>.</p>'
        html = html.replace('</html>', section + '</html>')
    coverage = output / 'classification/coverage.csv'
    if coverage.exists() and 'id="classifier-availability"' not in html:
        rows = read_csv(coverage)
        unequal = [r['subject'] for r in rows if r['classifier_eligible'] == 'True' and r['unequal_turn_counts'] == 'True']
        section = '<h2 id="classifier-availability">Classifier feature availability</h2><p>The frozen classifier uses numeric summaries available in each modality, requiring at least two observed primary features in both; remaining missing values use training-fold medians. Primary turning-agreement statistics additionally require matching turn counts. '
        section += f'{len(unequal)} classified participants have unequal detected turn counts ({", ".join(unequal)}); their available numeric summaries remain eligible under the classifier rule. <a href="classification/coverage.csv">Observed-feature counts and eligibility for every main participant</a>.</p>'
        html = html.replace('</html>', section + '</html>')
    report.write_text(html)
    gallery = output / 'report/report.html'
    reviewed = output / 'input_quality_exclusions.json'
    if gallery.exists() and reviewed.exists():
        html = gallery.read_text()
        unavailable = []
        for row in json.loads(reviewed.read_text()):
            for name, label in [('overlay_review.png', 'motion overlay'), ('comparison/signals.png', 'signals')]:
                path = Path(row['clip']) / name
                link = '<a href="' + escape(str(path)) + '">' + label + '</a>'
                if not path.exists() and link in html:
                    html = html.replace(link, label + ' unavailable (input timestamp exclusion)')
                    unavailable.append(dict(clip=row['clip'], unavailable_output=str(path), reason=row['status']))
        if unavailable:
            gallery.write_text(html)
            write_json(output / 'unavailable_gallery_outputs.json', unavailable)


def classification_coverage(output):
    folder = output / 'classification'
    subjects = json.loads((output / 'cohort_lock.json').read_text())['main_subjects']
    predictions = {r['subject']: r for r in read_csv(folder / 'predictions.csv')}
    exclusions = {r['subject']: r for r in read_csv(folder / 'exclusions.csv')}
    labels = {r['subject']: r for r in read_csv(folder / 'label_audit.csv')}
    primary = read_csv(output / 'report/primary_by_participant.csv')
    rows = []
    for subject in subjects:
        included = subject in predictions
        reason = 'Included in identical A/B/C folds' if included else exclusions.get(subject, {}).get('reason', 'No completed paired primary-feature record; see task coverage')
        features = [r for r in primary if r['subject'] == subject]
        rows.append(dict(subject=subject, baseline_group=labels[subject]['baseline_group'], classifier_eligible=included, fold=predictions.get(subject, {}).get('fold'), observed_real_features=sum(number(r['real']) is not None for r in features), observed_simulated_features=sum(number(r['simulated']) is not None for r in features), unequal_turn_counts=any(r['status'] == 'unequal_turn_counts' for r in features), reason=reason))
    if sum(r['classifier_eligible'] for r in rows) != len(predictions) or set(predictions) - set(subjects):
        raise ValueError('Classifier coverage does not match the main-cohort roster')
    write_csv(folder / 'coverage.csv', rows)


def paired_coverage(output, datasets):
    rows = read_csv(output / 'coverage_by_participant.csv')
    reviewed = output / 'input_quality_exclusions.json'
    exclusions = json.loads(reviewed.read_text()) if reviewed.exists() else []
    for row in rows:
        found = [r for r in datasets if all(r[key] == row[key] for key in ['subject', 'task', 'condition'])]
        intervals = sorted((r['paired_start_s'], r['paired_end_s'] + r['sample_interval_s']) for r in found)
        merged = []
        for start, end in intervals:
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        duration = sum(end - start for start, end in merged)
        row.update(compared_partial_intervals=sum(r['paired_recording_fraction'] < .95 for r in found), paired_duration_s=duration, reference_recorded_duration_s=found[0]['reference_recorded_duration_s'] if found else None, paired_recording_fraction=duration / found[0]['reference_recorded_duration_s'] if found else None)
        rejected = [r for r in exclusions if all(r[key] == row[key] for key in ['subject', 'task', 'condition'])]
        row['native_clock_quality_excluded_clips'] = sum(r['selected_clips'] for r in rejected)
        if rejected and row['status'] == 'incomplete_execution' and not found:
            row['status'] = 'native_clock_quality_exclusion'
    write_csv(output / 'paired_coverage_by_participant.csv', rows)


def plot_coverage(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    path = output / 'paired_coverage_by_participant.csv'
    rows = read_csv(path if path.exists() else output / 'coverage_by_participant.csv')
    subjects = sorted({r['subject'] for r in rows})
    tasks = [('walk', '6min'), ('turn_360', '1x'), ('sit_to_stand', '5x'), ('tug', '3m_walkway'), ('sway', 'eyes_open'), ('sway', 'eyes_closed')]
    statuses = ['missing_aligned_recording', 'no_eligible_continuous_view', 'camera_clock_quality_exclusion', 'native_clock_quality_exclusion', 'incomplete_execution', 'completed_partial', 'completed']
    colors = ['#e7e7e7', '#ecd4b9', '#d98e88', '#bcaa85', '#cbb7d8', '#bed4e4', '#bbd6c5']
    labels = ['Missing recording', 'No eligible view', 'Camera clock exclusion', 'IMU clock exclusion', 'Execution incomplete', 'Completed, partial interval', 'Completed']
    values, counts = np.zeros((len(subjects), len(tasks)), int), {}
    for i, subject in enumerate(subjects):
        for j, (task, condition) in enumerate(tasks):
            found = [r for r in rows if (r['subject'], r['task'], r['condition']) == (subject, task, condition)]
            if len(found) != 1:
                raise ValueError('Coverage needs exactly one row per participant and task')
            row = found[0]
            partial = int(row.get('compared_partial_intervals', row['selected_partial_views']))
            state = 'completed_partial' if row['status'] == 'completed' and partial else row['status']
            values[i, j] = statuses.index(state)
            counts[i, j] = row['completed_comparisons'] + '/' + row['selected_clips'] if int(row['selected_clips']) else '–'
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 11}):
        fig, axis = plt.subplots(figsize=(8, max(5, .26 * len(subjects) + 1.8)))
        axis.imshow(values, cmap=ListedColormap(colors), vmin=0, vmax=len(statuses) - 1, aspect='auto', interpolation='nearest')
        axis.set_xticks(range(6), ['Walk', 'Turn', 'Chair rises', 'TUG', 'Sway open', 'Sway closed'])
        axis.set_yticks(range(len(subjects)), subjects)
        axis.tick_params(length=0)
        axis.xaxis.tick_top()
        for (i, j), value in counts.items():
            axis.text(j, i, value, ha='center', va='center', fontsize=9)
        axis.set_xticks(np.arange(-.5, 6), minor=True)
        axis.set_yticks(np.arange(-.5, len(subjects)), minor=True)
        axis.grid(which='minor', color='white', linewidth=.7)
        axis.tick_params(which='minor', length=0)
        axis.spines[:].set_visible(False)
        axis.legend(handles=[Patch(facecolor=color, label=label) for color, label in zip(colors, labels)], loc='upper center', bbox_to_anchor=(.5, -.02), ncol=2, frameon=False, fontsize=10)
        fig.tight_layout(pad=.8)
        fig.savefig(output / 'coverage.png', dpi=180, bbox_inches='tight')
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verify-sources', action='store_true')
    args = parser.parse_args()
    catalog(args.output.resolve(), args.verify_sources)


if __name__ == '__main__':
    main()
