"""Preserve version 2 and freeze the cached-label correction before classification."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from .classify_reconstruction import baseline_group
from .common import read_csv, sha256, write_csv, write_json
from .finish_study import status


def amend(output, development):
    original = json.loads((output / 'procedure_lock.json').read_text())
    if original.get('version') != 2 or (output / 'classification/results.json').exists() or (output / 'report/summary.json').exists():
        raise ValueError('Apply this correction to version 2 before main feature summaries or classifier outcomes')
    checks = output / 'classification_label_checks.log'
    if not checks.read_text().rstrip().endswith('OK'):
        raise ValueError('The regression suite must pass before freezing')
    source = Path(original['frozen_project'])
    destination = output / 'frozen_project_v3'
    destination.mkdir(exist_ok=False)
    changes = ['classify_reconstruction.py', 'finish_study.py', 'test_classifier_labels.py', 'amend_labels.py']
    sources = {name: source / name for name in original['code_sha256']}
    for name, expected in original['code_sha256'].items():
        if sha256(sources[name]) != expected:
            raise ValueError('Version 2 source changed: ' + name)
    sources.update({'reconstruct_sensors_by_camera/' + name: development / 'reconstruct_sensors_by_camera' / name for name in changes})
    identities = {}
    for name, path in sorted(sources.items()):
        before = sha256(path)
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if sha256(target) != before or sha256(path) != before:
            raise ValueError('Source changed while freezing: ' + name)
        identities[name] = before
    package = destination / 'reconstruct_sensors_by_camera'
    for name in ['outputs', 'vendor']:
        (package / name).symlink_to(source / 'reconstruct_sensors_by_camera' / name, target_is_directory=True)
    rows = read_csv(output / 'cohort_reference.csv')
    audit = [row | dict(baseline_group=baseline_group(row)) for row in rows]
    changed = [dict(subject=row['subject'], previous_falls=row['previous_falls'], legacy_group=row['group'], corrected_baseline_group=row['baseline_group']) for row in audit if row['group'] != row['baseline_group']]
    write_csv(output / 'baseline_label_audit_before_analysis.csv', audit)
    now = datetime.now(timezone.utc).isoformat()
    receipt = dict(frozen_utc=now, reason='The cached cohort group column retained an earlier rule using follow-up codes; it disagrees with the already specified prior-year-fall endpoint', endpoint='Zero versus at least one recorded prior-year fall, derived directly from previous_falls', changed_labels=changed, source_cohort_sha256=sha256(output / 'cohort_reference.csv'), source_snapshot_unchanged=True, main_features_or_classifier_outcomes_used=False, main_classifier_results_existed=False, preserved=['All motion reconstruction and camera-clock settings', 'All selected clips and completed paired comparisons', 'Feature definitions, aggregation and eligibility thresholds', 'Classifier, seed, fold algorithm, preprocessing, threshold and bootstrap settings'], fold_note='Stratified fold memberships are generated from corrected baseline labels with the same fixed seed; all A/B/C experiments share those memberships', cohort_counts=dict(Counter(row['baseline_group'] for row in audit)), main_counts=dict(Counter(row['baseline_group'] for row in audit if row['subject'] in original['main_subjects'])), regression_checks_sha256=sha256(checks), amendment_builder_sha256=sha256(Path(__file__)), version_2_procedure_sha256=sha256(output / 'procedure_lock.json'), version_2_frozen_project=str(source))
    write_json(output / 'classification_label_amendment.json', receipt)
    with (output / 'procedure_lock_v2.json').open('xb') as stream:
        stream.write((output / 'procedure_lock.json').read_bytes())
    lock = original | dict(version=3, frozen_utc=now, frozen_project=str(destination), code_sha256=identities, previous_procedure=str(output / 'procedure_lock_v2.json'), previous_procedure_sha256=receipt['version_2_procedure_sha256'], classification_label_amendment=receipt)
    temporary = output / 'procedure_lock_v3.tmp'
    write_json(temporary, lock)
    temporary.replace(output / 'procedure_lock.json')
    status(output, 'frozen_waiting_for_body_recovery', source_output=original['source_output'], procedure_sha256=sha256(output / 'procedure_lock.json'), completed_comparisons=len(list(output.glob('Sub*/comparison/report.json'))))
    print(json.dumps(dict(version=3, pinned_files=len(identities), corrected_labels=changed, main_counts=receipt['main_counts']), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development', type=Path, required=True)
    args = parser.parse_args()
    amend(args.output.resolve(), args.development.resolve())


if __name__ == '__main__':
    main()
