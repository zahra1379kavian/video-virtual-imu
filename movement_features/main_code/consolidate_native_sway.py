"""Update native sway in the established per-subject dataset without separate result trees."""

from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

from clinical_features import read_clinical, sha256
from consolidate_paired_results import rebuild_tables
from extract_imu_features import SPATIAL_PARAMETERS, process_trial
from run_paired_features import FIELDS, NUMERIC, read_csv, write_csv, write_workbook
from preprocessing.imu.audit_sway_recordings import audit_recording


PROJECT = Path(__file__).resolve().parents[2]


def backup_tables(root):
    target = root / '.backups/native_sway_history.tar'
    target.parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    paths = list(root.glob('*.csv')) + list(root.glob('*.json'))
    for subject in sorted(root.glob('Sub[0-9][0-9][0-9]')):
        paths.extend(subject.glob('*.csv'))
        paths.extend(subject.glob('*.json'))
        paths.extend(subject.glob('*.xlsx'))
        paths.extend((subject / 'imu').glob('native_sway_*'))
    with tarfile.open(target, 'a') as archive:
        for path in paths:
            archive.add(path, arcname=str(Path(prefix) / path.relative_to(root)))
    return target


def update_native_sway(args):
    if args.tasks != ['sway']:
        raise ValueError('The consolidated clean stage requires --tasks sway')
    root = args.output.resolve()
    lock = (root / '.feature_update.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    backup = backup_tables(root)
    review_path = root / 'imu_sway_condition_reviews.json'
    reviews = json.loads(review_path.read_text()) if review_path.is_file() else {}
    config_path = args.config or root / 'native_sway_config.json'
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    settings = SPATIAL_PARAMETERS | config.get('spatial_parameters', {})
    subjects = sorted(path.name for path in root.glob('Sub[0-9][0-9][0-9]') if path.is_dir()) if args.subjects == ['all'] else [f'Sub{int(value.lower().removeprefix("sub")):03d}' for value in dict.fromkeys(args.subjects)]
    manifest_path = root / 'native_sway_manifest.json'
    previous = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    recordings_path, sensors_path, inputs_path = [root / name for name in ['imu_sway_recording_audit.csv', 'imu_sway_sensor_audit.csv', 'imu_sway_input_hashes.csv']]
    recordings = [row for row in read_csv(recordings_path) if row['subject'] not in subjects] if recordings_path.is_file() else []
    sensors = [row for row in read_csv(sensors_path) if row['subject'] not in subjects] if sensors_path.is_file() else []
    inputs = read_csv(inputs_path) if inputs_path.is_file() else []
    summary = [row for row in previous.get('summary', []) if row['subject'] not in subjects]
    for name in subjects:
        source = args.data_root / name / 'imu'
        target = root / name
        target.mkdir(exist_ok=True)
        (target / 'imu').mkdir(exist_ok=True)
        label_path, xml_path = source / 'sway.csv', source / 'vendor/SubjectMetadata.xml'
        labels = {row['h5_file']: row for row in read_csv(label_path)}
        xml = {trial.attrib['fileName']: trial.attrib | dict(log=trial.findtext('log', '')) for trial in ET.parse(xml_path).getroot().iter('trial') if trial.attrib.get('testName') == 'Sway'}
        inputs.extend(dict(path=str(path), sha256=sha256(path)) for path in [label_path, xml_path])
        feature_path = target / 'features.csv'
        old_rows = read_csv(feature_path) if feature_path.is_file() else []
        old_rows = [row for row in old_rows if not (row.get('analysis_scope') == 'native_imu_only' and row.get('task') == 'sway')]
        for row in old_rows:
            if row['modality'] == 'imu' and row.get('analysis_scope') not in ['vendor_reference', 'native_imu_only']:
                row.update(source_stage='aligned', analysis_scope='aligned_imu')
        keyframe_path = target / 'keyframe_sources.csv'
        keyframes = read_csv(keyframe_path) if keyframe_path.is_file() else []
        keyframes = [row for row in keyframes if not (row.get('analysis_scope') == 'native_imu_only' and row.get('task') == 'sway')]
        native_rows, native_trials = [], []
        for path in sorted((source / 'cleanData').glob('*Sway.h5')):
            audit, sensor_rows = audit_recording(path, labels, xml)
            recordings.append(audit)
            sensors.extend(sensor_rows)
            inputs.extend([dict(path=audit['raw_path'], sha256=audit['raw_sha256']), dict(path=audit['clean_path'], sha256=audit['clean_sha256'])])
            trial_config = config.get(name, {}).get('trials', {}).get(path.stem, {})
            trial_config['source_audit'] = dict(native_eligible=audit['native_eligible'], raw_sha256=audit['raw_sha256'], clean_sha256=audit['clean_sha256'])
            if path.stem in reviews.get(name, {}):
                trial_config['condition_review'] = reviews[name][path.stem]
            config.setdefault(name, dict(trials={}))['trials'][path.stem] = trial_config
            destination = target / 'imu' / f'native_sway_{path.stem}'
            with TemporaryDirectory(prefix='.native_sway_', dir=target / 'imu') as directory:
                pending = Path(directory) / 'trial'
                result = process_trial(path, pending, settings, trial_config)
                if result['status'] != 'processed':
                    summary.append(result)
                    continue
                if destination.exists():
                    previous = json.loads((destination / 'manifest.json').read_text())
                    if previous.get('source_stage') != 'clean' or previous['source'] != str(path):
                        raise ValueError('Refusing to replace a different IMU recording')
                    shutil.rmtree(destination)
                shutil.move(pending, destination)
            result['output'] = str(destination)
            summary.append(result)
            native_trials.append(result)
            for number, row in enumerate(read_csv(destination / 'features.csv')):
                relative = destination.relative_to(target)
                row.update(record_id=f'{name}:imu:native_sway:{path.stem}:{number:03d}', time_base='imu_clean_task_seconds', source_table=str(relative / 'features.csv'), events_file=str(relative / 'events.csv'), phases_file=str(relative / 'phases.csv'), channel='')
                if row.get('details_file'):
                    row['details_file'] = str(relative / row['details_file'])
                native_rows.append(row)
            metadata = json.loads((destination / 'manifest.json').read_text())
            for kind in ['events', 'phases']:
                keyframes.append(dict(subject=name, modality='imu', task='sway', condition=metadata['condition'], trial=path.stem, kind=kind, path=str((destination / f'{kind}.csv').relative_to(target)), native_manifest=str((destination / 'manifest.json').relative_to(target)), alignment_manifest='', time_base='imu_clean_task_seconds; no video clock', source=str(path), alignment_validated=False, reference_camera='', analysis_scope='native_imu_only', source_stage='clean'))
            print(f'{name} {path.name}: native sway saved under {destination.relative_to(root)}', flush=True)
        rows = old_rows + native_rows
        write_csv(feature_path, rows, FIELDS)
        workbook_rows = [{key: float(value) if key in NUMERIC and value != '' else value for key, value in row.items()} for row in rows]
        write_workbook(target / 'features.xlsx', workbook_rows)
        write_csv(keyframe_path, keyframes)
        manifest_path = target / 'manifest.json'
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
        else:
            clinical, provenance = read_clinical(name, args.clinical_dir or args.data_root / 'Demographic_files')
            write_csv(target / 'clinical_reference.csv', clinical)
            write_csv(target / 'alignment_summary.csv', [], ['subject', 'trial', 'task', 'condition', 'aligned_file', 'report_file'])
            write_csv(target / 'phase_summary.csv', [], ['subject', 'trial', 'task', 'condition', 'source_status', 'aligned_file', 'quality', 'phases_h5', 'events_file', 'intervals_file', 'metadata_file', 'plot_file'])
            manifest = dict(subject=name, status='complete', phase_trials=0, clinical_provenance=provenance, data_root=str(args.data_root), input=dict(subject=name, pose_folders=[], imu_trials=[]))
        manifest.update(feature_rows=len(rows), native_sway_trials=native_trials, native_sway_updated_utc=datetime.now(timezone.utc).isoformat())
        manifest.setdefault('extracted_utc', manifest['native_sway_updated_utc'])
        manifest['input']['native_sway_trials'] = native_trials
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    from extract_imu_features import write_csv as write_audit
    write_audit(root / 'imu_sway_recording_audit.csv', recordings)
    write_audit(root / 'imu_sway_sensor_audit.csv', sensors)
    write_audit(root / 'imu_sway_input_hashes.csv', list({row['path']: row for row in inputs}.values()))
    config.update(recording_audit_file=str(root / 'imu_sway_recording_audit.csv'), condition_reviews_file=str(review_path), condition_reviews_sha256=sha256(review_path) if review_path.is_file() else None)
    config.pop('audit_directory', None)
    config_path = root / 'native_sway_config.json'
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    code = [Path(__file__), *[Path(__file__).with_name(name) for name in ('extract_imu_features.py', 'imu_feature_math.py', 'balance_math.py', 'sway_catalog.py', 'sway_math.py', 'sway_models.py', 'sway_extraction.py', 'head_features.py', 'vendor_features.py', 'feature_math.py')], PROJECT / 'preprocessing/imu/movement_phase/data.py', PROJECT / 'preprocessing/imu/movement_phase/algorithms.py', PROJECT / 'preprocessing/imu/audit_sway_recordings.py']
    all_subjects = sorted({row['subject'] for row in summary})
    manifest = dict(status='complete', created_utc=datetime.now(timezone.utc).isoformat(), source_stage='clean', analysis_scope='native_imu_only', source_signal_group='Sensors', subjects=all_subjects, updated_subjects=subjects, summary=summary, failures=[], config_sha256=sha256(config_path), arguments=dict(tasks=['sway'], config=str(config_path), data_root=str(args.data_root)), source_code_sha256={str(path.relative_to(PROJECT)): sha256(path) for path in code}, backup=str(backup), layout='SubXXX/imu/native_sway_<original recording>/; combined features in features_long.csv')
    (root / 'native_sway_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    rebuild_tables(root)
    print(f'Updated {len(summary)} native sway trials for {len(subjects)} subjects in {root}', flush=True)
    lock.close()
    return 0
