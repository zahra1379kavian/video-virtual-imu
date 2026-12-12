import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from consolidate_paired_results import copy_subject, update_availability
from run_paired_features import FIELDS, read_csv, write_csv


class NativeSwayConsolidationTests(unittest.TestCase):
    def test_paired_refresh_preserves_full_native_imu_as_the_measurement_source(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            source, output, archive = [base / name for name in ['source', 'output', 'archive']]
            subject = output / 'Sub012'
            native = subject / 'imu/native_walk'
            native.mkdir(parents=True)
            native_row = dict(subject='Sub012', modality='imu', record_id='native', task='walk', feature='gait_speed', value='1.2', analysis_scope='native_imu_only', source_stage='clean', source_table='imu/native_walk/features.csv')
            write_csv(native / 'features.csv', [native_row], FIELDS)
            (native / 'manifest.json').write_text('{"analysis_scope": "native_imu_only"}')
            write_csv(native / 'events.csv', [], ['time_s'])
            write_csv(subject / 'features.csv', [native_row], FIELDS)
            write_csv(subject / 'keyframe_sources.csv', [dict(subject='Sub012', modality='imu', path='imu/native_walk/events.csv', native_manifest='imu/native_walk/manifest.json')])
            previous = dict(native_imu_trials=[dict(path='imu/native_walk')], native_imu_updated_utc='today', recording_interval_policy='full_clean_recording', native_imu_backup='backup')
            (subject / 'manifest.json').write_text(json.dumps(previous))
            (source / 'video/Sub012').mkdir(parents=True)
            aligned = source / 'imu_run/Sub012/aligned'
            aligned.mkdir(parents=True)
            (aligned / 'manifest.json').write_text('{"analysis_scope": "aligned_imu"}')
            write_csv(aligned / 'features.csv', [], FIELDS)
            row = dict(native_row, record_id='aligned', value='0.8', analysis_scope='aligned_imu', source_stage='aligned', source_table='imu_run/Sub012/aligned/features.csv')
            write_csv(source / 'Sub012_features.csv', [row], FIELDS)
            write_csv(source / 'clinical_reference.csv', [], ['subject'])
            write_csv(source / 'keyframe_sources.csv', [], ['subject', 'modality', 'path'])
            (source / 'run.json').write_text('{}')
            extraction = dict(imu_run='imu_run', data_root=str(base), completed_utc='today', clinical_provenance={})
            with patch('consolidate_paired_results.copy_phases', return_value=[]):
                copy_subject(source, extraction, dict(subject='Sub012', imu_trials=[], pose_folders=[]), output, archive)
            row, = read_csv(subject / 'features.csv')
            self.assertEqual((row['record_id'], row['value'], row['analysis_scope']), ('native', '1.2', 'native_imu_only'))
            self.assertFalse((subject / 'imu/aligned').exists())
            self.assertEqual(json.loads((subject / 'manifest.json').read_text())['input']['native_imu_trials'], previous['native_imu_trials'])

    def test_aligned_refresh_preserves_native_features_and_condition_evidence(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            source, output, archive = [base / name for name in ['source', 'output', 'archive']]
            subject = output / 'Sub001'
            native = subject / 'imu/native_sway_trial'
            native.mkdir(parents=True)
            (subject / 'provenance').mkdir()
            (subject / 'provenance/condition_evidence.json').write_text('{"confirmed": true}')
            native_row = dict(subject='Sub001', modality='imu', record_id='native', task='sway', feature='sway', value='0.123', analysis_scope='native_imu_only', source_stage='clean', source_table='imu/native_sway_trial/features.csv')
            write_csv(native / 'features.csv', [native_row], FIELDS)
            write_csv(native / 'events.csv', [], ['time_s', 'video_time_s'])
            (native / 'manifest.json').write_text('{}')
            write_csv(subject / 'features.csv', [native_row], FIELDS)
            write_csv(subject / 'keyframe_sources.csv', [dict(subject='Sub001', path='imu/native_sway_trial/events.csv', native_manifest='imu/native_sway_trial/manifest.json', task='sway', analysis_scope='native_imu_only')])
            native_trials = [dict(output=str(native))]
            (subject / 'manifest.json').write_text(json.dumps(dict(native_sway_trials=native_trials, native_sway_updated_utc='2026-10-15')))
            walk = subject / 'imu/recovered_walk_01'
            walk.mkdir()
            walk_row = dict(native_row, record_id='walk', task='walk', source='clean_walk.h5', source_table='imu/recovered_walk_01/features.csv')
            write_csv(walk / 'features.csv', [walk_row], FIELDS)
            write_csv(subject / 'features.csv', [native_row, walk_row], FIELDS)
            previous = json.loads((subject / 'manifest.json').read_text())
            previous.update(recovered_walk_trials=[dict(source='clean_walk.h5', path='imu/recovered_walk_01')], walk_recovered_utc='2026-10-26')
            (subject / 'manifest.json').write_text(json.dumps(previous))
            (source / 'video/Sub001').mkdir(parents=True)
            imu = source / 'imu_run/Sub001'
            imu.mkdir(parents=True)
            aligned_row = dict(subject='Sub001', modality='imu', record_id='aligned', feature='stride_time', value='1.0', source_table='imu_run/Sub001/features.csv')
            vendor_row = dict(subject='Sub001', modality='imu', record_id='vendor', feature='vendor_foot_strike_angle', value='12', source_stage='vendor_summary', analysis_scope='vendor_reference', source_table='imu_run/Sub001/features.csv')
            write_csv(imu / 'features.csv', [aligned_row], FIELDS)
            write_csv(source / 'Sub001_features.csv', [aligned_row, vendor_row], FIELDS)
            write_csv(source / 'clinical_reference.csv', [], ['subject', 'value'])
            write_csv(source / 'keyframe_sources.csv', [], ['subject', 'path'])
            (source / 'run.json').write_text('{}')
            extraction = dict(imu_run='imu_run', data_root=str(base), completed_utc='2026-10-15', clinical_provenance={})
            extraction['preserved_subject_metadata'] = {'Sub001': dict(sway_signal_method='preserved corrected signal')}
            aligned_path = base / 'aligned/recording.h5'
            aligned_path.parent.mkdir()
            (aligned_path.parent / 'alignment.json').write_text('{}')
            item = dict(subject='Sub001', imu_trials=[dict(path=str(aligned_path), id='trial', task='walk', condition='')], pose_folders=['pose'])
            recovered = imu / 'turn/recovered_movement_phase'
            recovered.mkdir(parents=True)
            metadata = dict(clean_source=str(base / 'clean/turn.h5'), alignment=dict(id='trial'), quality=[], task='turn_360', condition='', source_status='valid', source=str(aligned_path))
            (recovered / 'metadata.json').write_text(json.dumps(metadata))
            for name in ['phases.h5', 'events.csv', 'phase_intervals.csv', 'phases.png']:
                (recovered / name).write_text('recovered phase artifact')
            with patch('consolidate_paired_results.copy_phases', return_value=[]):
                copy_subject(source, extraction, item, output, archive)
            rows = read_csv(subject / 'features.csv')
            self.assertEqual({row['record_id'] for row in rows}, {'aligned', 'native', 'vendor', 'walk'})
            self.assertEqual(next(row for row in rows if row['record_id'] == 'vendor')['analysis_scope'], 'vendor_reference')
            self.assertEqual(next(row for row in rows if row['record_id'] == 'vendor')['source_stage'], 'vendor_summary')
            self.assertTrue((subject / 'alignment/trial.json').is_file())
            self.assertEqual(next(row for row in rows if row['record_id'] == 'native')['value'], '0.123')
            self.assertEqual((subject / 'provenance/condition_evidence.json').read_text(), '{"confirmed": true}')
            self.assertTrue((native / 'features.csv').is_file())
            self.assertTrue((walk / 'features.csv').is_file())
            self.assertEqual(len(json.loads((subject / 'manifest.json').read_text())['recovered_walk_trials']), 1)
            self.assertEqual(json.loads((subject / 'manifest.json').read_text())['input']['native_sway_trials'], native_trials)
            self.assertEqual(read_csv(subject / 'keyframe_sources.csv')[0]['native_manifest'], 'imu/native_sway_trial/manifest.json')
            self.assertEqual(json.loads((subject / 'manifest.json').read_text())['sway_signal_method'], 'preserved corrected signal')
            self.assertEqual((subject / 'movement_phase/turn/phases.png').read_text(), 'recovered phase artifact')
            self.assertEqual(read_csv(subject / 'phase_summary.csv')[0]['intervals_file'], 'movement_phase/turn/phase_intervals.csv')

    def test_native_only_subject_is_selected_without_claiming_paired_features(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            subject = output / 'Sub002'
            subject.mkdir()
            (subject / 'manifest.json').write_text(json.dumps(dict(native_sway_trials=[{}, {}], input=dict(pose_folders=[], imu_trials=[]))))
            write_csv(output / 'subjects_001_026_availability.csv', [dict(subject='Sub002', pose_clips=19)])
            inventory = [dict(subject='Sub002', selected=False, pose_clips=17, reason='missing aligned IMU data')]
            update_availability(output, inventory)
            row, = read_csv(output / 'subject_availability.csv')
            self.assertEqual(row['selected'], 'True')
            self.assertEqual(row['pose_clips'], '19')
            self.assertEqual(row['native_imu_sway_trials'], '2')
            self.assertEqual(row['paired_feature_export_available'], 'False')
            self.assertIn('paired feature export unavailable', row['reason'])


if __name__ == '__main__':
    unittest.main()
