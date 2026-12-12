"""Audit raw-to-clean sway signals and existing alignment decisions without changing inputs."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from preprocessing.imu.preprocess_imu import lowpass
from preprocessing.imu.movement_phase.data import json_value


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit_recording(path, labels, xml_trials):
    raw_path = path.parent.parent / 'rawData' / path.name
    sensor_rows = []
    with h5py.File(raw_path, 'r') as raw, h5py.File(path, 'r') as clean:
        attrs = dict(clean.attrs)
        times = clean['Time'][:]
        raw_times = raw['Sensors/6360/Time'][:].astype(np.int64)
        cut = int(np.searchsorted(raw_times, times[0]))
        t = clean['t'][:]
        dt = np.diff(t)
        checks = dict(raw_time_strict=bool(np.all(np.diff(raw_times) > 0)), time_is_raw_suffix=bool(np.array_equal(times, raw_times[cut:])), clean_clock_exact=bool(np.allclose(t, (times - times[0]) / 1e6, atol=1e-9, rtol=0)), trim_is_first_sample_at_3s=cut == int(np.searchsorted((raw_times - raw_times[0]) / 1e6, attrs['cut_s'])), no_native_gaps=bool(np.max(dt) <= 1.5 * np.median(dt)), sensor_count_matches=set(raw['Sensors']) == set(clean['Sensors']))
        for sid, sensor in clean['Sensors'].items():
            source = raw[f'Sensors/{sid}']
            acc = source['Accelerometer'][:]
            gyro = source['Gyroscope'][:]
            rotation = sensor.attrs['R_body_from_sensor']
            bias = sensor.attrs['gyro_bias_rad_s']
            expected_acc = (acc @ rotation.T)[cut:]
            expected_gyro = ((gyro - bias) @ rotation.T)[cut:]
            raw_q = raw[f'Processed/{sid}/Orientation'][:]
            clean_q = sensor['Orientation'][:]
            expected_q = Rotation.from_quat(raw_q[cut:, [1, 2, 3, 0]]) * Rotation.from_matrix(rotation).inv()
            difference = expected_q.inv() * Rotation.from_quat(clean_q[:, [1, 2, 3, 0]])
            filtered_acc = lowpass(expected_acc, sensor.attrs['acc_cutoff_hz'], attrs['fs_hz'])
            filtered_gyro = lowpass(expected_gyro, sensor.attrs['gyro_cutoff_hz'], attrs['fs_hz'])
            if sensor.attrs['filtered_demeaned']:
                filtered_acc -= filtered_acc.mean(axis=0)
                filtered_gyro -= filtered_gyro.mean(axis=0)
            sensor_checks = dict(shared_raw_time=bool(np.array_equal(source['Time'][:], raw_times)), acc_unit=source['Accelerometer'].attrs['Units'].decode(), gyro_unit=source['Gyroscope'].attrs['Units'].decode(), time_unit=source['Time'].attrs['Units'].decode(), acc_matches=bool(np.allclose(sensor['Accelerometer'][:], expected_acc, atol=2e-6, rtol=1e-7)), gyro_matches=bool(np.allclose(sensor['Gyroscope'][:], expected_gyro, atol=1e-7, rtol=1e-7)), orientation_matches=bool(np.max(difference.magnitude()) < 1e-6), orientation_norm_error=float(np.max(np.abs(np.linalg.norm(clean_q, axis=1) - 1))), filter_acc_matches=bool(np.allclose(sensor['Filtered/Accelerometer'][:], filtered_acc, atol=2e-6, rtol=1e-6)), filter_gyro_matches=bool(np.allclose(sensor['Filtered/Gyroscope'][:], filtered_gyro, atol=1e-7, rtol=1e-6)))
            sensor_checks['signals_finite'] = bool(all(np.isfinite(sensor[name][:]).all() for name in ['Accelerometer', 'Gyroscope', 'Orientation', 'Angles']))
            sensor_checks['raw_units_valid'] = sensor_checks['acc_unit'] == 'm/s^2' and sensor_checks['gyro_unit'] == 'rad/s' and sensor_checks['time_unit'] == 'microseconds'
            sensor_checks['passed'] = all(sensor_checks[key] for key in ['shared_raw_time', 'acc_matches', 'gyro_matches', 'orientation_matches', 'filter_acc_matches', 'filter_gyro_matches', 'signals_finite', 'raw_units_valid']) and sensor_checks['orientation_norm_error'] < 1e-5
            sensor_rows.append(dict(subject=attrs['subject'], trial=path.stem, sensor=sid, position=sensor.attrs['position'], quiet_ok=bool(sensor.attrs['quiet_ok']), frame_ok=bool(sensor.attrs['frame_ok']), warnings=sensor.attrs['warnings'], gyro_bias_source=sensor.attrs['gyro_bias_source'], acc_cutoff_hz=sensor.attrs['acc_cutoff_hz'], **sensor_checks))
        label = labels[path.name]
        xml = xml_trials[path.name]
        checks.update(all_sensor_transforms_match=all(row['passed'] for row in sensor_rows), label_matches_clean=label['condition'] == attrs['condition'], original_label_matches_xml=label['condition_raw'] == xml['conditionName'], source_status_matches_xml=label['status'] == attrs['status'] == xml['status'])
        lumbar = next(row for row in sensor_rows if row['sensor'] == '6360')
        row = dict(subject=attrs['subject'], trial=path.stem, raw_path=str(raw_path), clean_path=str(path), raw_sha256=sha256(raw_path), clean_sha256=sha256(path), recorded_condition=attrs['condition'], original_condition=xml['conditionName'], source_status=attrs['status'], vendor_log=xml.get('log', ''), raw_samples=len(raw_times), clean_samples=len(t), actual_cut_s=float((times[0] - raw_times[0]) / 1e6), duration_s=float(t[-1] - t[0]), fs_hz=float(1 / np.median(dt)), max_gap_s=float(np.max(dt)), lumbar_quiet_ok=lumbar['quiet_ok'], lumbar_frame_ok=lumbar['frame_ok'], checks_passed=all(checks.values()), native_eligible=all(checks.values()) and lumbar['frame_ok'], **checks)
    return row, sensor_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--subjects', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--condition-reviews', type=Path, help='Hash-bound, evidence-backed recording reviews; labels are never inferred from attempt order')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reviews = json.loads(args.condition_reviews.read_text()) if args.condition_reviews else {}
    recordings, sensors, alignments, inputs = [], [], [], []
    for name in args.subjects:
        subject = args.data_root / name
        table = subject / 'imu/sway.csv'
        xml_path = subject / 'imu/vendor/SubjectMetadata.xml'
        with table.open() as handle:
            labels = {row['h5_file']: row for row in csv.DictReader(handle)}
        xml_trials = {trial.attrib['fileName']: trial.attrib | dict(log=trial.findtext('log', '')) for trial in ET.parse(xml_path).getroot().iter('trial') if trial.attrib.get('testName') == 'Sway'}
        inputs.extend(dict(path=str(path), sha256=sha256(path)) for path in [table, xml_path])
        for path in sorted((subject / 'imu/cleanData').glob('*Sway.h5')):
            row, sensor_rows = audit_recording(path, labels, xml_trials)
            recordings.append(row)
            sensors.extend(sensor_rows)
            inputs.extend([dict(path=row['raw_path'], sha256=row['raw_sha256']), dict(path=row['clean_path'], sha256=row['clean_sha256'])])
        for path in sorted((subject / 'imu/alignedData').glob('*sway*/alignment.json')):
            report = json.loads(path.read_text())
            inputs.append(dict(path=str(path), sha256=sha256(path)))
            for channel, mapping in report.get('imu_camera_maps', {}).items():
                motion = mapping.get('motion', {})
                alignments.append(dict(subject=name, trial=report['id'], condition=report['condition'], channel=channel, status=report['status'], camera_status=mapping['status'], method=mapping['method'], source=str(path), reasons=';'.join(mapping.get('reasons', [])), source_motion_rad_s=motion.get('source_std_rad_s'), reference_motion_rad_s=motion.get('reference_std_rad_s'), min_motion_rad_s=report['settings']['min_motion_rad_s'], independently_validated=bool(mapping.get('independently_validated', False))))
        print(f'{name}: audited raw, clean, vendor labels and saved alignments', flush=True)
    write_csv(args.output / 'recording_audit.csv', recordings)
    write_csv(args.output / 'sensor_audit.csv', sensors)
    write_csv(args.output / 'alignment_audit.csv', alignments)
    write_csv(args.output / 'input_hashes.csv', inputs)
    config = dict(audit_directory=str(args.output.resolve()))
    for row in recordings:
        review = dict(native_eligible=row['native_eligible'], raw_sha256=row['raw_sha256'], clean_sha256=row['clean_sha256'])
        config.setdefault(row['subject'], dict(trials={}))['trials'][row['trial']] = dict(source_audit=review)
        condition_review = reviews.get(row['subject'], {}).get(row['trial'])
        if condition_review:
            config[row['subject']]['trials'][row['trial']]['condition_review'] = condition_review
    (args.output / 'extraction_config.json').write_text(json.dumps(config, indent=2) + '\n')
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), arguments=vars(args), raw_files_modified=False, recordings=len(recordings), sensors=len(sensors), failed_checks=[row['clean_path'] for row in recordings if not row['checks_passed']], code_sha256=sha256(Path(__file__)))
    (args.output / 'audit.json').write_text(json.dumps(manifest, indent=2, default=json_value) + '\n')
    return bool(manifest['failed_checks'])


if __name__ == '__main__':
    raise SystemExit(main())
