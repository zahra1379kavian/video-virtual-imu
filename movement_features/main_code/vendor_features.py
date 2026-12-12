"""Import declared vendor walking summaries with trial status and source hashes."""

import csv
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np

from clinical_features import sha256


VENDOR_SPECS = [('vendor_apa_duration', 'apa_apa_duration', 's', ''), ('vendor_first_step_duration', 'apa_first_step_duration', 's', ''), ('vendor_first_step_rom', 'apa_first_step_range_of_motion', 'degree', ''), ('vendor_forward_apa_peak', 'apa_forward_apa_peak', 'm/s^2', ''), ('vendor_lateral_apa_peak', 'apa_lateral_apa_peak', 'm/s^2', ''), ('vendor_neck_flexion_min', 'joint_neck_flex_ext_min_mean', 'degree', ''), ('vendor_neck_flexion_max', 'joint_neck_flex_ext_max_mean', 'degree', ''), ('vendor_neck_flexion_range', 'joint_neck_flex_ext_range_mean', 'degree', ''), ('vendor_foot_strike_angle', 'lower_limb_foot_strike_angle_l_mean', 'degree', 'left'), ('vendor_foot_strike_angle', 'lower_limb_foot_strike_angle_r_mean', 'degree', 'right')]



def vendor_field_issue(field, status, log):
    messages = [message.strip() for message in log.split(':::') if message.strip() and not message.strip().startswith('Info::')]
    if status != 'valid' and not messages:
        return 'Non-valid trial has no scoped vendor log.'
    for message in messages:
        joint = re.search(r'(Back|Elbow|Wrist|Shoulder|Neck|Knee|Hip)/(Left|Right|Middle) angles will be unavailable', message)
        if joint:
            if field.startswith('joint_' + joint[1].lower() + '_'):
                return message
            continue
        if 'anticipatory postural adjustment' in message.lower():
            if field.startswith('apa_'):
                return message
            continue
        if 'Foot sensor was stationary' in message:
            side = 'l' if 'Left Foot' in message else 'r' if 'Right Foot' in message else None
            if side is None or field.startswith('lower_limb_') and f'_{side}_' in field:
                return message
            continue
        return 'Unscoped vendor failure: ' + message
    return ''


def vendor_walking_features(subject_dir):
    source = Path(subject_dir) / 'imu/walk.csv'
    if not source.is_file():
        return [], {}
    metadata_path = Path(subject_dir) / 'imu/vendor/SubjectMetadata.xml'
    logs = {trial.get('fileName'): trial.findtext('log', '') for trial in ET.parse(metadata_path).getroot().iter('trial')} if metadata_path.is_file() else {}
    rows = []
    with source.open(newline='') as handle:
        trials = list(csv.DictReader(handle))
    for trial in trials:
        status = trial['status'].lower()
        for feature, field, unit, side in VENDOR_SPECS:
            text = trial.get(field, '').strip()
            value = float(text) if text else None
            if value is not None and not np.isfinite(value):
                value = None
            log = logs.get(trial['h5_file'], '')
            issue = vendor_field_issue(field, status, log)
            eligible = value is not None and not issue
            deviation = trial.get(field.removesuffix('_mean') + '_std', '').strip() if field.endswith('_mean') else ''
            sd = float(deviation) if deviation else None
            note = 'Vendor-derived trial summary; not recalculated from native signals. APA timing is not cue-to-step hesitation; head posture does not establish gaze; foot-strike angle does not establish foot slap.'
            if status != 'valid' or issue:
                note += f' Source status={status}; reported field={text!r}. Field eligibility: {issue or "no reported failure affecting this field"}. Vendor log: {log}'
            if value is None:
                note += ' Source field is missing or nonfinite.'
            rows.append(dict(subject=Path(subject_dir).name, trial=Path(trial['h5_file']).stem, task='walk', condition='', modality='imu', feature=feature, measure='vendor trial summary', side=side, value=value if eligible else None, unit=unit, n=1 if eligible else 0, sample_sd=sd if eligible else None, status='vendor_reported_needs_validation' if eligible else 'unavailable', source=str(source), source_field=field, source_status=status, source_stage='vendor_summary', analysis_scope='vendor_reference', condition_status='not_applicable', recorded_condition='', method='Retain vendor walking export field with its original trial identity, status and dictionary unit', publication='Dataset Moveo metric dictionary: data_information/moveo_metric_data_dictionary.csv', quality='' if status == 'valid' else 'vendor_source_status:' + status, notes=note))
    provenance = dict(vendor_metadata=str(metadata_path), vendor_metadata_sha256=sha256(metadata_path)) if metadata_path.is_file() else {}
    return rows, dict(**provenance, source=str(source), source_sha256=sha256(source), task='walk', condition='', alignment={}, analysis_scope='vendor_reference', fields=[field for _, field, _, _ in VENDOR_SPECS])
