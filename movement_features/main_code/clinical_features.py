"""Import reviewed clinical measurements without inferring them from RGB video or IMUs."""

import hashlib
import json
from pathlib import Path
import re


CLINICAL_SPECS = [('Fried frailty phenotype score', 'fried_score', 'score', (0, 5), 'https://pubmed.ncbi.nlm.nih.gov/11253156/'), ('Clinical Frailty Scale score', 'cfs_summary_score', 'score', (1, 9), 'https://pubmed.ncbi.nlm.nih.gov/16129869/'), ('Muscle thickness', 'muscle_thickness', 'cm', (0, 20), 'https://ojs.library.queensu.ca/index.php/pocus/article/view/17659'), ('Recorded clinical gait speed', 'gait_speed_mean', 'm/s', (0, 5), 'https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008935')]
CLINICAL_SPECS.append(('Recorded grip strength', 'grip_mean', 'source units', (0, 150), 'https://doi.org/10.1093/ageing/afy169'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def numeric_measurement(field, unit, bounds):
    if field.get('status') not in ('recorded', 'corrected') or field.get('needs_review'):
        return None, 'Clinical field is blank, unresolved, or marked for review.'
    text = re.sub(r'\[[^\]]*\]|\([^)]*\)', '', field.get('value', '')).strip()
    numbers = re.findall(r'[-+]?\d+(?:[.,]\d+)?', text)
    if len(numbers) != 1:
        return None, 'Clinical field does not contain one unambiguous number.'
    if unit not in ('score', 'source units') and not (field.get('printed_unit', '').lower() == unit or unit in text.lower().replace(' ', '')):
        return None, 'Required clinical measurement unit is not documented.'
    value = float(numbers[0].replace(',', '.'))
    if not bounds[0] <= value <= bounds[1] or (unit == 'score' and value != int(value)):
        return None, 'Value is outside the permitted measurement/score range.'
    if unit != 'score' and value <= 0:
        return None, 'A positive clinical measurement is required.'
    return value, 'Retained recorded clinical measurement; not estimated from motion signals.'


def reviewed_fields(subject, clinical_dir):
    number = int(subject.lower().removeprefix('sub'))
    stem = f'Subject{number:02d}'
    root = Path(clinical_dir)
    review = root / 'csv_files/review' / stem
    transcription = review / 'transcription.json'
    fields, provenance = {}, {}
    if transcription.is_file():
        data = json.loads(transcription.read_text())
        receipt = json.loads((review / 'export.json').read_text())
        inputs = dict(source_sha256=root / f'{stem}.pdf', transcription_sha256=transcription, csv_sha256=root / 'csv_files' / f'{stem}.csv')
        hashes = {key: sha256(path) for key, path in inputs.items()}
        if any(receipt.get(key) != value for key, value in hashes.items()) or data.get('source_sha256') != hashes['source_sha256']:
            raise ValueError(f'Clinical source/export hashes do not agree for {subject}')
        if not data.get('review_complete') or sorted(data.get('reviewed_pages', [])) != list(range(1, data['page_count'] + 1)):
            raise ValueError(f'Clinical transcription review is incomplete for {subject}')
        fields = {field['field']: field for field in data['fields']}
        identity, _ = numeric_measurement(fields.get('subject_number', {}), 'score', (1, 999))
        if identity != number:
            raise ValueError(f'Clinical subject identity does not agree for {subject}')
        provenance = dict(source=str(transcription), source_pdf=str(inputs['source_sha256']), source_hashes=hashes, independently_verified=bool(data.get('independently_verified')))
    return fields, provenance


def read_body_mass(subject, clinical_dir):
    fields, provenance = reviewed_fields(subject, clinical_dir)
    field = fields.get('weight', {})
    mass, _ = numeric_measurement(field, 'kg', (0, 500))
    return mass, provenance | dict(field='weight', page=field.get('page'), unit='kg')


def read_anthropometry(subject, clinical_dir):
    fields, provenance = reviewed_fields(subject, clinical_dir)
    values = {}
    for key, name, unit, bounds, scale in [('body_mass_kg', 'weight', 'kg', (0, 500), 1), ('body_height_m', 'height', 'cm', (50, 250), 0.01)]:
        field = fields.get(name, {})
        value, _ = numeric_measurement(field, unit, bounds)
        if value is not None:
            values[key] = value * scale
            values[key.removesuffix('_kg').removesuffix('_m') + '_source'] = provenance | dict(field=name, page=field.get('page'), recorded_unit=unit)
    return values


def read_clinical(subject, clinical_dir):
    fields, provenance = reviewed_fields(subject, clinical_dir)
    number = int(subject.lower().removeprefix('sub'))
    transcription = Path(provenance['source']) if provenance else Path(clinical_dir) / 'csv_files/review' / f'Subject{number:02d}' / 'transcription.json'
    rows = []
    for feature, name, unit, bounds, publication in CLINICAL_SPECS:
        if name == 'gait_speed_mean' and fields.get(name, {}).get('status') in (None, 'blank', 'not_present'):
            name = 'gait_speed_single'
        field = fields.get(name, {})
        value, note = numeric_measurement(field, unit, bounds)
        if feature == 'Recorded clinical gait speed':
            note += ' The clinical walking-distance and endpoint protocol is unspecified; this is a separate reference measurement.'
        if feature == 'Muscle thickness':
            note += ' Ultrasound site, probe pressure and measurement protocol are not specified in the form.'
        if feature == 'Recorded grip strength':
            note += ' Recorded summary only; no strength prediction or unit conversion. Grip units and protocol need verification before diagnostic cutoffs.'
            unit = field.get('printed_unit') or 'source units'
        if feature == 'Clinical Frailty Scale score':
            marked, _ = numeric_measurement(fields.get('cfs_scale_selected', {}), 'score', bounds)
            if marked is not None and value is not None and marked != value:
                value = None
                note = 'Summary and marked Clinical Frailty Scale values disagree; resolve the source record.'
        rows.append(dict(subject=f'Sub{number:03d}', feature=feature, value=value, unit=unit, n=int(value is not None), modality='clinical_record', status='recorded_clinical' if value is not None else 'unavailable', source=str(transcription) if transcription.is_file() else '', method=f'Reviewed clinical form field: {name}', publication=publication, notes=note, source_field=name, source_page=field.get('page'), source_status=field.get('status', 'not_present')))
    return rows, provenance
