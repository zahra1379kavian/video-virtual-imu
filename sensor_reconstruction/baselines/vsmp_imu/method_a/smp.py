"""A2-A6: the Semantic Motion Program (SMP) of VSMP-IMU: prompt, parsing, repair, aggregation,
refinement and the text prompt for HY-Motion.

The prompt and the JSON schema are copied verbatim from the paper (Appendix A.2; see
docs/paper_spec.md sections 1.4 and 1.5). Where the paper gives no rule, the choice made here is
marked "OUR CHOICE" and listed in results/method_a/deviations.md by `write_deviations()`.
Pure Python: no model and no GPU are needed, so every rule is covered by unit tests.
"""
from collections import Counter
from difflib import SequenceMatcher, get_close_matches
import json
import re
import statistics

# ----------------------------------------------------------------------------- A2: prompt and schema (verbatim)

PROMPT = """You are given a video clip of one human activity. Extract a Semantic Motion Program (SMP) that
describes the activity for wearable IMU synthesis.

Return only valid JSON matching the schema below. Do not include extra commentary.

Identify: (1) the activity label, (2) the ordered motion primitives, (3) primitive durations or relative
phase lengths if visible, (4) involved body parts, (5) temporal structure, including repetition count,
periodicity, ordering, and transitions, (6) execution attributes, including tempo, amplitude, dominant
side, symmetry, and global displacement, (7) object or contact information, (8) invariant fields that
must not change during augmentation, (9) variant fields that may change while preserving the
activity label, (10) field-wise uncertainty scores in [0, 1], where 0 means high confidence and 1 means
maximum uncertainty.

Use conservative uncertainty values when the video is occluded, ambiguous, cropped, or contains
multiple possible activities."""

SCHEMA = """{
  "activity_label": "string",

  "motion_primitives": [
    {
      "name": "string",
      "order_index": "integer",
      "description": "string",
      "body_parts": ["string"],
      "relative_duration": "float_or_unknown",
      "contact": ["string"]
    }
  ],

  "primitive_sequence": ["string"],

  "primitive_durations": {
    "type": "absolute|relative|unknown",
    "values": ["float_or_unknown"]
  },

  "body_parts": {
    "mandatory": ["string"],
    "optional": ["string"],
    "dominant_moving_segments": ["string"]
  },

  "temporal_structure": {
    "is_repetitive": "boolean",
    "repetition_count": "integer_or_unknown",
    "periodicity": "none|single|cyclic|unknown",
    "ordering": "ordered|weakly_ordered|unordered",
    "transition_type": "discrete|continuous|unknown"
  },

  "execution_attributes": {
    "tempo": "slow|medium|fast|unknown",
    "amplitude": "small|medium|large|unknown",
    "dominant_side": "left|right|bilateral|none|unknown",
    "symmetry": "symmetric|asymmetric|unknown",
    "global_displacement": "stationary|small|large|unknown"
  },

  "object_contact": {
    "objects": ["string"],
    "body_contact": ["string"],
    "environment_contact": ["string"],
    "required_contact": ["string"]
  },

  "constraints": {
    "invariant_fields": [
      "activity_label",
      "primitive_sequence",
      "mandatory_body_parts",
      "required_contact",
      "stationary_or_mobile"
    ],
    "variant_fields": [
      "tempo",
      "amplitude",
      "repetition_count",
      "primitive_duration",
      "dominant_side",
      "symmetry",
      "global_displacement"
    ],
    "rules": {
      "preserve_activity_label": true,
      "preserve_core_primitive_order": true,
      "preserve_mandatory_body_parts": true,
      "preserve_required_contact": true,
      "dominant_side_swap_allowed_only_if_side_agnostic": true,
      "symmetry_change_allowed_only_if_label_preserving": true,
      "global_displacement_change_must_preserve_stationary_or_mobile_semantics": true
    }
  },

  "uncertainty": {
    "activity_label": "float",
    "motion_primitives": "float",
    "primitive_duration": "float",
    "body_parts": "float",
    "temporal_structure": "float",
    "repetition_count": "float",
    "tempo": "float",
    "amplitude": "float",
    "dominant_side": "float",
    "symmetry": "float",
    "global_displacement": "float",
    "object_contact": "float"
  }
}"""

FULL_PROMPT = PROMPT + '\n\nThe required JSON schema is:\n\n' + SCHEMA

ENUMS = {('primitive_durations', 'type'): ['absolute', 'relative', 'unknown'],
         ('temporal_structure', 'periodicity'): ['none', 'single', 'cyclic', 'unknown'],
         ('temporal_structure', 'ordering'): ['ordered', 'weakly_ordered', 'unordered'],
         ('temporal_structure', 'transition_type'): ['discrete', 'continuous', 'unknown'],
         ('execution_attributes', 'tempo'): ['slow', 'medium', 'fast', 'unknown'],
         ('execution_attributes', 'amplitude'): ['small', 'medium', 'large', 'unknown'],
         ('execution_attributes', 'dominant_side'): ['left', 'right', 'bilateral', 'none', 'unknown'],
         ('execution_attributes', 'symmetry'): ['symmetric', 'asymmetric', 'unknown'],
         ('execution_attributes', 'global_displacement'): ['stationary', 'small', 'large', 'unknown']}
ORDINAL = {'tempo': ['slow', 'medium', 'fast'], 'amplitude': ['small', 'medium', 'large'],
           'global_displacement': ['stationary', 'small', 'large']}
TOP_KEYS = ['activity_label', 'motion_primitives', 'primitive_sequence', 'primitive_durations', 'body_parts', 'temporal_structure',
            'execution_attributes', 'object_contact', 'constraints', 'uncertainty']
SUB_KEYS = {'primitive_durations': ['type', 'values'], 'body_parts': ['mandatory', 'optional', 'dominant_moving_segments'],
            'temporal_structure': ['is_repetitive', 'repetition_count', 'periodicity', 'ordering', 'transition_type'],
            'execution_attributes': ['tempo', 'amplitude', 'dominant_side', 'symmetry', 'global_displacement'],
            'object_contact': ['objects', 'body_contact', 'environment_contact', 'required_contact'],
            'uncertainty': ['activity_label', 'motion_primitives', 'primitive_duration', 'body_parts', 'temporal_structure',
                            'repetition_count', 'tempo', 'amplitude', 'dominant_side', 'symmetry', 'global_displacement', 'object_contact']}
PRIMITIVE_KEYS = ['name', 'order_index', 'description', 'body_parts', 'relative_duration', 'contact']
CONSTRAINTS = json.loads(SCHEMA)['constraints']          # printed as constants in the paper's schema


# ----------------------------------------------------------------------------- A3: parsing and deterministic repair

def parse_json(text):
    """The first complete JSON object in a model answer, or None (a malformed answer is not repaired)."""
    text = re.sub(r'^```(?:json)?|```$', '', text.strip(), flags=re.MULTILINE).strip()
    start = text.find('{')
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def closest_keys(found, valid, log, where):
    """Paper rule 2: malformed field names are mapped to the closest valid schema key (OUR CHOICE: difflib ratio >= 0.6)."""
    out = {}
    for key, value in found.items():
        name = str(key).strip().lower().replace(' ', '_').replace('-', '_')
        if name not in valid:
            match = get_close_matches(name, valid, n=1, cutoff=.6)
            if not match:
                log.append(f'{where}: dropped unknown key "{key}"')
                continue
            log.append(f'{where}: key "{key}" mapped to "{match[0]}"')
            name = match[0]
        out.setdefault(name, value)
    return out


def text_list(value):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [clean(v) for v in value if isinstance(v, (str, int, float)) and clean(v) and clean(v) != 'unknown']


def clean(value):
    return re.sub(r'\s+', ' ', str(value).replace('_', ' ').strip().strip('.').lower())


def number_or_unknown(value, integer=False):
    if isinstance(value, bool) or value is None:
        return 'unknown'
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 'unknown'
    if number != number or number < 0 or number > 1e4:
        return 'unknown'
    if integer:
        return int(round(number)) if abs(number - round(number)) < 1e-6 else 'unknown'
    return number


def repair(raw):
    """One parsed answer -> (SMP in schema form, repair log), or (None, reason) when a mandatory field is missing.

    Paper section 3.3: (1) missing optional attributes are filled with `unknown`, (2) malformed field names
    are mapped to the closest valid schema key, (3) incompatible values are rejected and reinitialised with
    conservative defaults. OUR CHOICE: mandatory = the activity label and the primitive sequence;
    conservative defaults = `unknown` for categories and numbers, uncertainty 1.0, empty lists.
    """
    log = []
    data = closest_keys(raw, TOP_KEYS, log, 'top level')
    label = data.get('activity_label')
    if not isinstance(label, str) or not clean(label) or clean(label) == 'unknown':
        return None, 'missing mandatory field: activity_label'
    primitives = []
    for item in data.get('motion_primitives') if isinstance(data.get('motion_primitives'), list) else []:
        if isinstance(item, str):
            item = dict(name=item)
        if not isinstance(item, dict):
            continue
        item = closest_keys(item, PRIMITIVE_KEYS, log, 'motion_primitives')
        if not isinstance(item.get('name'), str) or not clean(item['name']):
            continue
        primitives.append(dict(name=clean(item['name']), order_index=number_or_unknown(item.get('order_index'), True),
                               description=str(item.get('description') or 'unknown').strip(), body_parts=text_list(item.get('body_parts')),
                               relative_duration=number_or_unknown(item.get('relative_duration')), contact=text_list(item.get('contact'))))
    if primitives and all(p['order_index'] != 'unknown' for p in primitives):
        primitives.sort(key=lambda p: p['order_index'])
    sequence = text_list(data.get('primitive_sequence'))
    if not sequence and primitives:
        sequence = [p['name'] for p in primitives]
        log.append('primitive_sequence rebuilt from motion_primitives')
    if not sequence:
        return None, 'missing mandatory field: primitive_sequence'
    smp = dict(activity_label=clean(label), motion_primitives=primitives, primitive_sequence=sequence)
    for section, keys in SUB_KEYS.items():
        found = data.get(section)
        found = closest_keys(found, keys, log, section) if isinstance(found, dict) else {}
        if not isinstance(data.get(section), dict):
            log.append(f'{section}: missing, filled with unknown')
        smp[section] = found
    durations = smp['primitive_durations']
    values = durations.get('values') if isinstance(durations.get('values'), list) else []
    durations['values'] = [number_or_unknown(v) for v in values]
    for key in SUB_KEYS['body_parts']:
        smp['body_parts'][key] = text_list(smp['body_parts'].get(key))
    for key in SUB_KEYS['object_contact']:
        smp['object_contact'][key] = text_list(smp['object_contact'].get(key))
    temporal = smp['temporal_structure']
    temporal['repetition_count'] = number_or_unknown(temporal.get('repetition_count'), True)
    for (section, key), allowed in ENUMS.items():
        value = clean(smp[section].get(key, 'unknown')).replace(' ', '_')
        if value not in allowed:
            log.append(f'{section}.{key}: "{smp[section].get(key)}" rejected, set to unknown')
            value = 'unknown' if 'unknown' in allowed else 'weakly_ordered'
        smp[section][key] = value
    flag = temporal.get('is_repetitive')
    if isinstance(flag, str) and flag.strip().lower() in ('true', 'false'):
        flag = flag.strip().lower() == 'true'
    if not isinstance(flag, bool):
        flag = temporal['periodicity'] == 'cyclic'
        log.append('temporal_structure.is_repetitive: not a boolean, derived from periodicity')
    temporal['is_repetitive'] = flag
    for key in SUB_KEYS['uncertainty']:
        value = number_or_unknown(smp['uncertainty'].get(key))
        if value == 'unknown' or value > 1:
            log.append(f'uncertainty.{key}: invalid, set to 1.0')
            value = 1.0
        smp['uncertainty'][key] = float(value)
    smp['constraints'] = json.loads(json.dumps(CONSTRAINTS))
    return smp, log


# ----------------------------------------------------------------------------- A3: aggregation of the five answers

def majority(values):
    """Majority vote; `unknown` wins only if nothing else was reported; ties go to the earliest answer (OUR CHOICE)."""
    known = [v for v in values if v != 'unknown']
    if not known:
        return 'unknown', 1.0
    counts = Counter(known)
    best = max(counts.values())
    winner = next(v for v in known if counts[v] == best)
    return winner, counts[winner] / len(values)


def ordinal_median(values, levels):
    """Median valid value on an ordered scale (lower median for an even count, OUR CHOICE)."""
    valid = [levels.index(v) for v in values if v in levels]
    if not valid:
        return 'unknown', 1.0
    winner = levels[statistics.median_low(valid)]
    return winner, sum(v == winner for v in values) / len(values)


def sequence_agreement(a, b):
    """OUR CHOICE for "pairwise agreement" between two primitive sequences: difflib ratio on the name lists."""
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def vote_list(lists):
    """An item is kept when at least half of the answers list it (OUR CHOICE for list fields)."""
    counts = Counter(item for items in lists for item in dict.fromkeys(items))
    order = list(dict.fromkeys(item for items in lists for item in items))
    kept = [item for item in order if counts[item] * 2 >= len(lists)]
    union = set(order)
    agreement = (sum(len(set(items) & set(kept)) / max(1, len(set(items) | set(kept))) for items in lists) / len(lists)) if union else 1.0
    return kept, agreement


def aggregate(answers, minimum=3):
    """Deterministic aggregation of the valid answers (paper A.2). Returns (SMP, info) or (None, info).

    Categorical fields: majority vote. Primitive sequence: the one with the highest average pairwise
    agreement. Numeric and ordinal fields: median valid value. Uncertainty: mean reported value,
    increased when the answers disagree (OUR CHOICE: u = m + (1 - m) * (1 - agreement)).
    """
    n = len(answers)
    if n < minimum:
        return None, dict(valid_answers=n, discarded=True, reason=f'fewer than {minimum} valid answers')
    agreement = {}
    label, agreement['activity_label'] = majority([a['activity_label'] for a in answers])
    sequences = [a['primitive_sequence'] for a in answers]
    scores = [sum(sequence_agreement(s, t) for j, t in enumerate(sequences) if j != i) / max(1, n - 1) for i, s in enumerate(sequences)]
    chosen = max(range(n), key=lambda i: (scores[i], -i))
    agreement['motion_primitives'] = scores[chosen]
    source = answers[chosen]
    same_length = [a['primitive_durations']['values'] for a in answers if len(a['primitive_durations']['values']) == len(source['primitive_sequence'])]
    values = []
    for index in range(len(source['primitive_sequence']) if same_length else 0):
        valid = [v[index] for v in same_length if v[index] != 'unknown']
        values.append(statistics.median(valid) if valid else 'unknown')
    duration_type, agreement['primitive_duration'] = majority([a['primitive_durations']['type'] for a in answers])
    body, body_agreement = {}, []
    for key in SUB_KEYS['body_parts']:
        body[key], score = vote_list([a['body_parts'][key] for a in answers])
        body_agreement.append(score)
    agreement['body_parts'] = sum(body_agreement) / len(body_agreement)
    contact, contact_agreement = {}, []
    for key in SUB_KEYS['object_contact']:
        contact[key], score = vote_list([a['object_contact'][key] for a in answers])
        contact_agreement.append(score)
    agreement['object_contact'] = sum(contact_agreement) / len(contact_agreement)
    temporal, temporal_agreement = {}, []
    repetitive, score = majority([a['temporal_structure']['is_repetitive'] for a in answers])
    temporal['is_repetitive'] = repetitive
    temporal_agreement.append(score)
    counts = [a['temporal_structure']['repetition_count'] for a in answers]
    valid = [c for c in counts if c != 'unknown']
    temporal['repetition_count'] = statistics.median_low(valid) if valid else 'unknown'
    agreement['repetition_count'] = sum(c == temporal['repetition_count'] for c in counts) / n
    for key in ['periodicity', 'ordering', 'transition_type']:
        temporal[key], score = majority([a['temporal_structure'][key] for a in answers])
        temporal_agreement.append(score)
    agreement['temporal_structure'] = sum(temporal_agreement) / len(temporal_agreement)
    execution = {}
    for key in ['tempo', 'amplitude', 'global_displacement']:
        execution[key], agreement[key] = ordinal_median([a['execution_attributes'][key] for a in answers], ORDINAL[key])
    for key in ['dominant_side', 'symmetry']:
        execution[key], agreement[key] = majority([a['execution_attributes'][key] for a in answers])
    execution = {key: execution[key] for key in SUB_KEYS['execution_attributes']}
    uncertainty = {}
    for key in SUB_KEYS['uncertainty']:
        mean = sum(a['uncertainty'][key] for a in answers) / n
        uncertainty[key] = round(mean + (1 - mean) * (1 - agreement[key]), 4)
    smp = dict(activity_label=label, motion_primitives=source['motion_primitives'], primitive_sequence=source['primitive_sequence'],
               primitive_durations=dict(type=duration_type, values=values), body_parts=body, temporal_structure=temporal,
               execution_attributes=execution, object_contact=contact, constraints=json.loads(json.dumps(CONSTRAINTS)), uncertainty=uncertainty)
    disagreement = any(score < 1 - 1e-9 for score in agreement.values())
    return smp, dict(valid_answers=n, discarded=False, agreement={k: round(v, 4) for k, v in agreement.items()},
                     chosen_sequence_answer=chosen, five_response_disagreement=disagreement)


# ----------------------------------------------------------------------------- A4: refinement with a rule list per task

# The paper states the four checks in one sentence each and gives no rule tables. The task of every clip is
# known here, so the rules are a short list per task (PLAN.md A4). `allowed` are word stems a movement step
# may contain; `forbidden` stems contradict the task.
TASK_RULES = {
    'walk': dict(label='walking', label_stems=['walk', 'gait', 'ambulat', 'stroll', 'pacing', 'march'],
                 allowed=['walk', 'step', 'stride', 'swing', 'stance', 'heel', 'toe', 'push', 'lift', 'place', 'advance', 'forward', 'move',
                          'shift', 'turn', 'pivot', 'stand', 'stop', 'start', 'approach', 'continue', 'hold', 'grip', 'roll', 'arm', 'leg', 'foot'],
                 forbidden=['sit', 'lie', 'jump', 'squat', 'run', 'kneel', 'crawl'], core=['walk forward'], mobile=True,
                 body=['legs', 'feet'], contact=['floor']),
    'turn_360': dict(label='turning in place', label_stems=['turn', 'rotat', 'spin', 'pivot', 'circle', '360'],
                     allowed=['turn', 'rotat', 'pivot', 'spin', 'step', 'shuffle', 'stand', 'stop', 'start', 'face', 'shift', 'complete', 'return',
                              'hold', 'grip', 'move', 'reverse', 'pause', 'arm', 'foot', 'feet'],
                     forbidden=['sit', 'lie', 'jump', 'squat', 'run', 'kneel', 'crawl'], core=['turn around in place'], mobile=False,
                     body=['legs', 'feet', 'torso'], contact=['floor']),
    'sit_to_stand': dict(label='sit to stand', label_stems=['sit', 'stand', 'chair', 'rise', 'rising', 'squat'],
                         allowed=['sit', 'stand', 'rise', 'rising', 'lower', 'lean', 'push', 'extend', 'bend', 'flex', 'descend', 'ascend', 'pause',
                                  'return', 'hold', 'cross', 'arm', 'seat', 'up', 'down', 'straighten'],
                         forbidden=['walk', 'run', 'jump', 'lie', 'crawl', 'turn around'], core=['stand up', 'sit down'], mobile=False,
                         body=['legs', 'hips', 'torso'], contact=['floor', 'chair']),
    'tug': dict(label='timed up and go', label_stems=['walk', 'stand', 'sit', 'turn', 'rise', 'up and go', 'tug', 'gait', 'chair'],
                allowed=['sit', 'stand', 'rise', 'rising', 'walk', 'step', 'stride', 'turn', 'pivot', 'rotat', 'lower', 'lean', 'push', 'approach',
                         'return', 'forward', 'back', 'move', 'stop', 'start', 'hold', 'grip', 'swing', 'advance', 'arm', 'up', 'down'],
                forbidden=['jump', 'lie', 'run', 'crawl', 'kneel'], core=['walk forward'], mobile=True,
                body=['legs', 'feet', 'torso'], contact=['floor']),
    'sway': dict(label='standing still', label_stems=['stand', 'still', 'balance', 'sway', 'static', 'postur', 'quiet', 'station', 'idle'],
                 allowed=['stand', 'sway', 'shift', 'balance', 'hold', 'still', 'maintain', 'remain', 'stay', 'wait', 'pause', 'breath', 'adjust',
                          'posture', 'upright', 'keep', 'rest', 'idle', 'arm', 'hand', 'weight'],
                 forbidden=['walk', 'sit', 'jump', 'run', 'lie', 'squat', 'turn around', 'kneel', 'crawl'], core=['stand still'], mobile=False,
                 body=['torso', 'legs'], contact=['floor']),
}
SUPPORT_OBJECTS = ['walker', 'cane', 'pole', 'stick', 'rollator', 'crutch', 'frame', 'chair', 'seat', 'stool', 'bench', 'rail', 'bar', 'floor', 'ground', 'mat']


def has_stem(text, stems):
    return any(stem in text for stem in stems)


def refine(smp, task):
    """The four consistency checks of paper section 3.4 / A.3, with the rule list of the known task.

    A field that fails a check is corrected when the rule gives the correction (its uncertainty becomes at least
    0.5), otherwise it is marked uncertain (uncertainty 1.0). OUR CHOICE for both values; the paper gives none.
    """
    rules = TASK_RULES[task]
    smp = json.loads(json.dumps(smp))
    corrections = []

    def corrected(field, note):
        smp['uncertainty'][field] = max(smp['uncertainty'][field], .5)
        corrections.append(note)

    def uncertain(field, note):
        smp['uncertainty'][field] = 1.0
        corrections.append(note + ' (marked uncertain)')

    # The known task replaces the model's label; the model's own label is kept for the accuracy report.
    model_label = smp['activity_label']
    label_matches = has_stem(model_label, rules['label_stems'])
    smp['vlm_activity_label'], smp['vlm_label_matches_task'], smp['activity_label'] = model_label, label_matches, rules['label']
    if not label_matches:
        uncertain('activity_label', f'activity label "{model_label}" does not match the known task; task label used')

    # (1) Label-primitive compatibility.
    kept, previous = [], None
    for name in smp['primitive_sequence']:
        if has_stem(name, rules['forbidden']) or not has_stem(name, rules['allowed']):
            corrected('motion_primitives', f'step "{name}" is not plausible for {rules["label"]}; removed')
            continue
        if name == previous:
            corrected('motion_primitives', f'duplicated step "{name}" removed')
            continue
        kept.append(name)
        previous = name
    if not kept:
        kept = list(rules['core'])
        uncertain('motion_primitives', 'no plausible step left; the core step of the task is used')
    if kept != smp['primitive_sequence']:
        smp['primitive_sequence'] = kept
        by_name = {p['name']: p for p in smp['motion_primitives']}
        smp['motion_primitives'] = [by_name.get(name, dict(name=name, order_index=i, description='unknown', body_parts=[], relative_duration='unknown', contact=[]))
                                    for i, name in enumerate(kept)]
    for index, primitive in enumerate(smp['motion_primitives']):
        primitive['order_index'] = index

    # (2) Body-part consistency: body parts named by the steps must be in the mandatory set.
    mandatory = smp['body_parts']['mandatory']
    named = list(dict.fromkeys(part for p in smp['motion_primitives'] for part in p['body_parts']))
    missing = [part for part in named if part not in mandatory and part not in smp['body_parts']['optional']]
    if missing:
        smp['body_parts']['mandatory'] = mandatory + missing
        corrected('body_parts', f'body parts named by the steps added: {", ".join(missing)}')
    if not smp['body_parts']['mandatory']:
        smp['body_parts']['mandatory'] = list(rules['body'])
        uncertain('body_parts', 'no body part given; the task default is used')

    # (3) Temporal coherence: ordering, repetition count, periodicity and transition type must agree.
    temporal = smp['temporal_structure']
    count = temporal['repetition_count']
    if count != 'unknown' and count >= 2 and not (temporal['is_repetitive'] and temporal['periodicity'] == 'cyclic'):
        temporal['is_repetitive'], temporal['periodicity'] = True, 'cyclic'
        corrected('temporal_structure', 'repetition count of 2 or more requires a repetitive, cyclic structure')
    if temporal['periodicity'] == 'cyclic' and not temporal['is_repetitive']:
        temporal['is_repetitive'] = True
        corrected('temporal_structure', 'cyclic periodicity requires is_repetitive = true')
    if temporal['is_repetitive'] and temporal['periodicity'] in ('none', 'single'):
        temporal['periodicity'] = 'cyclic'
        corrected('temporal_structure', 'repetitive movement requires cyclic periodicity')
    if not temporal['is_repetitive'] and count != 'unknown' and count > 1:
        temporal['repetition_count'] = 1
        corrected('repetition_count', 'non-repetitive movement cannot have several repetitions')
    if len(smp['primitive_sequence']) > 1 and temporal['ordering'] == 'unordered' and temporal['transition_type'] == 'discrete':
        temporal['ordering'] = 'weakly_ordered'
        corrected('temporal_structure', 'several discrete steps cannot be unordered')
    durations = smp['primitive_durations']
    if durations['type'] != 'unknown' and len(durations['values']) != len(smp['primitive_sequence']):
        smp['primitive_durations'] = dict(type='unknown', values=['unknown'] * len(smp['primitive_sequence']))
        uncertain('primitive_duration', 'step durations do not match the step sequence')

    # (4) Object/contact consistency.
    contact = smp['object_contact']
    for needed in rules['contact']:
        if needed == 'chair' and not any(has_stem(name, ['sit', 'seat', 'lower', 'rise', 'rising', 'stand']) for name in smp['primitive_sequence']):
            continue
        synonyms = dict(floor=['floor', 'ground'], chair=['chair', 'seat', 'stool', 'bench'])[needed]
        if not any(has_stem(item, synonyms) for item in contact['required_contact']):
            contact['required_contact'].append(needed)
            if not any(has_stem(item, synonyms) for item in contact['environment_contact'] + contact['objects']):
                contact['environment_contact'].append(needed)
            corrected('object_contact', f'{needed} contact is required by the task; added')
    strange = [item for item in contact['objects'] if not has_stem(item, SUPPORT_OBJECTS)]
    if strange:
        uncertain('object_contact', f'objects that the task does not involve: {", ".join(strange)}')
    displacement = smp['execution_attributes']['global_displacement']
    if displacement != 'unknown' and (displacement == 'stationary') == rules['mobile']:
        smp['execution_attributes']['global_displacement'] = 'small' if rules['mobile'] else 'stationary'
        corrected('global_displacement', 'displacement contradicts the stationary/mobile category of the task')
    return smp, corrections


# ----------------------------------------------------------------------------- A6: SMP -> HY-Motion prompt

ACTIVITY_PHRASE = {'walk': 'walks', 'turn_360': 'turns around in place', 'sit_to_stand': 'stands up from a seat and sits back down',
                   'tug': 'performs part of a sit, stand, walk and turn sequence', 'sway': 'stands still'}
TEMPO_PHRASE = {'slow': 'at a deliberately slow pace', 'medium': 'at a moderate pace', 'fast': 'at a deliberately fast pace'}   # paper 3.5
AMPLITUDE_PHRASE = {'small': 'using a small range of motion', 'medium': 'using a medium range of motion', 'large': 'using a large range of motion'}
DISPLACEMENT_PHRASE = {'stationary': 'They stay in place.', 'small': 'They move a short distance.', 'large': 'They move a long distance.'}
NUMBER_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve']
WORD_LIMIT = 59          # HY-Motion prompting guide: keep the prompt under 60 words


def words(text):
    return len(text.split())


def verbalize(smp, task):
    """Fixed template per task, under 60 words, built only from fields that the SMP contains.

    Order of priority when the word limit is reached: activity with tempo and amplitude, ordered steps,
    repetition count, side and symmetry, displacement, body parts, contact.
    """
    execution, temporal = smp['execution_attributes'], smp['temporal_structure']
    opening = f'A person {ACTIVITY_PHRASE[task]}'
    for phrase in [TEMPO_PHRASE.get(execution['tempo']), AMPLITUDE_PHRASE.get(execution['amplitude'])]:
        if phrase:
            opening += (', ' if ',' in opening or phrase.startswith('using') else ' ') + phrase
    sentences, used = [opening + '.'], words(opening)
    steps = [re.sub(r'[^a-z0-9 \-]', '', name).strip() for name in smp['primitive_sequence']]
    steps = [s for s in steps if s]
    chosen = []
    for step in steps:
        if used + words(step) + 2 + sum(words(c) + 1 for c in chosen) > WORD_LIMIT - 8:
            break
        chosen.append(step)
    if chosen:
        sentence = 'The steps are: ' + ', then '.join(chosen) + '.'
        sentences.append(sentence)
        used += words(sentence)
    optional = []
    count = temporal['repetition_count']
    if temporal['is_repetitive'] and count != 'unknown' and count >= 2:
        number = NUMBER_WORDS[count] if count < len(NUMBER_WORDS) else str(count)
        optional.append(f'The complete movement is repeated {number} times.')
    if execution['dominant_side'] in ('left', 'right'):
        optional.append(f'The {execution["dominant_side"]} side leads the movement.')
    if execution['symmetry'] == 'asymmetric':
        optional.append('The movement is asymmetric.')
    if execution['global_displacement'] in DISPLACEMENT_PHRASE:
        optional.append(DISPLACEMENT_PHRASE[execution['global_displacement']])
    segments = smp['body_parts']['dominant_moving_segments'][:3]
    if segments:
        optional.append('The movement mainly involves the ' + ', '.join(segments) + '.')
    required = [item for item in smp['object_contact']['required_contact'] if item not in ('floor', 'ground')][:2]
    if required:
        optional.append('They keep contact with the ' + ' and the '.join(required) + '.')
    for sentence in optional:
        if used + words(sentence) <= WORD_LIMIT:
            sentences.append(sentence)
            used += words(sentence)
    return ' '.join(sentences)


# A-text diagnostic: one fixed description per task, written from the test protocol, without any video.
PROTOCOL_TEXT = {
    ('walk', '6min'): 'A person walks forward at a comfortable pace along a straight path.',
    ('turn_360', '1x'): 'A person stands, turns around in place through one full circle with small steps, and stands still again.',
    ('sit_to_stand', '5x'): 'A person stands up from a seat and sits back down five times in a row with arms crossed over the chest.',
    ('tug', '3m_walkway'): 'A person stands up from a seat, walks forward three metres, turns around, walks back and sits down.',
    ('sway', 'eyes_open'): 'A person stands still upright with feet together and arms at the sides.',
    ('sway', 'eyes_closed'): 'A person stands still upright with feet together and arms at the sides.',
}

AUDIT_TERMS = ['elderly', 'old', 'older', 'senior', 'aged', 'frail', 'weak', 'unsteady', 'unstable', 'shuffl', 'hunch', 'stoop', 'limp',
               'walker', 'cane', 'pole', 'stick', 'rollator', 'crutch', 'walking aid', 'frame', 'assist', 'patient', 'careful', 'cautious']


def audit_terms(text):
    """Words about age, frailty or a walking aid in a description (PLAN.md section 11.7)."""
    text = text.lower()
    return sorted({term for term in AUDIT_TERMS if re.search(r'\b' + re.escape(term), text)})
