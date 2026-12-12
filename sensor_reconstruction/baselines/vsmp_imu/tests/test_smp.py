"""Unit tests for the Semantic Motion Program rules (no model needed).

Run:  cd VSMP_IMU && $PY -m unittest tests.test_smp -v
"""
import copy
import json
import unittest

from method_a import smp


def answer(**changes):
    base = dict(
        activity_label='Walking', motion_primitives=[dict(name='step forward', order_index=0, description='steps', body_parts=['legs'], relative_duration=0.5, contact=['floor']),
                                                      dict(name='swing arms', order_index=1, description='arms', body_parts=['arms'], relative_duration=0.5, contact=[])],
        primitive_sequence=['step forward', 'swing arms'], primitive_durations=dict(type='relative', values=[0.5, 0.5]),
        body_parts=dict(mandatory=['legs'], optional=['arms'], dominant_moving_segments=['legs']),
        temporal_structure=dict(is_repetitive=True, repetition_count=6, periodicity='cyclic', ordering='ordered', transition_type='continuous'),
        execution_attributes=dict(tempo='medium', amplitude='medium', dominant_side='bilateral', symmetry='symmetric', global_displacement='large'),
        object_contact=dict(objects=[], body_contact=['feet'], environment_contact=['floor'], required_contact=['floor']),
        uncertainty={key: 0.1 for key in smp.SUB_KEYS['uncertainty']})
    base.update(changes)
    return base


class PromptAndSchema(unittest.TestCase):
    def test_schema_is_valid_json_with_the_papers_keys(self):
        schema = json.loads(smp.SCHEMA)
        self.assertEqual(list(schema), smp.TOP_KEYS)
        self.assertEqual(len(schema['uncertainty']), 12)
        self.assertEqual(len(schema['constraints']['invariant_fields']), 5)
        self.assertEqual(len(schema['constraints']['variant_fields']), 7)
        self.assertEqual(len(schema['constraints']['rules']), 7)

    def test_prompt_keeps_the_papers_wording(self):
        self.assertTrue(smp.PROMPT.startswith('You are given a video clip of one human activity. Extract a Semantic Motion Program (SMP)'))
        self.assertIn('Return only valid JSON matching the schema below. Do not include extra commentary.', smp.PROMPT)
        self.assertIn('where 0 means high confidence and 1 means\nmaximum uncertainty.', smp.PROMPT)
        self.assertIn('The required JSON schema is:', smp.FULL_PROMPT)


class ParseAndRepair(unittest.TestCase):
    def test_code_fence_and_trailing_text_are_tolerated(self):
        text = '```json\n' + json.dumps(answer()) + '\n```\nDone.'
        self.assertEqual(smp.parse_json(text)['activity_label'], 'Walking')

    def test_malformed_json_is_not_repaired(self):
        self.assertIsNone(smp.parse_json('{"activity_label": "walking", '))

    def test_missing_optional_fields_become_unknown(self):
        raw = answer()
        del raw['execution_attributes']
        fixed, log = smp.repair(raw)
        self.assertEqual(fixed['execution_attributes']['tempo'], 'unknown')
        self.assertTrue(any('execution_attributes' in line for line in log))

    def test_misspelled_key_goes_to_the_closest_schema_key(self):
        raw = answer()
        raw['temporal_structur'] = raw.pop('temporal_structure')
        fixed, log = smp.repair(raw)
        self.assertEqual(fixed['temporal_structure']['repetition_count'], 6)
        self.assertTrue(any('mapped to "temporal_structure"' in line for line in log))

    def test_incompatible_values_get_conservative_defaults(self):
        raw = answer()
        raw['execution_attributes']['tempo'] = 'very quick'
        raw['uncertainty']['tempo'] = 'low'
        raw['temporal_structure']['repetition_count'] = 'several'
        fixed, _ = smp.repair(raw)
        self.assertEqual(fixed['execution_attributes']['tempo'], 'unknown')
        self.assertEqual(fixed['uncertainty']['tempo'], 1.0)
        self.assertEqual(fixed['temporal_structure']['repetition_count'], 'unknown')

    def test_missing_label_makes_the_answer_invalid(self):
        raw = answer()
        del raw['activity_label']
        self.assertIsNone(smp.repair(raw)[0])

    def test_sequence_is_rebuilt_from_the_primitives(self):
        raw = answer()
        del raw['primitive_sequence']
        self.assertEqual(smp.repair(raw)[0]['primitive_sequence'], ['step forward', 'swing arms'])


class Aggregation(unittest.TestCase):
    def repaired(self, **changes):
        return smp.repair(answer(**changes))[0]

    def test_fewer_than_three_valid_answers_discards_the_piece(self):
        result, info = smp.aggregate([self.repaired(), self.repaired()])
        self.assertIsNone(result)
        self.assertTrue(info['discarded'])

    def test_majority_median_and_sequence_agreement(self):
        slow = answer()
        slow['execution_attributes'] = dict(slow['execution_attributes'], tempo='slow')
        fast = copy.deepcopy(answer())
        fast['execution_attributes']['tempo'] = 'fast'
        fast['temporal_structure']['repetition_count'] = 9
        odd = copy.deepcopy(answer(activity_label='jogging', primitive_sequence=['run']))
        odd['temporal_structure']['repetition_count'] = 7
        answers = [smp.repair(a)[0] for a in [answer(), slow, fast, odd, answer()]]
        result, info = smp.aggregate(answers)
        self.assertEqual(result['activity_label'], 'walking')
        self.assertEqual(result['execution_attributes']['tempo'], 'medium')          # median of slow, medium x3, fast
        self.assertEqual(result['temporal_structure']['repetition_count'], 6)        # median of 6, 6, 9, 7, 6
        self.assertEqual(result['primitive_sequence'], ['step forward', 'swing arms'])
        self.assertTrue(info['five_response_disagreement'])

    def test_uncertainty_is_the_mean_and_rises_with_disagreement(self):
        same, _ = smp.aggregate([self.repaired()] * 5)
        self.assertAlmostEqual(same['uncertainty']['tempo'], 0.1)
        mixed = [self.repaired() for _ in range(5)]
        mixed[0]['execution_attributes']['tempo'] = 'slow'
        mixed[1]['execution_attributes']['tempo'] = 'fast'
        result, _ = smp.aggregate(mixed)
        self.assertAlmostEqual(result['uncertainty']['tempo'], 0.1 + 0.9 * 0.4, places=4)
        self.assertLessEqual(max(result['uncertainty'].values()), 1.0)


class Refinement(unittest.TestCase):
    def base(self, **changes):
        return smp.aggregate([smp.repair(answer(**changes))[0]] * 3)[0]

    def test_task_label_replaces_a_wrong_label_and_is_marked_uncertain(self):
        refined, notes = smp.refine(self.base(activity_label='dancing'), 'walk')
        self.assertEqual(refined['activity_label'], 'walking')
        self.assertFalse(refined['vlm_label_matches_task'])
        self.assertEqual(refined['uncertainty']['activity_label'], 1.0)

    def test_implausible_and_duplicated_steps_are_removed(self):
        refined, notes = smp.refine(self.base(primitive_sequence=['stand still', 'stand still', 'jump high', 'shift weight']), 'sway')
        self.assertEqual(refined['primitive_sequence'], ['stand still', 'shift weight'])
        self.assertGreaterEqual(refined['uncertainty']['motion_primitives'], 0.5)

    def test_no_plausible_step_falls_back_to_the_core_step(self):
        refined, _ = smp.refine(self.base(primitive_sequence=['jump', 'run']), 'sway')
        self.assertEqual(refined['primitive_sequence'], ['stand still'])
        self.assertEqual(refined['uncertainty']['motion_primitives'], 1.0)

    def test_temporal_fields_are_made_consistent(self):
        raw = answer()
        raw['temporal_structure'] = dict(is_repetitive=False, repetition_count=5, periodicity='none', ordering='ordered', transition_type='discrete')
        refined, _ = smp.refine(smp.aggregate([smp.repair(raw)[0]] * 3)[0], 'sit_to_stand')
        self.assertTrue(refined['temporal_structure']['is_repetitive'])
        self.assertEqual(refined['temporal_structure']['periodicity'], 'cyclic')

    def test_required_contact_of_the_task_is_added(self):
        raw = answer(primitive_sequence=['stand up', 'sit down'])
        raw['object_contact'] = dict(objects=[], body_contact=[], environment_contact=[], required_contact=[])
        refined, _ = smp.refine(smp.aggregate([smp.repair(raw)[0]] * 3)[0], 'sit_to_stand')
        self.assertIn('floor', refined['object_contact']['required_contact'])
        self.assertIn('chair', refined['object_contact']['required_contact'])

    def test_displacement_must_fit_the_task_category(self):
        refined, _ = smp.refine(self.base(), 'sway')                                   # 'large' displacement while standing still
        self.assertEqual(refined['execution_attributes']['global_displacement'], 'stationary')


class Verbalizer(unittest.TestCase):
    def test_prompt_is_short_and_uses_the_papers_phrases(self):
        refined, _ = smp.refine(smp.aggregate([smp.repair(answer())[0]] * 3)[0], 'walk')
        prompt = smp.verbalize(refined, 'walk')
        self.assertTrue(prompt.startswith('A person walks at a moderate pace, using a medium range of motion.'))
        self.assertLess(len(prompt.split()), 60)
        self.assertIn('repeated six times', prompt)

    def test_unknown_fields_are_left_out(self):
        raw = answer()
        raw['execution_attributes'] = dict(tempo='unknown', amplitude='unknown', dominant_side='unknown', symmetry='unknown', global_displacement='unknown')
        refined, _ = smp.refine(smp.aggregate([smp.repair(raw)[0]] * 3)[0], 'walk')
        prompt = smp.verbalize(refined, 'walk')
        self.assertNotIn('pace', prompt)
        self.assertNotIn('range of motion', prompt)

    def test_long_step_lists_respect_the_word_limit(self):
        steps = [f'step forward with the left foot number {i}' for i in range(20)]
        refined, _ = smp.refine(smp.aggregate([smp.repair(answer(primitive_sequence=steps))[0]] * 3)[0], 'walk')
        self.assertLess(len(smp.verbalize(refined, 'walk').split()), 60)

    def test_audit_terms(self):
        self.assertEqual(smp.audit_terms('An elderly man walks with a walker.'), ['elderly', 'walker'])


if __name__ == '__main__':
    unittest.main()
