import unittest

from sensor_reconstruction.baselines.gvhmr_wimusim.pipeline.clock_study import combine_attempts


class ClockStudyTests(unittest.TestCase):
    def test_retried_and_converted_clips_count_once(self):
        original = [dict(clip='old/a', status='failed_preparation_or_execution'), dict(clip='old/b', status='completed_pending_scientific_review')]
        retries = dict(results=[dict(clip='old/a', status='completed_pending_scientific_review')])
        converted = [dict(clip='new/a', source_clip='old/a', status='completed_pending_scientific_review'), dict(clip='new/b', source_clip='old/b', status='completed_pending_scientific_review')]
        self.assertEqual(combine_attempts(original, retries, converted), converted)

    def test_missing_views_and_unresolved_failures_remain(self):
        original = [dict(subject='Sub001', status='no_eligible_continuous_view'), dict(clip='old/a', status='failed_preparation_or_execution')]
        self.assertEqual(combine_attempts(original, dict(results=[]), []), original)

    def test_clock_rejection_supersedes_original_comparison(self):
        original = [dict(clip='old/a', status='completed_pending_scientific_review')]
        converted = [dict(clip='new/a', source_clip='old/a', status='failed_clock_conversion_or_extraction', failure_stage='camera_clock_quality')]
        self.assertEqual(combine_attempts(original, dict(results=[]), converted), converted)


if __name__ == '__main__':
    unittest.main()
