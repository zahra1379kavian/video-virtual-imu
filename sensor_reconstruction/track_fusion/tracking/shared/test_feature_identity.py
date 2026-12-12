"""Feature identities must retain the extractor's left and right measurements."""

import unittest

from shared.evaluation import feature_rows


class FeatureIdentityTest(unittest.TestCase):
    def test_left_and_right_are_separate(self):
        rows = [
            dict(feature='stride_time_cv', side='left', unit='%', value=10.),
            dict(feature='stride_time_cv', side='right', unit='%', value=20.),
            dict(feature='stride_time_cv', side='left', unit='%', value=12.),
        ]
        meta = dict(clip_id='clip', subject='Sub001', task='walk', condition='6min', cohort='evaluation')
        result = feature_rows(rows, meta, 'real').set_index('side').value
        self.assertEqual(result.to_dict(), {'left': 11., 'right': 20.})


if __name__ == '__main__':
    unittest.main()
