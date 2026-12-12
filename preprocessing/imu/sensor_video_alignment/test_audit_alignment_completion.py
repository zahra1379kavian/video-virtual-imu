import hashlib
import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .audit_alignment_completion import audit_subject
    from .test_prepare_alignment_manifest import write_imu, write_pose, write_video
else:
    from audit_alignment_completion import audit_subject
    from test_prepare_alignment_manifest import write_imu, write_pose, write_video


class AuditConditionTests(unittest.TestCase):
    def test_applied_review_counts_corrected_task_and_retains_recorded_task(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_imu(root, 'Sub014', '20251217-104112_Sway.h5', 'sway', 'eyes_closed')
            video = write_video(root, 'Sub014', task='Sway_open')
            write_pose(root, 'Sub014', video, task='sway_open')
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            review = dict(status='corrected', recorded_condition='eyes_closed', condition='eyes_open', source_sha256=digest, reviewer='test reviewer', evidence=[dict(notes='User-confirmed condition')])
            reviews = {'Sub014': {source.stem: review}}
            _, tasks, _, _ = audit_subject(root / 'Sub014', reviews)
            self.assertEqual(next(row for row in tasks if row['task'] == 'sway_open')['status'], 'condition_correction_not_applied')
            path = root / 'Sub014/imu/alignedData/reviewed/alignment.json'
            path.parent.mkdir(parents=True)
            report = dict(id=source.stem, task='sway', condition='eyes_open', status='unresolved', imu_source=str(source), configuration=dict(condition_review=review))
            path.write_text(json.dumps(report))
            _, tasks, trials, _ = audit_subject(root / 'Sub014', reviews)
            opened = next(row for row in tasks if row['task'] == 'sway_open')
            closed = next(row for row in tasks if row['task'] == 'sway_close')
            self.assertEqual((opened['status'], opened['clean_imu_attempts'], closed['clean_imu_attempts']), ('unresolved', 1, 0))
            self.assertEqual((trials[0]['task'], trials[0]['recorded_task']), ('sway_open', 'sway_close'))
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)
            report['configuration']['condition_review']['source_sha256'] = 'stale'
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'source hash differs'):
                audit_subject(root / 'Sub014', reviews)
