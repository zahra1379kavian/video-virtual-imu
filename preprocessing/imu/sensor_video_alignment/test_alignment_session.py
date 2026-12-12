from copy import deepcopy
import unittest

if __package__:
    from .alignment_session import transfer_automatic_sessions
else:
    from alignment_session import transfer_automatic_sessions


SETTINGS = dict(fit_hz=30, offset_step_s=0.005, min_overlap_s=4, min_coverage=0.8, min_drift_span_s=10, max_drift_ppm=2000, event_tolerance_ms=1000 / 30)


def recording(name, elapsed, source_start, estimated=False, offset=-5.0, camera="ch1", source_file="continuous.mp4"):
    provenance = dict(status="auto_verified_clip_source", source_file=source_file, source_start_s=source_start, duration_s=20)
    mapping = dict(status="estimated" if estimated else "unresolved", method="local_motion_correlation", provenance=provenance, pose_start_s=0.0, pose_end_s=20.0, signal=dict(kind="thigh_velocity", side="left", sign=1), imu_signal=dict(kind="gyro", sensor="6306", axis="y", sign=-1), reasons=[] if estimated else ["insufficient usable motion"])
    if estimated:
        mapping.update(offset_s=offset, rate=1.0, correlation=0.95)
    return dict(id=name, subject="Sub001", session="20251105", origin_us=1762369200000000 + int(elapsed * 1e6), imu_start_s=5.0, imu_end_s=25.0, imu_camera_maps={camera: mapping})


class SessionTransferTests(unittest.TestCase):
    def test_one_anchor_translates_origins_and_clip_boundaries(self):
        anchor = recording("active", 0, 100, estimated=True)
        target = recording("quiet", 60, 160)
        target["imu_camera_maps"]["ch1"]["peak_margin"] = 0.001
        before = deepcopy(anchor)
        transfer_automatic_sessions([target, anchor], SETTINGS)
        mapping = target["imu_camera_maps"]["ch1"]
        self.assertEqual(anchor, before)
        self.assertEqual(mapping["status"], "estimated")
        self.assertEqual(mapping["method"], "shared_source_clock_transfer")
        self.assertAlmostEqual(mapping["offset_s"], -5)
        self.assertEqual(mapping["imu_signal"]["sign"], -1)
        self.assertTrue(mapping["correlation_is_inherited"])
        self.assertTrue(mapping["session_transfer"]["rate_assumed"])
        self.assertEqual(mapping["session_transfer"]["anchors"][0]["pair_id"], "active")
        self.assertEqual(mapping["original_fit"]["reasons"], ["insufficient usable motion"])
        self.assertEqual(mapping["original_fit"]["peak_margin"], 0.001)
        self.assertNotIn("peak_margin", mapping)
        self.assertAlmostEqual(mapping["session_transfer"]["configured_drift_exposure_s"], 0.12)
        self.assertIsNone(mapping["session_transfer"]["timing_uncertainty_s"])

    def test_two_anchors_estimate_drift_for_intervening_clip(self):
        first = recording("first", 0, 100, estimated=True)
        last = recording("last", 100, 200, estimated=True, offset=-4.9)
        target = recording("middle", 50, 150)
        transfer_automatic_sessions([first, last, target], SETTINGS)
        mapping = target["imu_camera_maps"]["ch1"]
        self.assertEqual(mapping["status"], "estimated")
        self.assertAlmostEqual(mapping["rate"], 1.001)
        self.assertAlmostEqual(mapping["offset_s"], -4.95)
        self.assertFalse(mapping["session_transfer"]["rate_assumed"])
        self.assertEqual(mapping["session_transfer"]["extrapolation_s"], 0)

    def test_incompatible_drift_invalidates_conflicting_direct_anchors(self):
        first = recording("first", 0, 100, estimated=True)
        last = recording("last", 100, 200, estimated=True, offset=-4)
        target = recording("middle", 50, 150)
        transfer_automatic_sessions([first, last, target], SETTINGS)
        for report in [first, last]:
            mapping = report["imu_camera_maps"]["ch1"]
            self.assertEqual(mapping["status"], "unresolved")
            self.assertIn("direct_clock_conflict", mapping)
        self.assertEqual(target["imu_camera_maps"]["ch1"]["status"], "unresolved")
        self.assertIn("drift", " ".join(target["imu_camera_maps"]["ch1"]["reasons"]))

    def test_unique_consensus_corrects_one_disagreeing_direct_alias(self):
        anchors = [recording("first", 0, 100, estimated=True), recording("middle", 100, 200, estimated=True, offset=-4), recording("last", 200, 300, estimated=True)]
        target = recording("quiet", 50, 150)
        transfer_automatic_sessions(anchors + [target], SETTINGS)
        mapping = target["imu_camera_maps"]["ch1"]
        self.assertEqual(mapping["status"], "estimated")
        self.assertAlmostEqual(mapping["offset_s"], -5)
        corrected = anchors[1]["imu_camera_maps"]["ch1"]
        self.assertEqual(corrected["method"], "shared_source_clock_transfer")
        self.assertAlmostEqual(corrected["offset_s"], -5)
        self.assertIn("direct_clock_conflict", corrected)
        self.assertEqual(corrected["original_fit"]["offset_s"], -4)
        self.assertEqual(len(corrected["session_transfer"]["anchors"]), 2)

    def test_wrong_stronger_direct_attempt_is_excluded_by_source_time(self):
        first = recording("first", 0, 100, estimated=True)
        correct = recording("correct_attempt", 120, 220, estimated=True)
        wrong = recording("wrong_attempt", 60, 220, estimated=True)
        wrong["imu_camera_maps"]["ch1"]["correlation"] = 0.99
        target = recording("quiet", 30, 130)
        transfer_automatic_sessions([first, wrong, correct, target], SETTINGS)
        mapping = wrong["imu_camera_maps"]["ch1"]
        self.assertEqual(mapping["status"], "unmatched")
        self.assertIn("direct_clock_conflict", mapping)
        self.assertEqual(correct["imu_camera_maps"]["ch1"]["status"], "estimated")
        transferred = target["imu_camera_maps"]["ch1"]
        self.assertEqual(transferred["status"], "estimated")
        self.assertEqual({row["pair_id"] for row in transferred["session_transfer"]["anchors"]}, {"first", "correct_attempt"})
        self.assertAlmostEqual(transferred["correlation"], 0.95)

    def test_equally_supported_incompatible_clocks_remain_unresolved(self):
        anchors = [recording("a_first", 0, 100, estimated=True), recording("a_last", 100, 200, estimated=True), recording("b_first", 0, 100, estimated=True, offset=-4), recording("b_last", 100, 200, estimated=True, offset=-4)]
        target = recording("quiet", 50, 150)
        transfer_automatic_sessions(anchors + [target], SETTINGS)
        for report in anchors + [target]:
            mapping = report["imu_camera_maps"]["ch1"]
            self.assertEqual(mapping["status"], "unresolved")
            self.assertIn("equally supported", " ".join(mapping["session_transfer"]["reasons"]))

    def test_duplicate_clip_candidates_cannot_outvote_distinct_clip_consensus(self):
        first = recording("first", 0, 100, estimated=True)
        last = recording("last", 100, 200, estimated=True)
        duplicates = [recording(f"duplicate_{index}", 0, 100, estimated=True, offset=-4) for index in range(3)]
        target = recording("quiet", 50, 150)
        transfer_automatic_sessions([first, last, target] + duplicates, SETTINGS)
        mapping = target["imu_camera_maps"]["ch1"]
        self.assertEqual(mapping["status"], "estimated")
        self.assertEqual(mapping["session_transfer"]["consensus"]["distinct_clips"], 2)
        self.assertAlmostEqual(mapping["offset_s"], -5)

    def test_short_anchor_span_assumes_rate(self):
        anchors = [recording("first", 0, 100, estimated=True), recording("next", 5, 105, estimated=True)]
        target = recording("quiet", 60, 160)
        transfer_automatic_sessions(anchors + [target], SETTINGS)
        self.assertTrue(target["imu_camera_maps"]["ch1"]["session_transfer"]["rate_assumed"])

    def test_wrong_attempt_is_unmatched_without_forced_timing(self):
        anchor = recording("active", 0, 100, estimated=True)
        target = recording("earlier_attempt", 60, 220)
        transfer_automatic_sessions([anchor, target], SETTINGS)
        mapping = target["imu_camera_maps"]["ch1"]
        self.assertEqual(mapping["status"], "unmatched")
        self.assertEqual(mapping["session_transfer"]["overlap_s"], 0)
        self.assertNotIn("offset_s", mapping)

    def test_inadequate_common_coverage_is_unmatched(self):
        anchor = recording("active", 0, 100, estimated=True)
        target = recording("short_overlap", 60, 170)
        transfer_automatic_sessions([anchor, target], SETTINGS)
        mapping = target["imu_camera_maps"]["ch1"]
        self.assertEqual(mapping["status"], "unmatched")
        self.assertAlmostEqual(mapping["session_transfer"]["coverage"], 0.5)

    def test_short_recording_cannot_bypass_minimum_overlap(self):
        anchor = recording("active", 0, 100, estimated=True)
        target = recording("short", 60, 160)
        target["imu_end_s"] = 7
        transfer_automatic_sessions([anchor, target], SETTINGS)
        self.assertEqual(target["imu_camera_maps"]["ch1"]["status"], "unmatched")

    def test_transfer_requires_same_subject_session_camera_and_source(self):
        anchor = recording("active", 0, 100, estimated=True)
        targets = [recording("subject", 60, 160), recording("session", 60, 160), recording("camera", 60, 160, camera="ch2"), recording("source", 60, 160, source_file="another.mp4")]
        targets[0]["subject"] = "Sub002"
        targets[1]["session"] = "20251106"
        originals = deepcopy(targets)
        transfer_automatic_sessions([anchor] + targets, SETTINGS)
        self.assertEqual(targets, originals)

    def test_unverified_source_and_transfer_maps_cannot_anchor(self):
        target = recording("quiet", 60, 160)
        anchor = recording("unverified", 0, 100, estimated=True)
        anchor["imu_camera_maps"]["ch1"]["provenance"]["status"] = "unverified"
        transfer_automatic_sessions([anchor, target], SETTINGS)
        self.assertEqual(target["imu_camera_maps"]["ch1"]["status"], "unresolved")
        anchor["imu_camera_maps"]["ch1"]["provenance"]["status"] = "auto_verified_clip_source"
        anchor["imu_camera_maps"]["ch1"]["method"] = "shared_source_clock_transfer"
        transfer_automatic_sessions([anchor, target], SETTINGS)
        self.assertEqual(target["imu_camera_maps"]["ch1"]["status"], "unresolved")

    def test_missing_timestamps_or_export_signals_remain_unresolved(self):
        anchor = recording("active", 0, 100, estimated=True)
        target = recording("quiet", 60, 160)
        del target["imu_camera_maps"]["ch1"]["signal"]
        transfer_automatic_sessions([anchor, target], SETTINGS)
        self.assertEqual(target["imu_camera_maps"]["ch1"]["status"], "unresolved")


if __name__ == "__main__":
    unittest.main()
