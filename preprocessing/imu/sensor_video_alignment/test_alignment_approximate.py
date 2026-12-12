import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import h5py
import numpy as np

if __package__:
    from .alignment_approximate import apply_approximate_alignments, duration_gap_map, map_times
    from .alignment_provenance import read_split_clip_provenance
    from .align_imu_video import export_aligned, read_imu, read_pose
    from .test_align_imu_video import write_recordings
    from .test_alignment_provenance import write_frames
else:
    from alignment_approximate import apply_approximate_alignments, duration_gap_map, map_times
    from alignment_provenance import read_split_clip_provenance
    from align_imu_video import export_aligned, read_imu, read_pose
    from test_align_imu_video import write_recordings
    from test_alignment_provenance import write_frames


class ApproximateAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.settings = json.loads((Path(__file__).parent / "alignment_manifest.example.json").read_text())["settings"]

    def test_gap_preserves_speed_and_never_maps_missing_sensor_interval(self):
        mapping = duration_gap_map(3, 33, [20, 8])
        self.assertEqual(mapping["estimated_gap_s"], 2)
        np.testing.assert_allclose(map_times(np.array([3, 22.5, 23, 24, 25, 32.5, 33]), mapping), [0, 19.5, np.nan, np.nan, 20, 27.5, np.nan])
        np.testing.assert_allclose(map_times(np.array([0, 19.5, 20, 27.5, 28]), mapping, inverse=True), [3, 22.5, 25, 32.5, np.nan])
        self.assertEqual([part["rate"] for part in mapping["segments"]], [1, 1])

    def test_negative_gap_is_rejected_instead_of_stretching_video(self):
        with self.assertRaisesRegex(ValueError, "video exceeds"):
            duration_gap_map(3, 30, [20, 8])

    def test_no_request_leaves_failed_fit_unchanged(self):
        reports = [dict(id="trial", configuration={}, imu_camera_maps={"ch1": dict(status="unresolved")})]
        original = deepcopy(reports)
        apply_approximate_alignments(reports, self.settings)
        self.assertEqual(reports, original)

    def test_provisional_motion_preserves_failed_checks_and_rejects_ambiguity(self):
        mapping = dict(status="unresolved", offset_s=-1.5, rate=1.0, correlation=0.697, reasons=["local motion correlation is below the configured threshold"], provenance=dict(status="auto_verified_clip_source"))
        request = dict(method="motion_candidate", camera="ch1", notes="User requested an estimate of the selected recording.")
        report = dict(id="trial", configuration=dict(approximate_alignment=request), imu_camera_maps={"ch1": mapping}, assumptions=[])
        original = deepcopy(report)
        apply_approximate_alignments([report], self.settings)
        self.assertEqual(mapping["status"], "estimated")
        self.assertFalse(mapping["automatic_checks_passed"])
        self.assertFalse(mapping["independently_validated"])
        self.assertEqual(mapping["original_fit"], original["imu_camera_maps"]["ch1"])
        original["imu_camera_maps"]["ch1"]["reasons"].append("competing local timing peaks remain ambiguous")
        with self.assertRaisesRegex(ValueError, "unambiguous"):
            apply_approximate_alignments([original], self.settings)

    def test_provisional_transfer_cannot_cross_source_files(self):
        mapping = dict(status="estimated", offset_s=-1.5, rate=1.0, correlation=0.697, provenance=dict(status="auto_verified_clip_source", source_file="part1.avi", source_start_s=10))
        anchor = dict(id="walk", subject="Sub009", session="session", origin_us=0, configuration={}, imu_camera_maps={"ch1": mapping})
        target_map = deepcopy(mapping)
        target_map.update(status="unresolved", pose_start_s=0, pose_end_s=30)
        target_map["provenance"].update(source_file="part2.avi", source_start_s=70)
        request = dict(method="source_clock_transfer", camera="ch1", source_pair_id="walk", notes="Estimated transfer requested.")
        target = dict(id="sway", subject="Sub009", session="session", origin_us=60000000, imu_start_s=3, imu_end_s=33, configuration=dict(approximate_alignment=request), imu_camera_maps={"ch1": target_map}, assumptions=[])
        with self.assertRaisesRegex(ValueError, "verified source file"):
            apply_approximate_alignments([anchor, target], self.settings)
        target_map["provenance"]["source_file"] = "part1.avi"
        apply_approximate_alignments([anchor, target], self.settings)
        self.assertEqual(target_map["status"], "estimated")
        self.assertTrue(target_map["correlation_is_inherited"])
        self.assertAlmostEqual(target_map["offset_s"], -1.5)

    def test_piecewise_export_keeps_raw_times_and_skips_missing_video_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pair = write_recordings(root)
            imu = read_imu(root / "imu.h5", pair["imu_signal"], [], self.settings)
            pose = read_pose(root / "ch1/pose_clean.h5", pair["cameras"]["ch1"]["signal"], [], self.settings, automatic=True)
            end = float(imu["times"][-1] + np.median(np.diff(imu["times"])))
            mapping = duration_gap_map(float(imu["times"][0]), end, [20, 35])
            mapping.update(approximate=True, independently_validated=False)
            report = {key: pair[key] for key in ["id", "subject", "session", "task", "condition", "attempt", "reference_camera"]}
            report.update(mode="automatic_estimate", shared_camera_timeline=True, synchronized_cameras=["ch1"], configuration=pair, settings=self.settings)
            path = root / "output.h5"
            export_aligned(path, imu, pose, pose, mapping, dict(offset_s=0, rate=1), self.settings, report, False)
            with h5py.File(path) as output:
                query = output["Frames/imu_query_u"][:]
                frame_times = output["Frames/timestamps"][:]
                np.testing.assert_allclose(map_times(query, mapping), frame_times)
                u = output["Native/u"][:]
                start, end = mapping["missing_video_imu_interval_s"]
                self.assertFalse(((u >= start) & (u < end)).any())
                self.assertTrue((np.diff(output["Native/timestamps"][:]) > 0).all())
                self.assertGreater(np.diff(query).max(), mapping["estimated_gap_s"])
                self.assertEqual(set(output["Frames/segment_index"][:]), {0, 1})
                self.assertEqual(len(output["Native/Sensors"]), 15)
                self.assertNotIn("imu_offset_s", output.attrs)
                self.assertFalse(json.loads(output.attrs["alignment_metadata"])["independently_validated"])

    def test_split_source_verification_checks_both_parts_without_claiming_continuity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "preprocessed"
            video = data / "Sub001/ch1/Sway_close.mp4"
            source = root / "N882A6/Sub001/Video"
            yy, xx = np.indices((64, 96))
            frames = [np.repeat(((xx * 2 + yy + i * 9) % 256).astype(np.uint8)[..., None], 3, axis=2) for i in range(100)]
            write_frames(source / "ch1_part1.mp4", frames[:50])
            write_frames(source / "ch1_part2.mp4", frames[50:])
            write_frames(video, frames[20:40] + frames[50:80])
            timing = root / "timing.txt"
            timing.write_text("001,all,Sway_close,00:02,00:04,N882A6/Sub001/Video/ch*_part1.mp4\n001,all,Sway_close,00:00,00:03,N882A6/Sub001/Video/ch*_part2.mp4\n")
            report = read_split_clip_provenance(video, data, timing)
            self.assertEqual(report["status"], "auto_verified_clip_segments", report)
            self.assertFalse(report["continuity_verified"])
            self.assertEqual([part["duration_s"] for part in report["segments"]], [2, 3])
            timing.write_text(timing.read_text().replace("00:00,00:03", "00:01,00:04"))
            report = read_split_clip_provenance(video, data, timing)
            self.assertEqual(report["status"], "unresolved")


if __name__ == "__main__":
    unittest.main()
