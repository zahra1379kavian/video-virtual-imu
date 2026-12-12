"""Exercise automatic selection, pose export, failure recovery and resume."""

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import h5py
import numpy as np

import prepare_pose_review as review
import run_pose_pipeline as pipeline
from pose_outputs import OUTPUT_FILES
from pose_selection import appearance_samples, participant_intervals


class ColourAppearance:
    def __init__(self, *args, **kwargs):
        self.weights_sha256 = "test"

    def get_features(self, boxes, image):
        features = []
        for x1, y1, x2, y2 in boxes.astype(int):
            colour = image[y1:y2, x1:x2].mean(axis=(0, 1))
            features.append([colour[0], colour[2]])
        return np.asarray(features, dtype=np.float32)


class AutomaticPoseTests(unittest.TestCase):
    def test_shared_video_mounts_preserve_clip_identity(self):
        source = "/mnt/TeamShare/Data_Masterfile/study/preprocessed/Sub023/ch1/Sway_open.mp4"
        mac = "/Volumes/McKeownLab/Data_Masterfile/study/preprocessed/Sub023/ch1/Sway_open.mp4"
        self.assertTrue(pipeline.same_source_video(source, mac))
        self.assertFalse(pipeline.same_source_video(source, mac.replace("Sub023", "Sub024")))
        self.assertFalse(pipeline.same_source_video(source, mac.replace("Sway_open", "Sway_close")))
        self.assertFalse(pipeline.same_source_video(source, mac.replace("/Volumes/McKeownLab", "/Volumes/OtherStudy")))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.channel = self.root / "Sub005" / "ch1"
        self.channel.mkdir(parents=True)
        self.base = self.root / "Sub005" / "video_pose"
        self.weights = self.root / "weights.pt"
        self.weights.write_bytes(b"test models")
        self.recordings = {}
        self.make_recording("sway_open", True)
        self.make_recording("walking", False)
        names = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"] + [f"joint_{i}" for i in range(17, 133)]
        self.pose = SimpleNamespace(dataset_meta=dict(num_keypoints=133, keypoint_id2name=dict(enumerate(names))), head=SimpleNamespace(input_size=(288, 384)), test_cfg={})
        self.report = self.root / "report.csv"
        self.command = ["run_pose_pipeline.py", "--auto", "--subject-id", "005", "--channel-id", "all", "--task-name", "all", "--preprocessed-dir", str(self.root), "--resume", "--device", "cpu", "--audit-missing-stride", "0", "--run-report", str(self.report)]
        for module, name, value in [(pipeline, "POSE_CHECKPOINT", self.weights), (pipeline, "DETECTOR_CHECKPOINT", self.weights), (review, "DETECTOR_CHECKPOINT", self.weights), (review, "REID_CHECKPOINT", self.weights), (review, "ReIDDetectMultiBackend", ColourAppearance), (review, "init_detector_model", SimpleNamespace()), (review, "init_tracker", SimpleNamespace()), (pipeline, "init_pose_model", self.pose)]:
            mocking = patch.object(module, name, return_value=value) if name.startswith("init_") else patch.object(module, name, value)
            self.addCleanup(mocking.stop)
            mocking.start()
        tracking = patch.object(review, "track_people", side_effect=self.fake_tracking)
        self.tracking = tracking.start()
        self.addCleanup(tracking.stop)
        inference = patch.object(pipeline, "infer_pose", side_effect=self.fake_pose)
        self.inference = inference.start()
        self.addCleanup(inference.stop)

    def test_legacy_tracking_requires_unchanged_video_evidence(self):
        video = self.channel / "sway_open.mp4"
        folder = self.base / "ch1/sway_open"
        self.assertTrue(review.tracking_cache_current(folder, video))
        metadata = folder / "metadata.json"
        original = metadata.read_text()
        metadata.unlink()
        self.assertFalse(review.tracking_cache_current(folder, video))
        metadata.write_text(original)
        video.write_bytes(video.read_bytes() + b"changed")
        self.assertFalse(review.tracking_cache_current(folder, video))

    def make_recording(self, task, cached):
        video = self.channel / f"{task}.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 96))
        tracks = []
        for frame in range(20):
            image = np.zeros((96, 96, 3), dtype=np.uint8)
            rows = [[58, 30, 90, 84, 2, .9, 0, -1]]
            cv2.rectangle(image, (58, 30), (90, 84), (0, 0, 255), -1)
            if task == "sway_open" or frame < 8 or frame >= 12:
                track_id = 1 if task == "sway_open" else 4 if frame < 8 else 8
                colour = (255, 0, 0) if task == "sway_open" or frame < 16 else (0, 0, 255)
                cv2.rectangle(image, (12, 8), (40, 88), colour, -1)
                rows.append([12, 8, 40, 88, track_id, .9, 0, -1])
            writer.write(image)
            tracks.append(np.asarray(rows, dtype=np.float32))
        writer.release()
        timestamps = np.asarray([timestamp for _, timestamp, _ in pipeline.decoded_frames(video)])
        self.recordings[task] = timestamps, tracks
        if cached:
            folder = self.base / "ch1" / task
            folder.mkdir(parents=True)
            with h5py.File(folder / "tracking_cache.h5", "w") as handle:
                handle.create_dataset("timestamps", data=timestamps)
            pipeline.write_tracks_csv(folder / "tracking_cache.csv", timestamps, tracks)
            metadata = dict(source_video=str(video.resolve()), origin="tracking_preserved_before_legacy_pose_removal", tracks_sha256=pipeline.sha256(folder / "tracking_cache.csv"), models=dict(detector=dict(name="test detector"), tracker=dict(name="test tracker")))
            (folder / "metadata.json").write_text(json.dumps(dict(source_video=str(video.resolve()), source_video_stat=dict(size=video.stat().st_size, mtime_ns=video.stat().st_mtime_ns))))
            (folder / "tracking_cache.json").write_text(json.dumps(metadata))

    def fake_tracking(self, video, detector, tracker, detector_batch, detection_path):
        timestamps, tracks = self.recordings[video.stem]
        with h5py.File(detection_path, "w") as handle:
            handle.create_dataset("timestamps", data=timestamps)
        return timestamps, tracks, .01

    def fake_pose(self, model, image, boxes):
        centre = (boxes[0, :2] + boxes[0, 2:]) / 2
        instances = SimpleNamespace(keypoints=np.tile(centre, (1, 133, 1)), keypoint_scores=np.full((1, 133), .9), keypoints_visible=np.full((1, 133), .9))
        return [SimpleNamespace(pred_instances=instances)]

    def test_appearance_sampling_recovers_from_last_frame_seek_failure(self):
        timestamps, tracks = self.recordings["sway_open"]
        folder = self.base / "ch1" / "sway_open"
        video = self.channel / "sway_open.mp4"
        model = ColourAppearance()
        expected = appearance_samples(folder, video, timestamps, tracks, model, "test")
        (folder / "appearance_features.npz").unlink()
        capture = cv2.VideoCapture(str(video))
        mocked = Mock(wraps=capture)
        mocked.read.side_effect = lambda: (False, None) if int(capture.get(cv2.CAP_PROP_POS_FRAMES)) == len(timestamps) - 1 else capture.read()
        with patch("pose_selection.cv2.VideoCapture", return_value=mocked):
            actual = appearance_samples(folder, video, timestamps, tracks, model, "test")
        self.assertIn(len(timestamps) - 1, actual["frames"])
        for name in expected:
            np.testing.assert_allclose(actual[name], expected[name], atol=1e-6)

    def run_pipeline(self):
        with patch.object(sys, "argv", self.command), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            pipeline.main()

    def test_full_pipeline_selects_intervals_without_csv_edits_and_resumes(self):
        self.run_pipeline()
        self.assertEqual(self.tracking.call_count, 1)
        for task in self.recordings:
            folder = self.base / "ch1" / task
            self.assertTrue(all((folder / name).is_file() for name in OUTPUT_FILES))
            doc = json.loads((folder / "metadata.json").read_text())
            self.assertEqual(doc["participant_selection"]["method"], "automatic_osnet_same_camera_intervals")
            self.assertFalse(doc["automatic_selection"]["manually_reviewed"])
        with h5py.File(self.base / "ch1" / "walking" / "pose_raw.h5") as handle:
            ids = handle["track_id"][:]
            self.assertTrue(np.all(ids[:8] == 4))
            self.assertTrue(np.all(ids[8:12] == -1))
            self.assertTrue(np.all(ids[12:16] == 8))
            self.assertTrue(np.all(ids[16:] == -1))
            self.assertTrue(np.isnan(handle["keypoints/raw_xy"][16:]).all())
        rows = list(csv.DictReader(io.StringIO((self.base / "pose_tracklets.csv").read_text())))
        self.assertTrue(all(row["review_status"] == "automatically_selected" for row in rows))
        self.inference.reset_mock()
        self.tracking.reset_mock()
        self.run_pipeline()
        self.inference.assert_not_called()
        self.tracking.assert_not_called()

    def test_failed_clip_does_not_stop_other_clips_and_can_be_retried(self):
        original = review.automatic_prepare
        def fail_first(job, models, references):
            if job.task == "sway_open":
                raise RuntimeError("simulated read failure")
            return original(job, models, references)
        with patch.object(review, "automatic_prepare", side_effect=fail_first), self.assertRaises(SystemExit) as stopped:
            self.run_pipeline()
        self.assertEqual(stopped.exception.code, 1)
        self.assertTrue((self.base / "ch1" / "walking" / "pose_clean.h5").is_file())
        events = list(csv.DictReader(io.StringIO(self.report.read_text())))
        self.assertTrue(any(row["status"] == "failed" and "simulated read failure" in row["error"] for row in events))
        self.assertTrue(any(row["task_name"] == "walking" and row["status"] == "completed" for row in events))
        self.run_pipeline()
        self.assertTrue((self.base / "ch1" / "sway_open" / "pose_clean.h5").is_file())

    def test_ambiguous_people_are_left_missing(self):
        timestamps = np.arange(2, dtype=float)
        tracks = [np.array([[10, 10, 30, 90, 1, .9, 0, -1], [60, 10, 80, 90, 2, .9, 0, -1]]) for _ in timestamps]
        samples = dict(frames=np.array([0, 0, 1, 1]), track_ids=np.array([1, 2, 1, 2]), features=np.array([[1, 0], [1, 0], [1, 0], [1, 0]]))
        reference = dict(features=np.array([[1, 0]]), negatives=np.empty((0, 2)), height=80, details={})
        chosen, report = participant_intervals(timestamps, tracks, samples, reference)
        self.assertTrue(np.all(chosen == -1))
        self.assertEqual(report["uncertain_frames"], 2)

    def test_duplicate_box_does_not_hide_competing_identity(self):
        timestamps = np.arange(2, dtype=float)
        tracks = [np.array([[10, 10, 30, 90, 1, .9, 0, -1], [60, 10, 80, 90, 2, .9, 0, -1], [10, 10, 30, 90, 3, .9, 0, -1]]) for _ in timestamps]
        features = [[.99, np.sqrt(1 - .99 ** 2)], [.98, np.sqrt(1 - .98 ** 2)], [1, 0]] * 2
        samples = dict(frames=np.array([0, 0, 0, 1, 1, 1]), track_ids=np.array([1, 2, 3, 1, 2, 3]), features=np.array(features))
        reference = dict(features=np.array([[1, 0]]), negatives=np.empty((0, 2)), height=80, details={})
        chosen, _ = participant_intervals(timestamps, tracks, samples, reference)
        self.assertTrue(np.all(chosen == -1))

    def test_interrupt_is_recorded_and_run_can_resume(self):
        with patch.object(review, "automatic_prepare", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_pipeline()
        events = list(csv.DictReader(io.StringIO(self.report.read_text())))
        self.assertEqual(events[-1]["status"], "interrupted")
        self.assertFalse((self.base / "ch1" / "walking" / "pose_raw.h5").is_file())
        self.run_pipeline()
        self.assertTrue((self.base / "ch1" / "walking" / "pose_raw.h5").is_file())

    def test_standalone_preparation_exports_automatically(self):
        command = ["prepare_pose_review.py", "--auto", "--subject-id", "005", "--channel-id", "all", "--task-name", "all", "--preprocessed-dir", str(self.root), "--resume", "--device", "cpu", "--run-report", str(self.report)]
        with patch.object(sys, "argv", command), redirect_stdout(io.StringIO()):
            review.main()
        rows = list(csv.DictReader(io.StringIO((self.base / "pose_seeds.csv").read_text())))
        self.assertEqual({row["task_name"] for row in rows}, {"sway_open", "walking"})
        self.assertTrue(all(row["seed_time"] and row["seed_x"] and row["seed_y"] for row in rows))
        self.inference.assert_not_called()


if __name__ == "__main__":
    unittest.main()
