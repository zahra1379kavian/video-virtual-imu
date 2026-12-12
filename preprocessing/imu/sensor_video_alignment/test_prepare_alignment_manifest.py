import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import av
import h5py
import numpy as np

if __package__:
    from .prepare_alignment_manifest import build_manifest, refresh_manifest
else:
    from prepare_alignment_manifest import build_manifest, refresh_manifest

HERE = Path(__file__).resolve().parent
SENSOR_IDS = ["6306", "6307", "6360", "7445", "7449", "7450", "7452", "7457", "7461", "7464", "7467", "7468", "7469", "7490", "7507"]


def write_imu(root, subject, filename, task="sit_to_stand", condition="5x"):
    path = root / subject / "imu/cleanData" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    origin = 1762981766618866
    timestamps = origin + 3007620 + np.arange(800, dtype=np.int64) * 7812
    with h5py.File(path, "w") as handle:
        handle.attrs.update(subject=subject, session="20251112", task=task, condition=condition, status="valid", stage="clean", recording_start_us=origin, time_identical_all_sensors=True)
        handle.create_dataset("Time", data=timestamps)
        handle.create_dataset("t", data=(timestamps - timestamps[0]) / 1e6)
        for sid in SENSOR_IDS:
            sensor = handle.create_group(f"Sensors/{sid}")
            for name in ["Accelerometer", "Gyroscope"]:
                sensor.create_dataset(name, data=np.zeros((len(timestamps), 3)))
    return path


def write_video(root, subject, channel="ch1", task="Sit_to_Stand"):
    path = root / subject / channel / f"{task}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        for _ in range(180):
            frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


def write_pose(root, subject, video, channel="ch1", task="sit_to_stand"):
    path = root / subject / "video_pose" / channel / task / "pose_clean.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(180) / 30
    points = np.tile([[10, 5], [20, 5], [10, 20], [20, 20]], (len(times), 1, 1))
    with h5py.File(path, "w") as handle:
        handle.attrs["keypoint_names"] = json.dumps(["left_hip", "right_hip", "left_knee", "right_knee"])
        handle.create_dataset("timestamps", data=times)
        handle.create_dataset("track_id", data=np.ones(len(times), int))
        handle.create_dataset("keypoints/clean_xy", data=points)
        handle.create_dataset("flags/usable_raw", data=np.ones((len(times), 4), bool))
        handle.create_dataset("flags/interpolated", data=np.zeros((len(times), 4), bool))
    metadata = dict(subject=subject, channel=channel, task=task, source_video=str(video), participant_selection=dict(review_status="not_manually_reviewed"))
    (path.parent / "metadata.json").write_text(json.dumps(metadata))
    return path


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        settings = json.loads((HERE / "alignment_manifest.example.json").read_text())["settings"]
        self.config = dict(data_root=str(self.root), settings=settings, pairs=[])

    def test_all_subjects_are_accounted_for_without_fabricating_inputs_or_validation(self):
        write_video(self.root, "Sub001")
        write_imu(self.root, "Sub002", "20251112-130000_Sit_to_Stand.h5")
        write_imu(self.root, "Sub003", "20251112-130000_Sit_to_Stand.h5")
        write_video(self.root, "Sub003")
        (self.root / "Sub003/ch1/Walking.tmp.mp4").write_bytes(b"incomplete")
        result = build_manifest(self.config, self.root, self.root)
        self.assertEqual(result["preparation"]["subjects_scanned"], 3)
        self.assertEqual(len(result["pairs"]), 1)
        pair = result["pairs"][0]
        self.assertEqual(pair["subject"], "Sub003")
        self.assertFalse(pair["verified"])
        self.assertFalse(result["settings"]["pilot_reviewed"])
        self.assertEqual(pair["events"], [])
        self.assertEqual(pair["preparation"]["missing_pose_cameras"], ["ch1"])
        self.assertEqual(pair["cameras"]["ch1"]["pose_file"], "Sub003/video_pose/ch1/sit_to_stand/pose_clean.h5")
        self.assertEqual({row["subject"] for row in result["preparation"]["skipped"]}, {"Sub001", "Sub002"})

    def test_refresh_observes_new_poses_and_preserves_authored_review_fields(self):
        write_imu(self.root, "Sub003", "20251112-130000_Sit_to_Stand.h5")
        video = write_video(self.root, "Sub003")
        cache = {}
        result = build_manifest(self.config, self.root, self.root, cache)
        pair = result["pairs"][0]
        pair.update(id="reviewed_trial", verified=True, match_notes="Verified attempt using video clock", fit_window_s=[1, 5], offset_range_s=[-6, -4], events=[dict(label="observed_event", source_s=5, reference_s=1, role="validate")])
        pair["imu_signal"].update(axis="z", sign=-1)
        pair["cameras"]["ch1"].update(verified=True, exclusions_s=[[2, 2.2]])
        result["settings"]["pilot_reviewed"] = True
        before = copy.deepcopy(pair)
        write_pose(self.root, "Sub003", video)
        updated = build_manifest(result, self.root, self.root, cache)
        after = updated["pairs"][0]
        self.assertEqual(after["preparation"]["missing_pose_cameras"], [])
        self.assertTrue(after["cameras"]["ch1"]["input_evidence"]["pose_available"])
        for key in ["id", "verified", "match_notes", "imu_signal", "fit_window_s", "offset_range_s", "events"]:
            self.assertEqual(after[key], before[key])
        self.assertEqual(after["cameras"]["ch1"]["exclusions_s"], [[2, 2.2]])
        self.assertTrue(updated["settings"]["pilot_reviewed"])

    def test_repeated_attempts_and_sway_conditions_remain_distinct(self):
        for hour in ["130000", "130200"]:
            write_imu(self.root, "Sub003", f"20251112-{hour}_Sit_to_Stand.h5")
        write_imu(self.root, "Sub003", "20251112-130400_Sway.h5", "sway", "eyes_closed")
        write_video(self.root, "Sub003")
        write_video(self.root, "Sub003", task="Sway_open")
        write_video(self.root, "Sub003", task="Sway_close")
        result = build_manifest(self.config, self.root, self.root)
        pairs = result["pairs"]
        self.assertEqual([pair["attempt"] for pair in pairs[:2]], ["1", "2"])
        self.assertEqual(len(result["preparation"]["repeated_trial_groups"]), 1)
        self.assertTrue(all(len(pair["preparation"]["candidate_imu_files"]) == 2 for pair in pairs[:2]))
        self.assertIn("sway_close", pairs[2]["cameras"]["ch1"]["pose_file"])
        self.assertEqual(result["preparation"]["unmatched_videos"][0]["task"], "sway_open")

    def test_condition_review_rematches_cameras_and_preserves_source(self):
        path = write_imu(self.root, "Sub003", "20251112-130400_Sway.h5", "sway", "eyes_closed")
        write_video(self.root, "Sub003", task="Sway_open")
        write_video(self.root, "Sub003", task="Sway_close")
        config = build_manifest(self.config, self.root, self.root)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        review = dict(status="corrected", recorded_condition="eyes_closed", condition="eyes_open", source_sha256=digest, reviewer="test reviewer", evidence=[dict(notes="Reviewed video condition")])
        config["condition_reviews"] = {"Sub003": {path.stem: review}}
        result = build_manifest(config, self.root, self.root)
        pair = result["pairs"][0]
        self.assertEqual(pair["condition"], "eyes_open")
        self.assertIn("sway_open", pair["cameras"]["ch1"]["pose_file"])
        self.assertEqual(pair["condition_review"], review)
        self.assertFalse(pair["verified"])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        config["condition_reviews"]["Sub003"][path.stem]["source_sha256"] = "stale"
        rejected = build_manifest(config, self.root, self.root)
        self.assertEqual(rejected["pairs"], [])
        self.assertIn("source hash differs", rejected["preparation"]["skipped"][0]["reason"])

    def test_invalid_sensor_time_axis_is_excluded(self):
        path = write_imu(self.root, "Sub003", "20251112-130000_Sit_to_Stand.h5")
        write_video(self.root, "Sub003")
        with h5py.File(path, "a") as handle:
            handle["Sensors/6306"].create_dataset("Time", data=handle["Time"][:] + 1000)
        result = build_manifest(self.config, self.root, self.root)
        self.assertEqual(result["pairs"], [])
        self.assertIn("consistent Time/t axis", result["preparation"]["skipped"][0]["reason"])

    def test_refresh_keeps_validated_transfer_sources_before_dependents(self):
        for hour in ["130000", "130200"]:
            write_imu(self.root, "Sub003", f"20251112-{hour}_Sit_to_Stand.h5")
        write_video(self.root, "Sub003")
        result = build_manifest(self.config, self.root, self.root)
        first, second = result["pairs"]
        first["transfer"] = dict(pair_id=second["id"], continuity_verified=True, reference_start_delta_s=-120, notes="Reviewed clip boundaries")
        ordered = build_manifest(result, self.root, self.root)
        self.assertEqual([pair["id"] for pair in ordered["pairs"]], [second["id"], first["id"]])
        second["transfer"] = dict(pair_id=first["id"])
        with self.assertRaisesRegex(ValueError, "cycle"):
            build_manifest(result, self.root, self.root)

    def test_separate_pose_root_and_atomic_manifest_refresh(self):
        write_imu(self.root, "Sub003", "20251112-130000_Sit_to_Stand.h5")
        video = write_video(self.root, "Sub003")
        pose_root = self.root / "poses"
        pose_root.mkdir()
        write_pose(pose_root, "Sub003", video)
        path = self.root / "manifest.json"
        config = dict(self.config, pose_root=str(pose_root))
        path.write_text(json.dumps(config))
        result = refresh_manifest(path)
        self.assertEqual(result, json.loads(path.read_text()))
        self.assertFalse(path.with_name(".manifest.json.pending").exists())
        self.assertTrue(result["pairs"][0]["cameras"]["ch1"]["input_evidence"]["pose_available"])


if __name__ == "__main__":
    unittest.main()
