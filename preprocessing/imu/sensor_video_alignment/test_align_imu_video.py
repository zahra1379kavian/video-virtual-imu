import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .align_imu_video import automatic_pair, fit_automatic, finish_automatic, resolve_automatic_attempts, check_events, estimate_map, fit_offset, prepare_signal, process_pair, read_imu, read_pose, resample_values, transfer_automatic_sessions, transfer_map
else:
    from align_imu_video import automatic_pair, fit_automatic, finish_automatic, resolve_automatic_attempts, check_events, estimate_map, fit_offset, prepare_signal, process_pair, read_imu, read_pose, resample_values, transfer_automatic_sessions, transfer_map

HERE = Path(__file__).resolve().parent
SENSOR_IDS = ["6306", "6307", "6360", "7445", "7449", "7450", "7452", "7457", "7461", "7464", "7467", "7468", "7469", "7490", "7507"]


def angle(times):
    return 0.4 * np.sin(0.4 * times + 0.01 * times ** 2) + 0.25 * np.sin(1.5 * times)


def velocity(times):
    return 0.4 * (0.4 + 0.02 * times) * np.cos(0.4 * times + 0.01 * times ** 2) + 0.375 * np.cos(1.5 * times)


def write_recordings(folder):
    origin = 1762981766618866
    time_us = origin + 3007620 + np.arange(7300, dtype=np.int64) * 7813
    times = (time_us - origin) / 1e6
    offset, camera_offset = -5.23, 0.31
    path = folder / "imu.h5"
    with h5py.File(path, "w") as handle:
        handle.attrs.update(recording_start_us=origin, stage="clean", subject="Sub003", session="20251112", task="sit_to_stand", condition="5x", source_file="raw_trial.h5", time_identical_all_sensors=True)
        handle.create_dataset("Time", data=time_us)
        handle.create_dataset("t", data=(time_us - time_us[0]) / 1e6)
        acc = np.column_stack([np.sin(2 * np.pi * 50 * times), np.zeros(len(times)), np.full(len(times), 9.81)])
        gyro = np.column_stack([np.zeros(len(times)), velocity(times), np.zeros(len(times))])
        quat = np.tile([1, 0, 0, 0], (len(times), 1))
        for sensor_id in SENSOR_IDS:
            group = handle.create_group(f"Sensors/{sensor_id}")
            group.attrs["position"] = sensor_id
            group.create_dataset("Accelerometer", data=acc)
            group.create_dataset("Gyroscope", data=gyro)
            group.create_dataset("Orientation", data=quat)
    pair = dict(id="pilot", subject="Sub003", session="20251112", task="sit_to_stand", condition="5x", attempt="2", verified=True, match_notes="Known paired synthetic recording, second attempt", imu_file="imu.h5", reference_camera="ch1")
    pair["imu_signal"] = dict(kind="gyro", sensor="6306", axis="y", sign=1)
    pair.update(fit_window_s=[2, 50], offset_range_s=[-6, -4])
    pair["events"] = [dict(label=f"imu_{i}", source_s=time, reference_s=time + offset, role="validate") for i, time in enumerate([10, 30, 54])]
    pair["cameras"] = {}
    for camera_id, shift in [("ch1", 0), ("ch2", camera_offset)]:
        directory = folder / camera_id
        directory.mkdir()
        pts = np.arange(1650) / 30
        pts[1::3] += 0.002
        theta = angle(pts + shift - offset)
        hip = np.tile([100, 100], (len(pts), 1))
        knee = hip + 100 * np.column_stack([np.sin(theta), np.cos(theta)])
        points = np.stack([hip, knee], axis=1)
        with h5py.File(directory / "pose_clean.h5", "w") as handle:
            handle.attrs["keypoint_names"] = json.dumps(["left_hip", "left_knee"])
            handle.attrs["smoothing"] = "Synthetic calibrated motion; no smoothing"
            handle.create_dataset("timestamps", data=pts)
            handle.create_dataset("track_id", data=np.ones(len(pts), int))
            handle.create_dataset("keypoints/clean_xy", data=points)
            handle.create_dataset("flags/usable_raw", data=np.ones((len(pts), 2), bool))
            handle.create_dataset("flags/interpolated", data=np.zeros((len(pts), 2), bool))
        config = dict(pose_file=f"{camera_id}/pose_clean.h5", verified=True, signal=dict(kind="thigh_velocity", side="left", sign=1, plane_verified=True))
        if camera_id != "ch1":
            config.update(fit_window_s=[2, 50], offset_range_s=[-1, 1])
            config["events"] = [dict(label=f"camera_{i}", source_s=time - shift, reference_s=time, role="validate") for i, time in enumerate([5, 25, 48])]
        pair["cameras"][camera_id] = config
    return pair


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.settings = json.loads((HERE / "alignment_manifest.example.json").read_text())["settings"]
        self.settings["pilot_reviewed"] = True
        self.source_t = np.arange(3.00762, 150, 1 / 128)
        self.video_t = np.arange(0, 145, 1 / 30)
        self.source = dict(times=self.source_t, values=velocity(self.source_t))
        self.reference = dict(times=self.video_t, values=velocity(self.video_t + 5.23))
        self.config = dict(fit_window_s=[2, 50], offset_range_s=[-6, -4])
        self.config["events"] = [dict(label=f"heldout_{i}", source_s=time, reference_s=time - 5.23, role="validate") for i, time in enumerate([10, 70, 135])]

    def test_known_offset_requires_independent_accuracy(self):
        report = estimate_map(self.reference, self.source, self.config, self.settings, False)
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(report["model"], "offset")
        self.assertAlmostEqual(report["offset_s"], -5.23, places=2)
        self.assertLess(report["validation"]["max_abs_error_ms"], 6)
        self.assertGreater(report["correlation"], 0.99)

    def test_high_correlation_does_not_override_bad_events(self):
        self.config["events"][1]["reference_s"] += 0.15
        report = estimate_map(self.reference, self.source, self.config, self.settings, False)
        self.assertEqual(report["status"], "unresolved")
        self.assertGreater(report["correlation"], 0.99)
        self.assertGreater(report["validation"]["max_abs_error_ms"], 100)

    def test_validation_must_cover_full_duration(self):
        self.config["events"] = [dict(label=f"early_{i}", source_s=time, reference_s=time - 5.23, role="validate") for i, time in enumerate([10, 12, 14])]
        report = estimate_map(self.reference, self.source, self.config, self.settings, False)
        self.assertEqual(report["status"], "unresolved")
        self.assertIn("beginning, middle and end", " ".join(report["reasons"]))

    def test_independent_events_are_removed_from_fitting(self):
        self.config["fit_window_s"] = [2, 140]
        for event in self.config["events"]:
            near = np.abs(self.video_t - event["reference_s"]) < 0.08
            self.reference["values"][near] = 1000
        report = estimate_map(self.reference, self.source, self.config, self.settings, False)
        self.assertEqual(report["status"], "accepted")
        self.assertGreater(report["correlation"], 0.99)

    def test_drift_needs_separate_events_and_better_validation(self):
        offset, rate = -5.3, 1.001
        self.reference["values"] = velocity((self.video_t - offset) / rate)
        self.config.update(fit_window_s=[10, 135], offset_range_s=[-6, -4])
        heldout = [dict(label=f"check_{i}", source_s=time, reference_s=offset + rate * time, role="validate") for i, time in enumerate([10, 70, 135])]
        calibration = [dict(label=f"rate_{i}", source_s=time, reference_s=offset + rate * time, role="drift") for i, time in enumerate([20, 140])]
        self.config["events"] = heldout + calibration
        report = estimate_map(self.reference, self.source, self.config, self.settings, False)
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(report["model"], "offset_and_rate")
        self.assertAlmostEqual(report["rate"], rate, places=10)
        self.assertLess(report["validation"]["max_abs_error_ms"], 0.001)
        self.assertGreater(report["offset_validation"]["max_abs_error_ms"], self.settings["event_tolerance_ms"])

    def test_periodic_competing_peaks_are_unresolved(self):
        times = np.arange(0, 40, 1 / 128)
        source = dict(times=times, values=np.sin(np.pi * times))
        reference = dict(times=times, values=np.sin(np.pi * (times + 2)))
        report = fit_offset(reference, source, [8, 25], [-6, 0], [], self.settings)
        self.assertEqual(report["status"], "unresolved")
        self.assertIn("ambiguous", " ".join(report["reasons"]))

    def test_quiet_signal_and_boundary_maximum_are_unresolved(self):
        quiet = dict(times=self.source_t, values=np.zeros(len(self.source_t)))
        report = fit_offset(quiet, quiet, [8, 25], [-6, 0], [], self.settings)
        self.assertEqual(report["status"], "unresolved")
        report = fit_offset(self.reference, self.source, [2, 50], [-5.23, -4], [], self.settings)
        self.assertEqual(report["status"], "unresolved")
        self.assertIn("boundary", " ".join(report["reasons"]))

    def test_unreviewed_thresholds_never_accept(self):
        self.settings["pilot_reviewed"] = False
        report = estimate_map(self.reference, self.source, self.config, self.settings, False)
        self.assertEqual(report["status"], "unresolved")
        self.assertIn("pilot review", " ".join(report["reasons"]))

    def test_repetition_order_and_duplicate_events_are_rejected(self):
        events = [dict(label="first", source_s=10, reference_s=20, role="validate"), dict(label="second", source_s=12, reference_s=18, role="validate")]
        with self.assertRaisesRegex(ValueError, "order"):
            check_events(events, self.source, self.reference, self.settings)
        with self.assertRaisesRegex(ValueError, "distinct"):
            check_events([events[0], events[0]], self.source, self.reference, self.settings)

    def test_downsampling_suppresses_aliases_and_preserves_gaps(self):
        times = np.arange(0, 20, 1 / 128)
        values = np.sin(2 * np.pi * 2 * times) + np.sin(2 * np.pi * 50 * times)
        keep = (times < 8) | (times > 9)
        query = np.arange(0, 20, 1 / 30)
        tracks = np.where(times[keep] < 13, 1, 2)
        result = resample_values(times[keep], values[keep], query, self.settings, 30, tracks=tracks)
        self.assertTrue(np.isnan(result[(query >= 8) & (query <= 9)]).all())
        self.assertTrue(np.isnan(result[np.abs(query - 13) < 0.2]).all())
        valid = np.isfinite(result)
        self.assertLess(np.std(result[valid] - np.sin(2 * np.pi * 2 * query[valid])), 0.02)

    def test_orientation_interpolation_handles_antipodal_quaternions(self):
        times = np.arange(0, 6, 1 / 128)
        rotations = Rotation.from_euler("z", 0.3 * times)
        quats = rotations.as_quat()[:, [3, 0, 1, 2]]
        quats[::2] *= -1
        query = np.arange(1, 5, 1 / 30)
        result = resample_values(times, quats, query, self.settings, orientations=True)
        np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, atol=1e-10)
        delta = Rotation.from_quat(result[:, [1, 2, 3, 0]]).inv() * Rotation.from_euler("z", 0.3 * query)
        self.assertLess(delta.magnitude().max(), 1e-10)

    def test_continuous_transfer_composes_origins_and_clip_boundaries(self):
        pair = dict(subject="Sub003", session="20251112", reference_camera="ch1")
        mapping = dict(status="accepted", offset_s=-5.3, rate=1.001, validation=dict(median_abs_error_ms=2, max_abs_error_ms=5))
        history = {"prior": dict(pair, imu_map=mapping)}
        transfer = dict(pair_id="prior", continuity_verified=True, reference_start_delta_s=30.025, notes="Both recordings and boundaries verified")
        report = transfer_map(transfer, history, pair, self.settings, 30)
        self.assertAlmostEqual(report["offset_s"], -5.295)
        self.assertEqual(report["validation"]["inherited_from"], "prior")
        transfer["continuity_verified"] = False
        with self.assertRaisesRegex(ValueError, "uninterrupted"):
            transfer_map(transfer, history, pair, self.settings, 30)

    def test_pose_missing_points_and_identity_switches_are_excluded(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            path = folder / "ch1/pose_clean.h5"
            with h5py.File(path, "r+") as handle:
                times = handle["timestamps"][:]
                valid = handle["flags/usable_raw"][:]
                valid[(times > 5) & (times < 6)] = False
                handle["flags/usable_raw"][:] = valid
                tracks = np.where(times < 8, 1, 2)
                handle["track_id"][:] = tracks
                interpolated = handle["flags/interpolated"][:]
                interpolated[np.argmin(abs(times - 3)), 1] = True
                handle["flags/interpolated"][:] = interpolated
            spec = pair["cameras"]["ch1"]["signal"]
            pose = read_pose(path, spec, [], self.settings)
            prepared = prepare_signal(pose, self.settings)
            times, values = prepared["times"], prepared["values"]
            self.assertTrue(np.isnan(values[(times > 5) & (times < 6)]).all())
            self.assertTrue(np.isnan(values[np.abs(times - 8) < 0.15]).all())
            self.assertTrue(np.isnan(pose["values"][np.argmin(abs(pose["times"] - 3))]))

    def test_integer_origin_preserves_cut_delay_and_clock_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            path = folder / "imu.h5"
            with h5py.File(path, "r+") as handle:
                old = int(handle.attrs["recording_start_us"])
                origin = 9007199254740990
                time_us = handle["Time"][:] - old + origin
                handle["Time"][:] = time_us
                handle.attrs["recording_start_us"] = origin
            trial = read_imu(path, pair["imu_signal"], [], self.settings)
            self.assertEqual(trial["times"][0], 3.00762)
            self.assertEqual(trial["time_us"][0] - trial["origin_us"], 3007620)
            with h5py.File(path, "r+") as handle:
                time_us[20] += 1
                handle.create_dataset("Sensors/6307/Time", data=time_us)
            with self.assertRaisesRegex(ValueError, "timestamps differ"):
                read_imu(path, pair["imu_signal"], [], self.settings)

    def test_cli_exports_all_sensors_on_actual_camera_pts_without_changing_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            manifest = folder / "manifest.json"
            manifest.write_text(json.dumps(dict(data_root=".", settings=self.settings, pairs=[pair])))
            sources = [folder / "imu.h5", folder / "ch1/pose_clean.h5", folder / "ch2/pose_clean.h5"]
            before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]
            output = folder / "aligned"
            command = [sys.executable, str(HERE / "align_imu_video.py"), str(manifest), "--reviewed", "--output", str(output), "--orientations"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads((output / "pilot/alignment.json").read_text())
            self.assertEqual(report["status"], "accepted")
            self.assertAlmostEqual(report["imu_map"]["offset_s"], -5.23, places=2)
            self.assertAlmostEqual(report["camera_maps"]["ch2"]["offset_s"], 0.31, places=2)
            self.assertEqual(report["cut_elapsed_s"], 3.00762)
            for camera_id in ["ch1", "ch2"]:
                with h5py.File(output / f"pilot/{camera_id}/imu_aligned.h5", "r") as handle, h5py.File(folder / f"{camera_id}/pose_clean.h5", "r") as pose:
                    metadata = json.loads(handle.attrs["alignment_metadata"])
                    self.assertEqual(metadata["imu_map"]["status"], "accepted")
                    index = handle["Frames/frame_index"][:]
                    np.testing.assert_array_equal(handle["Frames/timestamps"][:], pose["timestamps"][:][index])
                    raw_elapsed = (handle["Native/Time"][:] - report["origin_us"]) / 1e6
                    np.testing.assert_array_equal(handle["Native/u"][:], raw_elapsed)
                    self.assertEqual(len(handle["Frames/Sensors"]), 15)
                    valid = handle["Frames/valid"][:]
                    self.assertGreater(valid.sum(), 1000)
                    acc = handle["Frames/Sensors/6306/Accelerometer"][:]
                    self.assertLess(np.std(acc[valid, 0]), 0.02)
                    for sensor_id in SENSOR_IDS:
                        np.testing.assert_array_equal(handle[f"Frames/Sensors/{sensor_id}/Gyroscope"][:], handle["Frames/Sensors/6306/Gyroscope"][:])
                    quat = handle["Frames/Sensors/6306/Orientation"][:]
                    np.testing.assert_allclose(np.linalg.norm(quat[valid], axis=1), 1)
            after = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]
            self.assertEqual(before, after)
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("protected", result.stderr)

    def test_existing_exports_are_protected_when_functions_are_called_directly(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            path = folder / "aligned/pilot/ch1/imu_aligned.h5"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"existing result")
            report = process_pair(pair, folder, folder / "aligned", {}, self.settings)
            self.assertEqual(report["status"], "partial")
            self.assertEqual(path.read_bytes(), b"existing result")
            self.assertIn("protected", " ".join(report["camera_maps"]["ch1"]["reasons"]))

    def test_default_outputs_and_summaries_stay_in_each_subject_imu_directory(self):
        for mode in ["manifest", "command_line"]:
            with self.subTest(roots=mode), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                data_root, pose_root = folder / "preprocessed", folder / "poses"
                pairs = []
                for subject in ["Sub003", "Sub004"]:
                    pose_dir = pose_root / subject
                    pose_dir.mkdir(parents=True)
                    pair = write_recordings(pose_dir)
                    imu_dir = data_root / subject / "imu" / "cleanData"
                    imu_dir.mkdir(parents=True)
                    imu_file = imu_dir / "trial.h5"
                    (pose_dir / "imu.h5").rename(imu_file)
                    with h5py.File(imu_file, "r+") as handle:
                        handle.attrs["subject"] = subject
                    pair.update(id=f"{subject}_trial", subject=subject, imu_file=str(imu_file.relative_to(data_root)))
                    for config in pair["cameras"].values():
                        config["pose_file"] = f"{subject}/{config['pose_file']}"
                    pairs.append(pair)
                manifest = folder / "manifest.json"
                config = dict(data_root="preprocessed", pose_root="poses", settings=self.settings, pairs=pairs)
                command = [sys.executable, str(HERE / "align_imu_video.py"), str(manifest), "--reviewed"]
                if mode == "command_line":
                    config.update(data_root="missing_imu_root", pose_root="missing_pose_root")
                    command.extend(["--data-root", str(data_root), "--pose-root", str(pose_root)])
                manifest.write_text(json.dumps(config))
                result = subprocess.run(command, capture_output=True, text=True, cwd=folder)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                for pair in pairs:
                    output = data_root / pair["subject"] / "imu" / "alignedData"
                    report_path = output / pair["id"] / "alignment.json"
                    report = json.loads(report_path.read_text())
                    self.assertEqual(report["status"], "accepted")
                    self.assertEqual(report["data_root"], str(data_root))
                    self.assertEqual(report["pose_root"], str(pose_root))
                    self.assertEqual(report["imu_source"], str(data_root / pair["imu_file"]))
                    for camera in pair["cameras"]:
                        self.assertTrue((output / pair["id"] / camera / "imu_aligned.h5").is_file())
                        self.assertEqual(report["camera_maps"][camera]["pose_source"], str(pose_root / pair["cameras"][camera]["pose_file"]))
                    summary = json.loads((output / "summary.json").read_text())
                    self.assertEqual([row["subject"] for row in summary["pairs"]], [pair["subject"]])
                    self.assertEqual(summary["pairs"][0]["report"], str(report_path))
                self.assertFalse((folder / "imu_video_alignment").exists())
                self.assertFalse((folder / "summary.json").exists())

    def test_missing_root_fails_before_creating_output_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            config = json.loads((HERE / "alignment_manifest.example.json").read_text())
            config["data_root"] = "missing_dataset"
            manifest = folder / "manifest.json"
            manifest.write_text(json.dumps(config))
            command = [sys.executable, str(HERE / "align_imu_video.py"), str(manifest), "--reviewed"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing_dataset", result.stderr)
            self.assertFalse((folder / "missing_dataset").exists())
            self.assertFalse(list(folder.rglob("alignment.json")))

    def test_default_cli_estimates_unreviewed_manifest_and_can_rerun(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            pair.update(verified=False, match_notes="", events=[])
            for camera in pair["cameras"].values():
                camera.update(verified=False, events=[])
                camera["signal"]["plane_verified"] = False
            self.settings["pilot_reviewed"] = False
            manifest = folder / "manifest.json"
            manifest.write_text(json.dumps(dict(data_root=".", settings=self.settings, pairs=[pair])))
            before = manifest.read_bytes()
            command = [sys.executable, str(HERE / "align_imu_video.py"), str(manifest)]
            for run in range(2):
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                printed = [line.strip().removeprefix("HDF5: ") for line in result.stdout.splitlines() if line.strip().startswith("HDF5: ")]
                self.assertEqual(len(printed), 1)
                self.assertTrue(all(Path(path).is_file() for path in printed))
                self.assertIn("Aligned HDF5 files: 1", result.stdout)
            reports = list(folder.glob("Sub003/imu/alignedData/*/pilot/alignment.json"))
            self.assertEqual(len(reports), 2)
            for path in reports:
                report = json.loads(path.read_text())
                self.assertEqual(report["status"], "estimated")
                self.assertEqual(report["mode"], "automatic_estimate")
                self.assertAlmostEqual(report["imu_map"]["offset_s"], -5.23, places=2)
                self.assertEqual(report["camera_maps"]["ch2"]["offset_s"], 0)
                self.assertEqual(report["camera_maps"]["ch2"]["rate"], 1)
                self.assertFalse(report["configuration"]["verified"])
                self.assertTrue(report["assumptions"])
                self.assertEqual(set(report["exports"]), {"imu"})
                self.assertTrue(report["shared_camera_timeline"])
                self.assertEqual(report["synchronized_cameras"], ["ch1", "ch2"])
                self.assertEqual(Path(report["exports"]["imu"]["path"]), path.parent / "imu_aligned_estimated.h5")
                summary = json.loads((path.parent.parent / "summary.json").read_text())
                self.assertEqual(summary["hdf5_files"], 1)
                self.assertEqual(summary["pairs"][0]["exports"], report["exports"])
                with Path(summary["export_index"]).open(newline="") as handle:
                    indexed = list(csv.DictReader(handle))
                self.assertEqual({row["hdf5_path"] for row in indexed}, {export["path"] for export in report["exports"].values()})
                self.assertTrue(all(int(row["file_bytes"]) == Path(row["hdf5_path"]).stat().st_size for row in indexed))
                self.assertEqual(indexed[0]["reference_camera"], report["reference_camera"])
                self.assertEqual(json.loads(indexed[0]["synchronized_cameras"]), ["ch1", "ch2"])
                for export in report["exports"].values():
                    with h5py.File(export["path"]) as handle:
                        self.assertEqual(handle.attrs["stage"], "aligned_estimated")
                        self.assertEqual(Path(handle.attrs["alignment_report_file"]), path)
                        metadata = json.loads(handle.attrs["alignment_metadata"])
                        self.assertFalse(metadata["independently_validated"])
                        self.assertTrue(metadata["shared_camera_timeline"])
                        self.assertEqual(metadata["synchronized_cameras"], ["ch1", "ch2"])
                        self.assertEqual(set(handle["Frames/Sensors"]), set(SENSOR_IDS))
                        self.assertEqual(set(handle["Native/Sensors"]), set(SENSOR_IDS))
            result = subprocess.run(command + ["--estimate-only"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn("  HDF5: ", result.stdout)
            self.assertIn("No HDF5 files were written: --estimate-only was requested.", result.stdout)
            reports = sorted(folder.glob("Sub003/imu/alignedData/*/pilot/alignment.json"))
            self.assertEqual(json.loads(reports[-1].read_text())["exports"], {})
            summary = json.loads((reports[-1].parent.parent / "summary.json").read_text())
            self.assertEqual(summary["hdf5_files"], 0)
            with Path(summary["export_index"]).open(newline="") as handle:
                self.assertEqual(list(csv.DictReader(handle)), [])
            self.assertEqual(before, manifest.read_bytes())

    def test_automatic_fitting_selects_axis_and_sign_without_editing_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            with h5py.File(folder / "imu.h5", "r+") as handle:
                for sensor in handle["Sensors"].values():
                    gyro = sensor["Gyroscope"][:]
                    gyro[:, 2], gyro[:, 1] = -gyro[:, 1].copy(), 0
                    sensor["Gyroscope"][:] = gyro
            pair.update(verified=False, match_notes="", fit_window_s=[500, 510], offset_range_s=[200, 210])
            before = json.dumps(pair)
            report = automatic_pair(pair, folder, folder, self.settings)
            mapping = report["imu_camera_maps"]["ch1"]
            self.assertEqual(mapping["status"], "estimated")
            self.assertEqual(mapping["imu_signal"]["axis"], "z")
            self.assertEqual(mapping["imu_signal"]["sign"], -1)
            self.assertAlmostEqual(mapping["offset_s"], -5.23, places=2)
            self.assertEqual(before, json.dumps(pair))

    def test_automatic_fitting_rejects_quiet_and_unrelated_signals(self):
        quiet = dict(self.source, values=np.zeros(len(self.source_t)))
        noise = dict(self.source, values=np.random.default_rng(17).normal(size=len(self.source_t)))
        for source in [quiet, noise]:
            report = fit_automatic(self.reference, source, self.settings)
            self.assertEqual(report["status"], "unresolved")
            self.assertTrue(report["reasons"])

    def test_automatic_attempts_cannot_both_claim_one_video(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            reports = [automatic_pair(dict(pair, id=identifier), folder, folder, self.settings) for identifier in ["first", "second"]]
            resolve_automatic_attempts(reports, self.settings)
            for report in reports:
                for mapping in report["imu_camera_maps"].values():
                    self.assertEqual(mapping["status"], "unresolved")
                    self.assertIn("multiple IMU attempts", mapping["reasons"][0])
            for report, correlation in zip(reports, [.99, .8]):
                for mapping in report["imu_camera_maps"].values():
                    mapping.update(status="estimated", correlation=correlation)
            resolve_automatic_attempts(reports, self.settings)
            self.assertTrue(all(mapping["status"] == "estimated" for mapping in reports[0]["imu_camera_maps"].values()))
            self.assertTrue(all(mapping["status"] == "unresolved" for mapping in reports[1]["imu_camera_maps"].values()))

    def test_automatic_attempts_with_different_best_cameras_cannot_share_one_trial(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            reports = [automatic_pair(dict(pair, id=identifier), folder, folder, self.settings) for identifier in ["first", "second"]]
            for report, camera, correlation in zip(reports, ["ch1", "ch2"], [.99, .8]):
                for mapping in report["imu_camera_maps"].values():
                    mapping.update(status="unresolved", reasons=["insufficient usable motion"])
                report["imu_camera_maps"][camera].update(status="estimated", correlation=correlation, reasons=[])
            resolve_automatic_attempts(reports, self.settings)
            for report in reports:
                finish_automatic(report, folder, folder, folder / "output", self.settings, False, False)
            self.assertEqual(reports[0]["status"], "estimated")
            self.assertEqual(reports[0]["reference_camera"], "ch1")
            self.assertEqual(reports[1]["status"], "unresolved")
            self.assertEqual(reports[1]["exports"], {})
            self.assertTrue(all(mapping["status"] != "estimated" for mapping in reports[1]["imu_camera_maps"].values()))
            self.assertEqual(list((folder / "output").rglob("*.h5")), [folder / "output/first/imu_aligned_estimated.h5"])

    def test_verified_zero_overlap_excludes_false_fit_from_another_camera(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            report = automatic_pair(pair, folder, folder, self.settings)
            mapping = report["imu_camera_maps"]["ch1"]
            mapping.update(status="unmatched", reasons=["session clock places this attempt outside the video"], provenance=dict(status="auto_verified_clip_source"), session_transfer=dict(overlap_s=0.0))
            report["imu_camera_maps"]["ch2"].update(status="estimated", correlation=.99, reasons=[])
            resolve_automatic_attempts([report], self.settings)
            finish_automatic(report, folder, folder, folder / "output", self.settings, False, False)
            self.assertEqual(report["status"], "unmatched")
            self.assertEqual(report["imu_camera_maps"]["ch2"]["status"], "unmatched")
            self.assertEqual(report["exports"], {})
            self.assertFalse(list((folder / "output").rglob("*.h5")))

    def test_automatic_estimation_still_rejects_metadata_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            pair.update(verified=False, match_notes="", subject="Sub999")
            report = process_pair(pair, folder, folder / "estimates", {}, self.settings, automatic=True)
            self.assertEqual(report["status"], "unresolved")
            self.assertIn("IMU subject differs", " ".join(report["reasons"]))
            self.assertEqual(report["exports"], {})

    def test_reviewed_sway_condition_exports_without_changing_recorded_label(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            pair.update(task="sway", condition="eyes_open", verified=False)
            source = folder / pair["imu_file"]
            with h5py.File(source, "a") as handle:
                handle.attrs.update(task="sway", condition="eyes_closed")
            for camera in pair["cameras"].values():
                path = (folder / camera["pose_file"]).parent / "metadata.json"
                metadata = dict(subject=pair["subject"], task="sway_open", channel=path.parent.name)
                path.write_text(json.dumps(metadata))
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            pair["condition_review"] = dict(status="corrected", condition="eyes_open", recorded_condition="eyes_closed", source_sha256=digest, reviewer="test reviewer", evidence=[dict(notes="Reviewed condition")])
            report = automatic_pair(pair, folder, folder, self.settings)
            finish_automatic(report, folder, folder, folder / "output", self.settings, False, False)
            self.assertEqual(report["status"], "estimated")
            with h5py.File(report["exports"]["imu"]["path"]) as handle:
                metadata = json.loads(handle.attrs["alignment_metadata"])
                self.assertEqual(metadata["condition"], "eyes_open")
                self.assertEqual(metadata["configuration"]["condition_review"]["recorded_condition"], "eyes_closed")
                self.assertFalse(metadata["independently_validated"])
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)
            pair["condition_review"]["source_sha256"] = "stale"
            rejected = automatic_pair(pair, folder, folder, self.settings)
            self.assertEqual(rejected["status"], "unresolved")
            self.assertIn("source hash differs", " ".join(rejected["reasons"]))

    def test_automatic_export_uses_one_shared_camera_clock(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            report = automatic_pair(pair, folder, folder, self.settings)
            report["imu_camera_maps"]["ch1"]["correlation"] = 1.0
            mapping = report["imu_camera_maps"]["ch2"]
            mapping.update(correlation=0.9, rate=1.001)
            finish_automatic(report, folder, folder, folder / "output", self.settings, False, False)
            self.assertEqual(report["reference_camera"], "ch1")
            self.assertEqual(set(report["exports"]), {"imu"})
            self.assertEqual(list((folder / "output").rglob("*.h5")), [folder / "output/pilot/imu_aligned_estimated.h5"])
            self.assertEqual(report["imu_camera_maps"]["ch2"]["rate"], 1.001)
            for camera_map in report["camera_maps"].values():
                self.assertEqual(camera_map["offset_s"], 0)
                self.assertEqual(camera_map["rate"], 1)
            mapping = report["imu_map"]
            with h5py.File(report["exports"]["imu"]["path"]) as handle:
                expected = (handle["Frames/timestamps"][:] - mapping["offset_s"]) / mapping["rate"]
                np.testing.assert_allclose(handle["Frames/imu_query_u"][:], expected)
                np.testing.assert_allclose(handle["Native/timestamps"][:], mapping["offset_s"] + mapping["rate"] * handle["Native/u"][:])

    def test_automatic_shared_export_does_not_require_motion_in_every_camera(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            with h5py.File(folder / "ch2/pose_clean.h5", "r+") as handle:
                handle["keypoints/clean_xy"][:] = handle["keypoints/clean_xy"][0]
            report = automatic_pair(pair, folder, folder, self.settings)
            self.assertEqual(report["imu_camera_maps"]["ch1"]["status"], "estimated")
            self.assertEqual(report["imu_camera_maps"]["ch2"]["status"], "unresolved")
            finish_automatic(report, folder, folder, folder / "output", self.settings, False, False)
            self.assertEqual(report["status"], "estimated")
            self.assertEqual(report["reasons"], [])
            self.assertEqual(report["reference_camera"], "ch1")
            self.assertEqual(set(report["exports"]), {"imu"})
            self.assertEqual(report["exports"]["imu"]["synchronized_cameras"], ["ch1", "ch2"])
            with h5py.File(report["exports"]["imu"]["path"]) as handle:
                self.assertEqual(set(handle["Frames/Sensors"]), set(SENSOR_IDS))
                self.assertEqual(set(handle["Native/Sensors"]), set(SENSOR_IDS))

    def test_automatic_shared_sensor_validity_does_not_depend_on_visible_pose(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            report = automatic_pair(pair, folder, folder, self.settings)
            report["imu_camera_maps"]["ch1"]["correlation"] = 1.0
            report["imu_camera_maps"]["ch2"]["correlation"] = 0.9
            with h5py.File(folder / "ch1/pose_clean.h5", "r+") as handle:
                handle["flags/usable_raw"][600:900] = False
            finish_automatic(report, folder, folder, folder / "output", self.settings, False, False)
            self.assertEqual(report["status"], "estimated")
            with h5py.File(report["exports"]["imu"]["path"]) as handle:
                frame_times = handle["Frames/timestamps"][:]
                occluded = (frame_times > 21) & (frame_times < 29)
                self.assertTrue(occluded.any())
                self.assertFalse(handle["Frames/pose_valid"][:][occluded].any())
                self.assertTrue(handle["Frames/valid"][:][occluded].all())
                for sensor in handle["Frames/Sensors"].values():
                    self.assertTrue(sensor["valid"][:][occluded].all())
                    self.assertTrue(np.isfinite(sensor["Accelerometer"][:][occluded]).all())
                    self.assertTrue(np.isfinite(sensor["Gyroscope"][:][occluded]).all())

    def test_existing_shared_sensor_export_is_protected(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            report = automatic_pair(pair, folder, folder, self.settings)
            path = folder / "output/pilot/imu_aligned_estimated.h5"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"existing shared sensor dataset")
            finish_automatic(report, folder, folder, folder / "output", self.settings, False, False)
            self.assertEqual(report["status"], "unresolved")
            self.assertEqual(report["exports"], {})
            self.assertIn("protected", " ".join(report["reasons"]))
            self.assertEqual(path.read_bytes(), b"existing shared sensor dataset")

    def test_automatic_quiet_clip_exports_from_verified_source_timing(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            active = folder / "active"
            quiet = folder / "quiet"
            active.mkdir()
            quiet.mkdir()
            anchor_pair = write_recordings(active)
            quiet_pair = dict(write_recordings(quiet), id="quiet", verified=False, events=[])
            with h5py.File(quiet / "imu.h5", "r+") as handle:
                handle.attrs["recording_start_us"] += 60000000
                handle["Time"][:] += 60000000
                for sensor in handle["Sensors"].values():
                    sensor["Gyroscope"][:] = 0
            for camera in quiet_pair["cameras"]:
                with h5py.File(quiet / camera / "pose_clean.h5", "r+") as handle:
                    handle["keypoints/clean_xy"][:] = handle["keypoints/clean_xy"][0]
            anchor = automatic_pair(anchor_pair, active, active, self.settings)
            target = automatic_pair(quiet_pair, quiet, quiet, self.settings)
            for report, start in [(anchor, 0), (target, 60)]:
                for camera, mapping in report["imu_camera_maps"].items():
                    mapping["provenance"] = dict(status="auto_verified_clip_source", source_file=f"{camera}.avi", source_start_s=start)
            self.assertTrue(all(mapping["status"] == "unresolved" for mapping in target["imu_camera_maps"].values()))
            transfer_automatic_sessions([anchor, target], self.settings)
            finish_automatic(target, quiet, quiet, quiet / "output", self.settings, False, False)
            self.assertEqual(target["status"], "estimated")
            self.assertEqual(set(target["exports"]), {"imu"})
            for export in target["exports"].values():
                with h5py.File(export["path"]) as handle:
                    self.assertTrue(handle["Frames/pose_valid"][:].any())
                    self.assertTrue(handle["Frames/Sensors/6306/valid"][:].any())
                    metadata = json.loads(handle.attrs["alignment_metadata"])
                    self.assertFalse(metadata["independently_validated"])
                    self.assertTrue(metadata["imu_map"]["correlation_is_inherited"])

    def test_estimates_and_unverified_matches_produce_no_exports(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            pair["events"] = []
            self.settings["pilot_reviewed"] = False
            report = process_pair(pair, folder, folder / "estimates", {}, self.settings, estimate_only=True)
            self.assertEqual(report["status"], "estimated")
            self.assertFalse(report["exports"])
            pair["verified"] = False
            report = process_pair(pair, folder, folder / "unverified", {}, self.settings)
            self.assertEqual(report["status"], "unresolved")
            self.assertFalse(report["exports"])
            self.assertFalse(list(folder.rglob("imu_aligned.h5")))

    def test_label_conflicts_and_quiet_sway_do_not_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            pair["condition"] = "1x"
            report = process_pair(pair, folder, folder / "labels", {}, self.settings)
            self.assertEqual(report["status"], "unresolved")
            self.assertIn("condition differs", " ".join(report["reasons"]))
            pair["condition"], pair["task"] = "5x", "sway"
            with h5py.File(folder / "imu.h5", "r+") as handle:
                handle.attrs["task"] = "sway"
            report = process_pair(pair, folder, folder / "sway", {}, self.settings)
            self.assertEqual(report["status"], "unresolved")
            self.assertIn("continuous-session", " ".join(report["reasons"]))

    def test_pose_and_imu_task_aliases_refer_to_the_same_activity(self):
        for pose_task, imu_task in [("walking", "walk"), ("360_turn", "turn_360")]:
            with self.subTest(task=pose_task), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary)
                pair = write_recordings(folder)
                pair["task"] = imu_task
                with h5py.File(folder / "imu.h5", "r+") as handle:
                    handle.attrs["task"] = imu_task
                for camera in pair["cameras"]:
                    metadata = dict(subject=pair["subject"], task=pose_task, channel=camera)
                    (folder / camera / "metadata.json").write_text(json.dumps(metadata))
                report = process_pair(pair, folder, folder / "estimates", {}, self.settings, estimate_only=True)
                self.assertEqual(report["status"], "estimated", report["reasons"])
                self.assertFalse(report["exports"])

    def test_open_and_closed_eyes_sway_are_not_interchangeable(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pair = write_recordings(folder)
            pair.update(task="sway", condition="eyes_open")
            with h5py.File(folder / "imu.h5", "r+") as handle:
                handle.attrs.update(task="sway", condition="eyes_open")
            for camera in pair["cameras"]:
                metadata = dict(subject=pair["subject"], task="sway_close", channel=camera)
                (folder / camera / "metadata.json").write_text(json.dumps(metadata))
            report = process_pair(pair, folder, folder / "estimates", {}, self.settings, estimate_only=True)
            self.assertEqual(report["status"], "unresolved")
            self.assertIn("condition differs", " ".join(report["camera_maps"]["ch1"]["reasons"]))
            self.assertFalse(report["exports"])

    def test_missing_manifest_is_reported_as_a_command_line_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing_manifest.json"
            result = subprocess.run([sys.executable, str(HERE / "align_imu_video.py"), str(missing)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("missing_manifest.json", result.stderr)
            self.assertIn("can't open", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertFalse(missing.exists())


if __name__ == "__main__":
    unittest.main()
