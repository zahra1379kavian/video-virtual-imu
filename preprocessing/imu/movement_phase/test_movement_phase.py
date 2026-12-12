"""Behavioral checks for phase definitions, clock handling, and missing data."""

import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from .algorithms import PARAMETERS, extract, gait_labels, heading_turns, thigh_inclination
    from .data import discover_trials, read_trial
    from .extract_phases import event_rows, main, phase_intervals, write_samples
else:
    from algorithms import PARAMETERS, extract, gait_labels, heading_turns, thigh_inclination
    from data import discover_trials, read_trial
    from extract_phases import event_rows, main, phase_intervals, write_samples


def make_trial(task, duration=12, condition="unknown", theta=None, yaw=None):
    t = np.arange(0, duration, 1 / 128)
    angles = np.zeros((len(t), 4))
    if yaw is not None:
        angles[:, 2] = yaw(t)
    quaternion = np.tile([1.0, 0, 0, 0], (len(t), 1))
    sensor = dict(values={"Angles": angles, "Orientation": quaternion, "Accelerometer": np.tile([0.0, 0, 9.80665], (len(t), 1)), "Gyroscope": np.zeros((len(t), 3))}, attrs={}, valid=np.ones(len(t), bool))
    sensors = {"6360": sensor}
    if theta is not None:
        offset = 60.0
        rotation = Rotation.from_euler("Y", offset - theta(t), degrees=True)
        thigh = dict(values={"Orientation": rotation.as_quat()[:, [3, 0, 1, 2]]}, attrs={"standing_ref_file": "standing.h5", "quiet_pitch_vs_standing_deg": offset, "quiet_roll_vs_standing_deg": 0.0}, valid=np.ones(len(t), bool))
        sensors.update({"6306": thigh, "6307": thigh})
    return dict(path=Path("synthetic.h5"), clean_path=Path("synthetic.h5"), t=t, fs=128.0, sensors=sensors, valid=np.ones(len(t), bool), quality=[], task=task, subject="Sub001", condition=condition, status="valid", posture="unknown", attrs={}, alignment={}, video_t=t + 3.25, time_us=(t * 1e6).astype(np.int64), source_index=np.arange(len(t)), frames={})


def foot_contact_trial():
    trial = make_trial("walk", duration=8)
    for offset, shank, foot, impact in [(0, "7450", "7469", 0.83), (0.5, "7464", "7452", 0.87)]:
        phase = (trial["t"] + offset) % 1
        shank_rate = -120 * np.exp(-((phase - 0.5) / 0.1) ** 2) + 30 * np.exp(-((phase - 0.2) / 0.06) ** 2) + 30 * np.exp(-((phase - 0.8) / 0.06) ** 2)
        foot_rate = 200 * np.exp(-((phase - 0.35) / 0.04) ** 2) - 150 * np.exp(-((phase - 0.55) / 0.08) ** 2) + 180 * np.exp(-((phase - impact) / 0.05) ** 2)
        for sid, rate in [(shank, shank_rate), (foot, foot_rate)]:
            gyro = np.zeros((len(phase), 3))
            gyro[:, 1] = np.radians(rate)
            trial["sensors"][sid] = dict(values={"Gyroscope": gyro}, attrs={}, valid=np.ones(len(phase), bool))
    return trial


class MovementPhaseTests(unittest.TestCase):
    def test_thigh_posture_uses_standing_reference(self):
        trial = make_trial("sit_to_stand", theta=lambda t: np.interp(t, [0, 2, 4, 6, 8, 12], [60, 60, 0, 0, 60, 60]))
        theta = thigh_inclination(trial)
        self.assertGreater(theta[128], 59)
        self.assertLess(theta[5 * 128], 1)
        result = extract(trial)
        self.assertEqual([item["phase"] for item in result["transitions"]], ["rising", "lowering"])
        self.assertTrue(all(item["complete"] for item in result["transitions"]))
        self.assertEqual(result["lanes"]["task"][128], "seated")
        self.assertEqual(result["lanes"]["task"][5 * 128], "standing")

    def test_initially_standing_trial_is_not_forced_to_start_seated(self):
        trial = make_trial("sit_to_stand", theta=lambda t: np.interp(t, [0, 1, 3, 4, 6, 12], [0, 0, 60, 60, 0, 0]))
        result = extract(trial)
        self.assertEqual(result["lanes"]["task"][0], "standing")
        self.assertEqual([item["phase"] for item in result["transitions"]], ["lowering", "rising"])
        self.assertEqual(sum(item["complete"] and item["phase"] == "rising" for item in result["transitions"]), 1)

    def test_failed_rise_is_retained_without_complete_repetition(self):
        trial = make_trial("sit_to_stand", theta=lambda t: np.interp(t, [0, 1, 3, 4, 6, 12], [60, 60, 40, 40, 60, 60]))
        result = extract(trial)
        self.assertTrue(result["transitions"])
        self.assertFalse(any(item["complete"] for item in result["transitions"]))
        self.assertTrue(all("partial_attempt" in item["flags"] for item in result["transitions"]))

    def test_accumulated_rotation_detects_opposite_full_turns(self):
        yaw = lambda t: np.interp(t, [0, 1, 5, 6, 10, 12], [0, 0, -360, -360, 0, 0])
        trial = make_trial("turn_360", yaw=yaw)
        result = extract(trial)
        self.assertEqual([item["direction"] for item in result["turns"]], ["right", "left"])
        self.assertTrue(all(item["complete"] for item in result["turns"]))
        self.assertLess(result["turns"][0]["end"], result["turns"][1]["start"])

    def test_partial_and_slow_turns_are_not_dropped(self):
        partial = extract(make_trial("turn_360", yaw=lambda t: np.interp(t, [0, 1, 5, 12], [0, 0, 150, 150])))
        self.assertFalse(partial["turns"][0]["complete"])
        slow = make_trial("turn_360", duration=19, yaw=lambda t: np.interp(t, [0, 2, 17, 19], [0, 0, -360, -360]))
        turns = heading_turns(slow, PARAMETERS)
        self.assertEqual(len(turns), 1)
        self.assertIn("outside_published_10s_duration", turns[0]["flags"])

    def test_turn_hesitation_is_retained_when_merged(self):
        yaw = lambda t: np.interp(t, [0, 1, 4, 4.4, 7.4, 12], [0, 0, -180, -180, -360, -360])
        result = extract(make_trial("turn_360", yaw=yaw))
        self.assertEqual(len(result["turns"]), 1)
        self.assertGreater(abs(result["turns"][0]["angle_deg"]), 300)
        self.assertTrue(result["turns"][0]["hesitations"])

    def test_tug_keeps_phase_order_and_ignores_walking_thigh_swings(self):
        def theta(t):
            posture = np.interp(t, [0, 1, 2, 16, 18, 20], [60, 60, 0, 0, 60, 60])
            return posture + np.where((t > 2) & (t < 15), 7 * (1 + np.sin(2 * np.pi * t)), 0)

        yaw = lambda t: np.interp(t, [0, 8, 10, 15, 16, 20], [0, 0, -180, -180, 0, 0])
        trial = make_trial("tug", duration=20, theta=theta, yaw=yaw)
        t = trial["t"]
        rate = np.where((t > 2) & (t < 16), -80 * np.sin(2 * np.pi * t), 0)
        for sid in ("7450", "7464"):
            gyro = np.zeros((len(t), 3))
            gyro[:, 1] = np.radians(rate)
            trial["sensors"][sid] = dict(values={"Gyroscope": gyro}, attrs={}, valid=np.ones(len(t), bool))
        result = extract(trial)
        self.assertEqual([item["phase"] for item in result["transitions"]], ["rising", "lowering"])
        phases = [row["phase"] for row in phase_intervals(trial, result) if row["lane"] == "task"]
        expected = ["chair_rise", "outward_walk", "180_turn", "return_walk", "chair_turn_and_sit"]
        self.assertEqual([phase for phase in phases if phase in expected], expected)
        self.assertNotIn("partial_attempt", result["quality"])
        turn, lower = result["turns"][-1], result["transitions"][-1]
        self.assertLess(turn["start"], lower["end"])

    def test_shank_detector_produces_contact_candidates_and_complete_cycles(self):
        trial = make_trial("walk")
        t = trial["t"]
        phase = t % 1
        rate = -120 * np.exp(-((phase - 0.5) / 0.1) ** 2) + 30 * np.exp(-((phase - 0.2) / 0.06) ** 2) + 30 * np.exp(-((phase - 0.8) / 0.06) ** 2)
        for sid in ("7450", "7464"):
            gyro = np.zeros((len(t), 3))
            gyro[:, 1] = np.radians(rate)
            trial["sensors"][sid] = dict(values={"Gyroscope": gyro}, attrs={}, valid=np.ones(len(t), bool))
        result = extract(trial, gait_method="shank")
        self.assertTrue(any(item["event"] == "IC" for item in result["events"]))
        self.assertTrue(any(item["event"] == "TC" for item in result["events"]))
        self.assertGreater(sum(item["eligible"] for item in result["cycles"]), 10)
        self.assertEqual(set(result["lanes"]["left_shank"]), {"stance", "swing", "unclassified"})

    def test_default_contacts_use_foot_push_off_and_impact_onset(self):
        trial = foot_contact_trial()
        result = extract(trial)
        self.assertEqual(result["method"], "shank_seeded_foot_gyro_contacts_v1")
        events = [event for event in result["events"] if event["side"] == "left" and 2 < trial["t"][event["index"]] < 3]
        times = {event["event"]: trial["t"][event["index"]] for event in events}
        self.assertAlmostEqual(times["TC"], 2.35, delta=0.02)
        self.assertAlmostEqual(times["IC"], 2.795, delta=0.02)
        contacts = {side: [trial["t"][event["index"]] for event in result["events"] if event["side"] == side and event["event"] == "IC"] for side in ["left", "right"]}
        left = next(time for time in contacts["left"] if 2 < time < 3)
        right = next(time for time in contacts["right"] if 2 < time < 3)
        self.assertAlmostEqual(left - right, 0.46, delta=0.02)
        self.assertTrue(any(cycle["eligible"] for cycle in result["cycles"]))

    def test_missing_foot_does_not_fall_back_to_shank_contacts(self):
        trial = foot_contact_trial()
        del trial["sensors"]["7452"]
        result = extract(trial)
        self.assertIn("missing_right_foot_contact_sensor", result["quality"])
        self.assertFalse(any(event["side"] == "right" and event["event"] == "IC" for event in result["events"]))
        self.assertTrue(any(event["side"] == "left" and event["event"] == "IC" for event in result["events"]))

    def test_foot_contact_detection_does_not_bridge_invalid_samples(self):
        trial = foot_contact_trial()
        trial["sensors"]["7469"]["valid"][400:500] = False
        trial["sensors"]["7469"]["values"]["Gyroscope"][400:500] = np.nan
        result = extract(trial)
        self.assertTrue(np.all(result["lanes"]["left_shank_foot"][400:500] == "unclassified"))
        self.assertFalse(any(cycle["ic"] < 400 and cycle["next_ic"] >= 500 for cycle in result["cycles"]))

    def test_gait_cycles_require_order_and_exclude_turns(self):
        trial = make_trial("walk")
        contacts = {"left": [dict(tc=80, mid=100, ic=120), dict(tc=200, mid=220, ic=240), dict(tc=320, mid=340, ic=360)]}
        task = np.full(len(trial["t"]), "straight_walking", dtype="U32")
        task[280:300] = "180_turn"
        labels, events, cycles = gait_labels(trial, contacts, task, PARAMETERS)
        self.assertEqual([item["eligible"] for item in cycles], [True, False])
        self.assertTrue(all(item["ic"] < item["tc"] < item["next_ic"] for item in cycles))
        self.assertEqual(labels["left"][150], "stance")
        self.assertEqual(labels["left"][210], "swing")
        self.assertEqual(labels["left"][300], "unclassified")

    def test_unknown_eye_condition_is_not_inferred(self):
        result = extract(make_trial("sway"))
        self.assertEqual(set(result["lanes"]["task"]), {"standing_condition_unknown"})
        self.assertIn("unknown_eye_condition", result["quality"])

    def test_invalid_samples_and_time_gaps_are_not_bridged(self):
        trial = make_trial("sway", condition="eyes_closed")
        trial["valid"][300:400] = False
        trial["t"][700:] += 2
        trial["video_t"][700:] += 2
        result = extract(trial)
        self.assertTrue(np.all(result["lanes"]["task"][300:400] == "unclassified"))
        intervals = phase_intervals(trial, result)
        before = next(row for row in intervals if row["end_index"] == 700)
        self.assertAlmostEqual(before["end_s"], 700 / 128)
        self.assertFalse(any(row["start_s"] < 700 / 128 and row["end_s"] > 700 / 128 for row in intervals))

    def test_clock_outputs_preserve_nonzero_clean_time_and_video_time(self):
        trial = make_trial("sway", condition="eyes_open")
        trial["t"] += 0.75
        trial["attrs"].update(imu_rate=1.001, cut_elapsed_s=3.0)
        trial["video_t"] = 1.001 * (trial["t"] + 3) + 0.25
        result = extract(trial)
        row = phase_intervals(trial, result)[0]
        self.assertAlmostEqual(row["start_s"], 0.75)
        self.assertAlmostEqual(row["video_start_s"], 1.001 * 3.75 + 0.25)
        self.assertAlmostEqual(event_rows(trial, result)[-1]["time_s"], trial["t"][-1] + 1 / 128)

    def test_frame_labels_do_not_extend_over_a_native_gap(self):
        trial = make_trial("sway", condition="eyes_open")
        trial["t"][700:] += 2
        query = np.array([1.0, 5.0, 6.0, 8.0])
        trial["attrs"]["cut_elapsed_s"] = 3.0
        trial["frames"] = dict(imu_query_u=query + 3, timestamps=query + 3.25, frame_index=np.arange(4), valid=np.ones(4, bool))
        result = extract(trial)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "phases.h5"
            write_samples(path, trial, result)
            with h5py.File(path) as handle:
                self.assertEqual(handle["Frames/labels/task"][2], b"unclassified")
                self.assertEqual(handle["Frames/labels/task"][3], b"standing_eyes_open")

    def test_missing_aligned_subject_is_logged_without_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status = main(["--preprocessed", str(root / "preprocessed"), "--subjects", "002", "--output", str(root / "output")])
            manifest = json.loads(next((root / "output").rglob("run.json")).read_text())
            self.assertEqual(status, 0)
            self.assertEqual(manifest["subjects_without_results"][0]["status"], "skipped_no_input")

    def test_subject_outputs_preserve_inputs_and_previous_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "Sub001" / "imu" / "alignedData" / "run_20260101" / "trial" / "imu_aligned.h5"
            path.parent.mkdir(parents=True)
            t = np.arange(128) / 128
            with h5py.File(path, "w") as handle:
                handle.attrs.update(imu_source=str(root / "sway.h5"), cut_elapsed_s=3.0, shared_camera_timeline=True, alignment_metadata=json.dumps(dict(subject="Sub001", task="sway", condition="eyes_open")))
                for key, values in dict(Time=(t * 1e6).astype(int), u=t + 3, timestamps=t + 3.5, source_sample_index=np.arange(128)).items():
                    handle.create_dataset(f"Native/{key}", data=values)
                for name, values in dict(Gyroscope=np.zeros((128, 3)), Accelerometer=np.tile([0, 0, 9.80665], (128, 1)), Angles=np.zeros((128, 4))).items():
                    handle.create_dataset(f"Native/Sensors/6360/{name}", data=values)
            arguments = ["--preprocessed", str(root), "--subjects", "001", "002", "--subject-output", "--tasks", "sway"]
            self.assertEqual(main(arguments), 0)
            self.assertEqual(main(arguments), 0)
            outputs = sorted((root / "Sub001" / "imu" / "alignedData" / "phase_extracted").glob("run_*"))
            self.assertEqual(len(outputs), 2)
            for output in outputs:
                manifest = json.loads((output / "run.json").read_text())
                self.assertEqual(manifest["trials"][0]["output"], str(output / "sway"))
                self.assertTrue((output / "sway" / "phases.h5").is_file())
                skipped = output.relative_to(root / "Sub001")
                other = json.loads((root / "Sub002" / skipped / "run.json").read_text())
                self.assertEqual(other["subjects_without_results"][0]["status"], "skipped_no_input")
            self.assertEqual(discover_trials(root / "Sub001"), [path])

    def test_aligned_loader_uses_native_signals_without_clean_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for run in ("run_20260101", "run_20260201"):
                path = root / "Sub001" / "imu" / "alignedData" / run / "trial" / "imu_aligned_estimated.h5"
                path.parent.mkdir(parents=True)
                with h5py.File(path, "w") as handle:
                    handle.attrs.update(imu_source=str(root / "missing_clean.h5"), cut_elapsed_s=3.0, shared_camera_timeline=True, alignment_metadata=json.dumps(dict(subject="Sub001", task="sway", condition="eyes_closed", independently_validated=False)))
                    t = np.arange(128) / 128
                    for key, values in dict(Time=(t * 1e6).astype(int), u=t + 3, timestamps=t + 3.5, source_sample_index=np.arange(128)).items():
                        handle.create_dataset(f"Native/{key}", data=values)
                    handle.create_dataset("Native/Sensors/6360/Gyroscope", data=np.zeros((128, 3)))
                paths.append(path)
            self.assertEqual(discover_trials(root / "Sub001"), [paths[-1]])
            trial = read_trial(paths[-1])
            self.assertEqual(len(trial["t"]), 128)
            self.assertAlmostEqual(trial["t"][0], 0)
            self.assertAlmostEqual(trial["video_t"][0], 3.5)
            self.assertIn("clean_source_metadata_unavailable", trial["quality"])
            self.assertIn("alignment_not_independently_validated", trial["quality"])


if __name__ == "__main__":
    unittest.main()
