"""Behavioral checks for independent references, common denominators and author adapters."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

if __package__:
    from .annotations import FIELDS, load_annotations, validate_plan, write_templates
    from .compare import contracts, dump, main, normalise_output
    from .data import write_csv
    from .evaluation import event_metrics, match_events, output_disagreement, participant_metrics, phase_metrics
    from .extract_phases import event_rows, write_trial
    from .published import RomijndersTCN, contact_phases, empty_result, input_frame, resample_block, romijnders, sha256
    from .rashid import extract_rashid
    from .test_movement_phase import make_trial
else:
    from annotations import FIELDS, load_annotations, validate_plan, write_templates
    from compare import contracts, dump, main, normalise_output
    from data import write_csv
    from evaluation import event_metrics, match_events, output_disagreement, participant_metrics, phase_metrics
    from extract_phases import event_rows, write_trial
    from published import RomijndersTCN, contact_phases, empty_result, input_frame, resample_block, romijnders, sha256
    from rashid import extract_rashid
    from test_movement_phase import make_trial


def plan_fixture():
    entry = dict(trial_id="trial", subject="Sub001", split="development", task="walk", start_s=0, end_s=10, video_start_s=3, video_end_s=13)
    return dict(participants={"Sub001": "development"}, trials=[entry])


def review_fixture():
    return dict(review_id="review", trial_id="trial", lane="left", start_s=3, end_s=13, clock="video", reviewer="rater_a", events_complete="yes", phases_complete="no", event_types="IC;TC", phase_types="", video_path="independent.mp4", pairing_verified="yes", alignment_verified="yes", alignment_uncertainty_s=0.02, notes="synthetic fixture, not a real reference")


def shank_trial():
    trial = make_trial("walk", duration=8)
    t = trial["t"]
    for sid in ("7450", "7464"):
        acc = np.column_stack([np.sin(t * frequency) for frequency in (7, 8, 9)])
        gyro = np.column_stack([np.cos(t * frequency) for frequency in (6, 5, 4)])
        trial["sensors"][sid] = dict(values={"Accelerometer": acc, "Gyroscope": gyro}, valid=np.ones(len(t), bool), attrs={})
    return trial


class PredictableModel:
    provenance = dict(fidelity="test_double_only")

    def __init__(self):
        self.inputs = []

    def predict(self, values):
        self.inputs.append(values.copy())
        output = np.zeros((len(values), 2))
        output[50::200, 0] = 0.8
        output[150::200, 1] = 0.8
        return output


class ComparisonTests(unittest.TestCase):
    def test_one_to_one_matching_maximizes_cardinality(self):
        self.assertEqual(len(match_events([0, 0.1], [0.09, 0.19], 0.11)), 2)
        score = event_metrics([1], [0.99, 1.01, 5], 0.05)
        self.assertEqual((score["tp"], score["fp"], score["fn"]), (1, 2, 0))

    def test_tolerance_is_absolute_on_both_sides(self):
        score = event_metrics([1, 5], [0, 6], 0.1)
        self.assertEqual((score["tp"], score["fp"], score["fn"]), (0, 2, 2))
        self.assertIsNone(event_metrics([], [], 0.1)["f1"])

    def test_phase_iou_and_signed_duration_error(self):
        score = phase_metrics([(1, 3)], [(1.1, 3.2)], 0, 5)
        self.assertAlmostEqual(score["iou"], 1.9 / 2.2)
        self.assertAlmostEqual(score["duration"]["bias_s"], 0.1)
        self.assertAlmostEqual(score["onset"]["bias_s"], 0.1)
        self.assertAlmostEqual(score["offset"]["bias_s"], 0.2)

    def test_review_edges_censor_durations_but_not_iou(self):
        score = phase_metrics([(1, 4)], [(0, 5)], 1, 4)
        self.assertEqual(score["iou"], 1)
        self.assertEqual(score["duration"]["n"], 0)
        self.assertEqual(score["censored_reference"], 1)

    def test_missing_predictions_remain_false_negatives(self):
        score = event_metrics([2, 3, 4], [], 0.1)
        self.assertEqual(score["fn"], 3)
        self.assertEqual(score["recall"], 0)
        self.assertEqual(phase_metrics([(1, 3)], [], 0, 5)["iou"], 0)

    def test_disagreement_has_no_accuracy_fields(self):
        first = dict(event_types=["IC"], phase_types=["stance"], events=[dict(event="IC", time_s=1)], phases=[dict(phase="stance", start_s=1, end_s=2)])
        second = first | dict(events=[dict(event="IC", time_s=1.05)])
        report = output_disagreement(first, second, 0, 3, 0.1)
        self.assertAlmostEqual(report["events"][0]["mean_absolute_difference_s"], 0.05)
        self.assertFalse(any(key in json.dumps(report) for key in ('"precision"', '"recall"', '"f1"')))

    def test_split_leakage_rejected(self):
        plan = plan_fixture()
        plan["trials"].append(plan["trials"][0] | dict(trial_id="second", split="test"))
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_plan(plan)

    def test_templates_remain_blank_and_cannot_overwrite_work(self):
        with tempfile.TemporaryDirectory() as directory:
            write_templates(directory)
            self.assertEqual(load_annotations(directory, plan_fixture()), [])
            for name in FIELDS:
                self.assertEqual(len((Path(directory) / name).read_text().splitlines()), 1)
            with self.assertRaises(FileExistsError):
                write_templates(directory)

    def test_reference_scoring_requires_verified_pairing(self):
        with tempfile.TemporaryDirectory() as directory:
            write_templates(directory)
            review = review_fixture() | dict(pairing_verified="")
            write_csv(Path(directory) / "reviewed_intervals.csv", [review], FIELDS["reviewed_intervals.csv"])
            with self.assertRaisesRegex(ValueError, "verified"):
                load_annotations(directory, plan_fixture())

    def test_review_complete_empty_reference_is_explicit_negative(self):
        with tempfile.TemporaryDirectory() as directory:
            write_templates(directory)
            write_csv(Path(directory) / "reviewed_intervals.csv", [review_fixture()], FIELDS["reviewed_intervals.csv"])
            reviews = load_annotations(directory, plan_fixture())
            self.assertEqual(reviews[0]["events"], [])
            self.assertEqual(reviews[0]["event_types"], ["IC", "TC"])

    def test_overlapping_reviews_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            write_templates(directory)
            rows = [review_fixture(), review_fixture() | dict(review_id="duplicate")]
            write_csv(Path(directory) / "reviewed_intervals.csv", rows, FIELDS["reviewed_intervals.csv"])
            with self.assertRaisesRegex(ValueError, "overlap"):
                load_annotations(directory, plan_fixture())

    def test_uncertain_reference_is_not_silently_omitted(self):
        with tempfile.TemporaryDirectory() as directory:
            write_templates(directory)
            write_csv(Path(directory) / "reviewed_intervals.csv", [review_fixture()], FIELDS["reviewed_intervals.csv"])
            item = dict(review_id="review", event="IC", time_s=4, uncertainty_s=0.2, status="occluded", rater="a", notes="")
            write_csv(Path(directory) / "reference_events.csv", [item], FIELDS["reference_events.csv"])
            with self.assertRaisesRegex(ValueError, "occluded"):
                load_annotations(directory, plan_fixture())

    def test_resampling_does_not_reset_clock_or_extrapolate(self):
        t = 9.3 + np.arange(128) / 128
        grid, values = resample_block(t, np.column_stack([t, 2 * t]), 200)
        self.assertEqual(grid[0], 9.3)
        self.assertLessEqual(grid[-1], t[-1])
        np.testing.assert_allclose(values[:, 0], grid)

    def test_tcn_normalizes_each_side_and_preserves_gaps(self):
        trial, model = shank_trial(), PredictableModel()
        trial["t"] += 2.5
        trial["video_t"] += 2.5
        trial["t"][512:] += 3
        trial["video_t"][512:] += 3
        trial["sensors"]["7450"]["valid"][256:320] = False
        result = romijnders(trial, model)
        self.assertEqual(len(model.inputs), 5)
        for values in model.inputs:
            np.testing.assert_allclose(values.mean(axis=0), 0, atol=1e-12)
            np.testing.assert_allclose(values.std(axis=0), 1, atol=1e-12)
        self.assertFalse(result["processed"]["left"][256:320].any())
        self.assertTrue(result["processed"]["right"][256:320].all())
        for cycle in result["cycles"]:
            self.assertFalse(cycle["ic"] < 512 <= cycle["next_ic"])
        first = event_rows(trial, result)[0]
        self.assertAlmostEqual(first["time_s"], 2.75)
        self.assertAlmostEqual(first["video_time_s"], 6.0)

    def test_constant_shank_is_excluded_without_hiding_other_side(self):
        trial = shank_trial()
        trial["sensors"]["7450"]["values"]["Accelerometer"][:] = 0
        result = romijnders(trial, PredictableModel())
        self.assertFalse(result["processed"]["left"].any())
        self.assertTrue(result["processed"]["right"].all())
        self.assertTrue(result["block_failures"])

    def test_wrong_model_is_rejected_before_tensorflow_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "saved_model.pb").write_bytes(b"wrong model")
            with self.assertRaises((ValueError, FileNotFoundError)):
                RomijndersTCN(root)

    def test_input_frames_require_proper_rotation_and_evidence(self):
        config = {"tcn": {"7450": dict(matrix=[[0, 0, 1], [1, 0, 0], [0, 1, 0]], verified=True, evidence="synthetic fixture")}}
        matrix, info = input_frame(config, "tcn", "7450")
        np.testing.assert_allclose(matrix @ [1, 2, 3], [3, 1, 2])
        self.assertTrue(info["verified"])
        self.assertFalse(input_frame(None, "tcn", "7450")[1]["verified"])
        config["tcn"]["7450"]["matrix"] = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]
        with self.assertRaisesRegex(ValueError, "proper"):
            input_frame(config, "tcn", "7450")

    def test_unverified_frames_block_reference_scoring_and_preserve_outputs(self):
        trial = shank_trial()
        result = romijnders(trial, PredictableModel())
        lanes = normalise_output(trial, result, result["method"])
        self.assertEqual(lanes["left"]["scoring_blocker"], "input_frame_unverified")
        self.assertTrue(lanes["left"]["events"])
        self.assertTrue(lanes["left"]["processed"])
        self.assertFalse(any(cycle["straight_gait_eligible"] for cycle in result["cycles"]))

    def test_off_grid_model_event_keeps_its_own_time(self):
        class OffGrid(PredictableModel):
            def predict(self, values):
                return np.roll(super().predict(values), 1, axis=0)

        trial = shank_trial()
        result = romijnders(trial, OffGrid())
        first = event_rows(trial, result)[0]
        self.assertAlmostEqual(first["time_s"], 0.255)
        self.assertIsNone(first["source_sample_index"])
        self.assertAlmostEqual(first["video_time_s"], 3.505)
        with tempfile.TemporaryDirectory() as directory:
            write_trial(Path(directory) / "method", trial, result)
            metadata = json.loads((Path(directory) / "method/metadata.json").read_text())
            self.assertAlmostEqual(metadata["cycles"][0]["ic_s"], 0.255)

    def test_extra_contact_does_not_create_fake_phase(self):
        trial = make_trial("walk", duration=5)
        result = empty_result(trial, "test", {})
        events = [dict(event=name, time_s=t) for name, t in [("IC", 1), ("TC", 1.2), ("TC", 1.5), ("IC", 2)]]
        contact_phases(trial, result, "left", events, 0, len(trial["t"]))
        self.assertEqual(result["cycles"], [])
        self.assertTrue(np.all(result["lanes"]["left"] == "unclassified"))

    def test_hs_to_are_not_silently_scored_as_ic_tc(self):
        contract = contracts("voisard_2024_author_ipol", "walk")["left"]
        self.assertEqual(contract["event_types"], ["HS", "TO"])
        self.assertNotIn("stance", contract["phase_types"])

    def test_rashid_preserves_invalid_samples_and_rest(self):
        trial = make_trial("tug", duration=12)
        trial["valid"][640:700] = False
        result = extract_rashid(trial)
        self.assertTrue(np.all(result["lanes"]["task"][640:700] == "unclassified"))
        self.assertNotIn("outward_walk", result["lanes"]["task"])
        self.assertEqual(result["provenance"]["fidelity"], "paper_based_adaptation_no_author_code_or_classifiers")

    def test_participant_aggregation_does_not_mix_people(self):
        base = dict(subject="Sub001", split="development", method="method", lane="left", label="IC", status="scored")
        rows = [base | event_metrics([1], [1.05], 0.1), base | event_metrics([2], [], 0.1)]
        rows.append(base | dict(subject="Sub002") | event_metrics([1], [1], 0.1))
        results = participant_metrics(rows, "event")
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["recall"], 0.5)
        self.assertEqual(results[1]["recall"], 1)

    def test_evaluator_keeps_failed_methods_and_never_scores_blank_templates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dump(root / "plan.json", plan_fixture())
            row = dict(trial_id="trial", subject="Sub001", split="development", task="walk", method="romijnders_2022_tcn", status="failed", runtime_s=0, error="model missing")
            dump(root / "run.json", dict(plan_sha256=sha256(root / "plan.json"), split="development", trials=[row], model_setup={}))
            write_templates(root)
            main(["evaluate", "--run", str(root), "--annotations", str(root), "--output", str(root / "blank.json")])
            report = json.loads((root / "blank.json").read_text())
            self.assertNotIn("event_metrics", report)
            self.assertEqual(report["coverage"][0]["processed_fraction"], 0)
            write_csv(root / "reviewed_intervals.csv", [review_fixture()], FIELDS["reviewed_intervals.csv"])
            item = dict(review_id="review", event="IC", time_s=4, uncertainty_s=0.02, status="confirmed", rater="a", notes="synthetic")
            write_csv(root / "reference_events.csv", [item], FIELDS["reference_events.csv"])
            main(["evaluate", "--run", str(root), "--annotations", str(root), "--event-tolerance-s", "0.1", "--output", str(root / "scored.json")])
            report = json.loads((root / "scored.json").read_text())
            self.assertEqual(report["event_metrics"][0]["fn"], 1)
            self.assertEqual(report["coverage"][0]["reviewed_s"], 10)


if __name__ == "__main__":
    unittest.main()
