"""Pinned author-model adapters. Dataset transfers are explicitly recorded adaptations."""

import hashlib
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.signal import find_peaks

if __package__:
    from .algorithms import runs
else:
    from algorithms import runs


TCN_COMMIT = "be900eaa9637c0334a47cd681b6f35cd779047d0"
VOISARD_COMMIT = "4e8790eb6890994b447acd1422583015254446da"
TCN_HASHES = {"saved_model.pb": "a2e2ad161fc805645b8a72f16214d2d2bc6a9ad33133d2ca0a8e6ad1c3334d66", "keras_metadata.pb": "a78303beac64afb8983044d68c3d04d5ea1ef4fa5f11b55ccc9f78613dfb766f", "variables/variables.index": "0a811c9f20e795215b6256c68e6f4eefd67a923542bc9a2e966125dcdb4b277d", "variables/variables.data-00000-of-00001": "8aaa1a8722df6971119031fefb39929428dbe369880e7e7708e4140896021bbd"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def valid_blocks(trial, required, minimum_s=0.75):
    valid = trial["valid"].copy()
    for sid, names in required.items():
        sensor = trial["sensors"][sid]
        valid &= sensor["valid"]
        for name in names:
            valid &= np.isfinite(sensor["values"][name]).all(axis=1)
    gaps = np.flatnonzero(np.diff(trial["t"]) > 1.5 / trial["fs"]) + 1
    edges = [0, *gaps, len(valid)]
    return [(a + lo, a + hi) for a, b in zip(edges[:-1], edges[1:]) for lo, hi in runs(valid[a:b]) if hi - lo >= max(32, minimum_s * trial["fs"])]


def resample_block(t, values, fs):
    # Never extrapolate a last sample, interpolate missing samples, or reset the clean clock.
    grid = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * fs)) + 1) / fs
    return grid, np.column_stack([np.interp(grid, t, column) for column in values.T])


def input_frame(config, method, sid):
    item = (config or {}).get(method, {}).get(sid, {})
    matrix = np.asarray(item.get("matrix", np.eye(3)), float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(matrix), 1, atol=1e-6):
        raise ValueError("Input frame must be a finite proper 3D rotation applied to both acceleration and gyroscope")
    verified = item.get("verified") is True and bool(item.get("evidence"))
    return matrix, dict(matrix=matrix.tolist(), verified=verified, evidence=item.get("evidence", "unverified_identity_transfer"))


def empty_result(trial, method, parameters):
    return dict(method=method, parameters=parameters, gait_method=method, lanes={"task": np.full(len(trial["t"]), "unclassified", dtype="U32")}, events=[], cycles=[], turns=[], transitions=[], quality=list(trial["quality"]), processed={}, block_failures=[], model_outputs=[])


def contact_phases(trial, result, side, events, start, end, initial="IC", terminal="TC"):
    """Keep all predicted contacts; derive phases only from unambiguous ordered cycles."""
    lane = result["lanes"].setdefault(side, np.full(len(trial["t"]), "unclassified", dtype="U32"))
    ics = sorted(event["time_s"] for event in events if event["event"] == initial)
    tcs = sorted(event["time_s"] for event in events if event["event"] == terminal)
    for a, c in zip(ics[:-1], ics[1:]):
        middle = [time for time in tcs if a < time < c]
        if len(middle) != 1:
            result["quality"].append(f"{side}:unordered_or_missing_contacts")
            continue
        b = middle[0]
        indices = np.searchsorted(trial["t"], [a, b, c])
        flags = [] if 0.35 <= c - a <= 4.0 else ["stride_duration_outside_configured_range"]
        cycle = dict(side=side, ic=int(indices[0]), tc=int(indices[1]), next_ic=int(indices[2]), eligible=not flags, straight_gait_eligible=False, eligibility_scope="ordered_contacts_only_turns_not_assessed", flags=flags, ic_s=a, tc_s=b, next_ic_s=c, stance_s=b - a, swing_s=c - b)
        result["cycles"].append(cycle)
        if not flags:
            native = trial["t"][start:end]
            lane[start:end][(native >= a) & (native < b)] = "stance" if initial == "IC" else "hs_to_to"
            lane[start:end][(native >= b) & (native < c)] = "swing" if initial == "IC" else "to_to_hs"


class RomijndersTCN:
    def __init__(self, model_path):
        path = Path(model_path)
        hashes = {name: sha256(path / name) for name in TCN_HASHES}
        if hashes != TCN_HASHES:
            raise ValueError("The model does not match the pinned Romijnders author SavedModel")
        import tensorflow as tf

        self.tf = tf
        self.model = tf.saved_model.load(str(path)).signatures["serving_default"]
        self.provenance = dict(author_commit=TCN_COMMIT, model_sha256=hashes, tensorflow=tf.__version__, source="https://github.com/rmndrs89/my-gait-events-tcn", fidelity="author_saved_model_with_dataset_adaptations")

    def predict(self, values):
        output = self.model(inputs=self.tf.convert_to_tensor(values[None], dtype=self.tf.float32))
        return np.column_stack([output[key].numpy()[0, :, 0] for key in ("initial_contact", "final_contact")])


def romijnders(trial, predictor, frames=None):
    parameters = dict(fs_hz=200, peak_height=0.4, peak_distance_s=0.25, min_channel_std=1e-8, minimum_block_s=0.75, min_stride_s=0.35, max_stride_s=4.0)
    result = empty_result(trial, "romijnders_2022_tcn", parameters)
    result["provenance"] = predictor.provenance | dict(preprocessing="Declared input rotation, linear interpolation at 200 Hz within valid blocks; channel z-score ddof=0 per block; no IMU filter; full-sequence inference", channel_order=["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"], input_units=["m/s^2", "rad/s"], input_frames={}, adaptations=["Author plot_utils shows channel 0 vertical acceleration and channel 5 mediolateral angular velocity; cleaned X forward/Y left/Z up cannot be assumed equivalent", "Author loader preserves TSV order; six-channel grouping supported by author dataset, precise frame transfer requires evidence", "128 Hz to 200 Hz interpolation without extrapolation", "Normalize/infer independently per valid block instead of cropped straight 5 m trial", "FC renamed TC; phases derived locally; no walking-bout or turn prediction", "Do not infer across gaps; no claim of 5 ms measurement resolution from upsampling"])
    for side, sid in (("left", "7450"), ("right", "7464")):
        matrix, frame = input_frame(frames, result["method"], sid)
        result["provenance"]["input_frames"][side] = frame
        if not frame["verified"]:
            result["quality"].append(f"{side}:input_frame_unverified")
        result["processed"][side] = np.zeros(len(trial["t"]), bool)
        result["lanes"][side] = np.full(len(trial["t"]), "unclassified", dtype="U32")
        if sid not in trial["sensors"]:
            result["block_failures"].append(dict(side=side, reason=f"missing_sensor:{sid}"))
            continue
        values = trial["sensors"][sid]["values"]
        if not all(name in values for name in ("Accelerometer", "Gyroscope")):
            result["block_failures"].append(dict(side=side, reason="missing_accelerometer_or_gyroscope"))
            continue
        for start, end in valid_blocks(trial, {sid: ["Accelerometer", "Gyroscope"]}):
            data = np.column_stack([values["Accelerometer"][start:end] @ matrix.T, values["Gyroscope"][start:end] @ matrix.T])
            grid, data = resample_block(trial["t"][start:end], data, 200)
            deviation = data.std(axis=0)
            if np.any(deviation < parameters["min_channel_std"]):
                result["block_failures"].append(dict(side=side, start=start, end=end, reason="constant_channel_author_exclusion"))
                continue
            probabilities = np.asarray(predictor.predict((data - data.mean(axis=0)) / deviation))
            if probabilities.shape != (len(grid), 2) or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
                raise ValueError("Invalid IC/FC probabilities from SavedModel")
            result["processed"][side][start:end] = True
            events = []
            for channel, event in enumerate(("IC", "TC")):
                peaks, _ = find_peaks(probabilities[:, channel], height=0.4, distance=50)
                for index in peaks:
                    nearest = start + int(np.argmin(np.abs(trial["t"][start:end] - grid[index])))
                    video = np.interp(grid[index], trial["t"][start:end], trial["video_t"][start:end])
                    events.append(dict(index=nearest, event=event, side=side, flags=["dataset_transfer_unvalidated"], time_s=float(grid[index]), video_time_s=float(video) if np.isfinite(video) else None))
            result["events"].extend(events)
            contact_phases(trial, result, side, events, start, end)
            result["model_outputs"].append(dict(side=side, start=start, end=end, time_s=grid, probabilities=probabilities, mean=data.mean(axis=0), std=deviation))
    result["quality"] = sorted(set(result["quality"]))
    return result


class VoisardMPDTW:
    def __init__(self, source_path):
        path = Path(source_path).resolve()
        commit = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(path), "diff", "HEAD", "--", "package"], text=True)
        if commit != VOISARD_COMMIT or dirty:
            raise ValueError("Voisard source must match the pinned unmodified author checkout")
        sys.path.insert(0, str(path))
        self.dtw = importlib.import_module("package.dtw_detection")
        self.preprocessing = importlib.import_module("package.import_data")
        if Path(self.dtw.__file__).resolve().parent != path / "package":
            raise ValueError("Another module named package shadows the Voisard checkout")
        self.provenance = dict(author_commit=commit, source="https://github.com/CyrilVoisard/ipol_gaitevents", model_stride_sha256=sha256(path / "package/deal_stride.py"), fidelity="later_author_ipol_implementation_with_dataset_adaptations")

    def detect(self, left, right):
        import pandas as pd

        frames = []
        for values in (right, left):
            frame = pd.DataFrame(values, columns=["Acc_X", "Acc_Y", "Acc_Z", "Gyr_X", "Gyr_Y", "Gyr_Z"])
            # A constant baseline cancels under the author's jerk difference operator.
            for axis in "XYZ":
                frame[f"FreeAcc_{axis}"] = frame[f"Acc_{axis}"] - frame[f"Acc_{axis}"].iloc[:200].mean()
            for name in ("Acc", "FreeAcc", "Gyr"):
                frame = self.preprocessing.filter_sig(frame, name, 8, 14, 100)
            frames.append(frame)
        with tempfile.TemporaryDirectory(prefix="voisard-") as directory:
            return self.dtw.steps_detection_full(*frames, 100, output=directory).to_dict("records")


def voisard(trial, detector, frames=None):
    result = empty_result(trial, "voisard_2024_author_ipol", dict(fs_hz=100, lowpass_hz=14, lowpass_order=8, minimum_block_s=4, min_stride_s=0.35, max_stride_s=4.0))
    result["provenance"] = detector.provenance | dict(preprocessing="Declared input rotation; resample valid bilateral blocks to 100 Hz; author 8th-order 14 Hz filtfilt; author jerk and MP-DTW", input_frames={}, adaptations=["Later IPOL code uses STUMPY and revised autocorrelation rules; not frozen 2024 experiment code", "Corrected dataset axes used by default; sagittal Y polarity requires mounting review", "Keep HS/TO and hs_to_to/to_to_hs labels distinct from IC/TC", "Only complete bilateral valid blocks; no gap interpolation; local cycle duration checks", "Author first-2-second constant acceleration baseline is used without claiming standing; constant cancels in jerk differences"])
    required = {sid: ["Accelerometer", "Gyroscope"] for sid in ("7469", "7452")}
    matrices = {}
    for side, sid in (("left", "7469"), ("right", "7452")):
        matrices[sid], frame = input_frame(frames, result["method"], sid)
        result["provenance"]["input_frames"][side] = frame
        if not frame["verified"]:
            result["quality"].append(f"{side}:input_frame_unverified")
        result["processed"][side] = np.zeros(len(trial["t"]), bool)
        result["lanes"][side] = np.full(len(trial["t"]), "unclassified", dtype="U32")
    for start, end in valid_blocks(trial, required, minimum_s=4):
        arrays = []
        for sid in required:
            values = trial["sensors"][sid]["values"]
            grid, data = resample_block(trial["t"][start:end], np.column_stack([values[name][start:end] @ matrices[sid].T for name in required[sid]]), 100)
            arrays.append(data)
        try:
            steps = detector.detect(*arrays)
        except (ValueError, IndexError, FloatingPointError) as error:
            result["block_failures"].append(dict(start=start, end=end, reason=str(error)))
            continue
        for side, foot in (("left", 0), ("right", 1)):
            result["processed"][side][start:end] = True
            events, seen = [], set()
            for step in steps:
                if int(step["Foot"]) != foot:
                    continue
                for event in ("HS", "TO"):
                    index = int(step[event])
                    if not 0 <= index < len(grid) or (event, index) in seen:
                        continue
                    seen.add((event, index))
                    nearest = start + int(np.argmin(np.abs(trial["t"][start:end] - grid[index])))
                    video = np.interp(grid[index], trial["t"][start:end], trial["video_t"][start:end])
                    events.append(dict(index=nearest, event=event, side=side, flags=["HS_TO_not_equated_to_IC_TC"], time_s=float(grid[index]), video_time_s=float(video) if np.isfinite(video) else None))
            result["events"].extend(events)
            contact_phases(trial, result, side, events, start, end, "HS", "TO")
    return result
