"""Read paired walks and substitute just the stationary runs in the study extractor."""

import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

from kinematics import WIDTH, observations

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "sensor_reconstruction/track_fusion/experiments/reconstruction/study"
sys.path[:0] = [str(ROOT), str(STUDY)]

# The study loads the repository's feature extractor and its absolute imports.
import followup as study
import imu_feature_math as imu
from sensor_reconstruction import compare_pilot

PARAM = imu.SPATIAL_PARAMETERS
SIGNALS = ["Gyroscope", "Accelerometer", "Orientation"]


@dataclass
class FootClip:
    subject: str
    side: str
    trial: dict
    phase: dict
    norms: np.ndarray
    x: np.ndarray
    target: np.ndarray
    current: np.ndarray
    worn: np.ndarray
    baseline: np.ndarray


def long_runs(mask, t, fs):
    minimum = max(2, round(PARAM["stationary_min_s"] * fs))
    return [(a, b) for a, b in imu.segments(mask, t) if b - a >= minimum]


def clean(clip, mask):
    out = np.zeros(len(mask), dtype=bool)
    for a, b in long_runs(mask, clip.trial["t"], clip.trial["fs"]):
        out[a:b] = True
    return out


def threshold(clip, gyro, acc):
    speed, deviation = clip.norms.T
    return clean(clip, (speed <= gyro) & (deviation <= acc))


def straight_strides(clip, mask=None):
    """One fully valid foot per trial. Only replace stationary_runs for this call."""
    if mask is None:
        strides, _ = imu.foot_strides(clip.trial, clip.phase)
    else:
        runs = long_runs(mask, clip.trial["t"], clip.trial["fs"])
        # Process-local and single-threaded. The original gyro still chooses
        # the minimum-speed anchor inside each proposed stationary interval.
        with patch.object(imu, "stationary_runs", return_value=runs) as substitute:
            strides, _ = imu.foot_strides(clip.trial, clip.phase)
            substitute.assert_called_once()
    return np.array(
        [[s["length_m"], s["speed_m_s"]] for s in strides if s["straight"]]
    ).reshape(-1, 2)


def saved_strides(frame, method, side):
    values = []
    for feature in ("stride_length", "gait_speed"):
        take = (
            (frame.method == method)
            & (frame.side == side)
            & (frame.feature == feature)
            & (frame.measure == "mean")
        )
        values.append(frame.loc[take, "value"].item())
    return np.array(values, float)


def average(strides):
    return strides.mean(axis=0) if len(strides) else np.full(2, np.nan)


def load_walk(row):
    real, body, routed = study.unpack(row)
    t = routed["video_t"]
    for trial in (real, body):
        np.testing.assert_allclose(t, trial["video_t"], rtol=0, atol=1e-7)
    routed["sensors"] = {
        s: sensor | {"attrs": sensor["attrs"] | study.m.virtual_mount(s)}
        for s, sensor in routed["sensors"].items()
    }
    phase = {"lanes": {"task": compare_pilot.extract(routed)["lanes"]["task"]}}
    frame, _ = study.m.p.read(study.m.OUT / "clips" / (row["clip_id"] + ".pkl"))
    _, kin = study.m.fusion.body(row)
    if t[0] < kin["times"][0] - 1e-6 or t[-1] > kin["times"][-1] + 1e-6:
        raise ValueError("Missing kinematic coverage")
    joints = study.m.p.interp(t[::4], kin["times"], kin["joints"][:, :12])
    fs = routed["fs"]
    if abs(fs - 128) > 1 or len(joints) < WIDTH:
        raise ValueError("Unexpected sample rate or window length")
    clips = []
    for side, sid in imu.FOOT_SENSORS.items():
        if any(
            imu.usable_segments(trial, [sid], SIGNALS) != [(0, len(t))]
            for trial in (real, routed)
        ):
            continue
        sensor = routed["sensors"][sid]
        vals = sensor["values"]
        for name in SIGNALS:
            np.testing.assert_array_equal(
                vals[name], body["sensors"][sid]["values"][name]
            )
        speed = np.degrees(
            np.linalg.norm(imu.lowpass(vals["Gyroscope"], fs, 10), axis=1)
        )
        acc = imu.lowpass(vals["Accelerometer"], fs, 20)
        deviation = np.abs(np.linalg.norm(acc, axis=1) - imu.GRAVITY)
        norms = np.column_stack([speed, deviation])
        x = observations(t[::4], joints, side == "right", norms[::4])
        small = {
            "t": routed["t"],
            "fs": fs,
            "valid": routed["valid"],
            "sensors": {sid: {"valid": sensor["valid"], "values": vals}},
        }
        clip = FootClip(
            row["subject"],
            side,
            small,
            phase,
            norms,
            x,
            imu.foot_stationary_mask(real, sid, PARAM),
            imu.foot_stationary_mask(routed, sid, PARAM),
            saved_strides(frame, "worn", side),
            saved_strides(frame, "routed", side),
        )
        np.testing.assert_array_equal(
            clip.current,
            threshold(
                clip, PARAM["stationary_gyro_deg_s"], PARAM["stationary_acc_tolerance"]
            ),
        )
        # Check both the unmodified extractor and the mask injection against the archive.
        original = straight_strides(clip)
        np.testing.assert_allclose(average(original), clip.baseline, atol=1e-8)
        np.testing.assert_array_equal(original, straight_strides(clip, clip.current))
        clips.append(clip)
    return clips
