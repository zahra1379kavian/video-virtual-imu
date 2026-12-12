#!/usr/bin/env python3
"""IMU raw-signal preprocessing: PREPROCESSING_README.md Section 2, Steps 3-7.

Run it after organize_imu.py (Section 2, Step 1):

    python3 preprocessing/preprocess_imu.py                   # every subject with rawData/
    python3 preprocessing/preprocess_imu.py --subjects 003 005
    python3 preprocessing/preprocess_imu.py --subjects 003 --tasks sit_to_stand tug

Input  : <preprocessed>/SubXXX/imu/rawData/<stamp>_<task>.h5   read only, never modified
         <preprocessed>/SubXXX/imu/<task>.csv                   only for condition / status labels
Output : <preprocessed>/SubXXX/imu/cleanData/
             <stamp>_<task>.h5      one file per trial (same name as the raw file)
             trial_log.csv          one row per trial: what was done, what was flagged
             sensor_log.csv         one row per trial x sensor: the numbers behind Step 5
         <preprocessed>/imu_all_subjects/clean_trial_log.csv, clean_sensor_log.csv (everyone)

What is done to each trial (the step numbers are the README's):

  3  Time axis from the `Time` array, not row/128:  t = (Time - Time[0]) / 1e6.
  4  The first CUT_S = 3 s (the vendor's start delay: sway is recorded 33 s for a 30 s
     task, the walk 363 s for 360 s) is cut. The raw quiet piece is kept in the output
     under quiet/ so nothing is lost.
  5  Per sensor, from the stillest 1 s inside the quiet piece:
       5.1 gyroscope bias = mean gyro, subtracted from the whole trial
       5.2 gravity direction = mean accelerometer, normalised  -> the body "up" axis
       5.3 body frame: Z = up, X = forward, Y = left. "Forward" is the sensor's nominal
           anterior axis (MOUNTING table, checked against the data of all 42 walks and
           the sit-to-stand lean) projected onto the horizontal plane. A sensor strapped
           on upside down (rotated 180 deg about its face normal - the sternum for 10
           subjects, one thigh for 002 and 004, the left hand for 036) is detected from
           gravity and handled. A limb that is horizontal at the start (seated thigh,
           hand on the lap) points forward, so its distal axis is used as forward instead
           of the nominal anterior one (frame_x_from = distal in the logs).
     Corrected = bias removed, then rotated into that body frame. Gravity is NOT removed
     from the accelerometer (that is a metric-level choice; sway does it, see Step 6).
  6  Zero-lag 4th-order Butterworth low-pass (scipy filtfilt), cut-off per signal and
     sensor group from the README's table (CUTOFF_HZ / TASK_OVERRIDE below), the same
     for every subject. The corrected *unfiltered* signals are saved too, so any other
     cut-off can be applied later without redoing Steps 3-5.
  7  Angles from the vendor orientation quaternion, expressed for the body frame:
       pitch = forward lean (+ = forward), roll = side lean (+ = left),
       yaw = heading change (+ = left / counter-clockwise from above), unwrapped,
       zero at the quiet window, and inclination = angle from vertical (frame-free).
     Pitch and roll are relative to the posture in the quiet window. TUG and sit to
     stand usually start SEATED, but not always (Sub003 starts its sit-to-stand
     standing), so the start posture is measured from the thigh sensors against the
     session's standing reference (the stillest sway trial) and written to the logs
     (`quiet_posture`) with the seated-vs-standing offset of every sensor. The
     horizontal axes come from a nominal mounting, so the pitch / roll split is only
     as good as that: sensor_log.csv reports, per session, how far the sit-to-stand
     flexion axis is from body Y (`sts_axis_vs_y_deg`, meaningful for the trunk, head
     and thighs; typically < 10 deg, up to ~40 for a few subjects). Roll and yaw are
     unreliable when the pitch is large (Euler coupling); use the inclination there.

Quality flags (all in the logs, nothing is dropped silently): quiet window not still,
gyro bias taken from the session instead, sensor flipped, body frame poorly conditioned,
start posture not the expected one, trunk far from upright while standing, label in the
file differs from the README sensor table, vendor quaternion disagrees with gravity at
rest, all sensors' Time arrays not identical.

Output file layout (HDF5, one per trial):
    attrs      subject, session, task, condition, status, source_file, cut_s, fs_hz, ...
    Time       (n,)   int64   absolute wall-clock microseconds (unchanged from the raw file)
    t          (n,)   float64 seconds from the cut, i.e. from the task start
    Sensors/<id>/
        Accelerometer  (n,3)  corrected, unfiltered, body frame, m/s^2     [Step 5]
        Gyroscope      (n,3)  corrected, unfiltered, body frame, rad/s     [Step 5]
        Angles         (n,4)  pitch, roll, yaw, inclination (deg), unfiltered [Step 7]
        Orientation    (n,4)  body -> world quaternion (w,x,y,z)           [Step 7]
        Filtered/Accelerometer, Filtered/Gyroscope, Filtered/Angles        [Step 6]
        quiet/Time, quiet/Accelerometer, quiet/Gyroscope, quiet/Orientation   raw first 3 s
        attrs: position, gyro_bias_rad_s, up_sensor_frame, R_body_from_sensor (3x3),
               quiet_start_s, quiet_end_s, quiet_ok, flipped, cut-offs, ...

`load_clean_trial(path)` at the bottom reads one output file back into arrays.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

DEFAULT_DATASET = Path(
    "/mnt/TeamShare/Data_Masterfile/H20-00572_All-Dressed/"
    "Zahra-Thesis-Data/fall_datasets"
)
ALL_DIR_NAME = "imu_all_subjects"
OUT_DIR_NAME = "cleanData"
PIPELINE_VERSION = "1.0"

# h5 file-name token -> short task key (same keys as organize_imu.py).
TASK_FROM_FILE = {
    "MLK_Walk": "walk",
    "TUG": "tug",
    "Sway": "sway",
    "360_Degree_Turn": "turn_360",
    "Sit_to_Stand": "sit_to_stand",
}
# Posture during the start delay. TUG and sit to stand start seated.
STANDING_START = {"walk", "sway", "turn_360"}

# ----------------------------------------------------------------- Step 4 / 5 knobs
CUT_S = 3.0               # vendor start delay, cut from every trial (README Step 4)
QUIET_WIN_S = 1.0         # length of the still window searched inside the first CUT_S
QUIET_STEP_S = 0.125      # search step
QUIET_GYRO_STD_MAX_DEGS = 2.0   # window counts as still if the gyro std norm is below this
QUIET_ACC_STD_MAX = 0.25        # ... and the |acc| std (m/s^2) is below this
FRAME_MIN_ANGLE_DEG = 20.0      # forward axis closer than this to the vertical = poorly conditioned frame
LIMB_HORIZONTAL_MIN_DEG = 45.0  # a limb whose long (distal) axis is at least this far from the vertical is
                                # horizontal and points forward: its distal axis is the forward axis
POSTURE_STANDING_MAX_DEG = 30.0 # thigh within this angle of its standing reference = standing start
POSTURE_SEATED_MIN_DEG = 45.0   # ... beyond this = seated start; in between = unclear
QUAT_GRAVITY_MAX_DEG = 10.0     # vendor quaternion vs gravity at rest, flag above this
TRUNK_POSTURE_MAX_DEG = 15.0    # trunk sensor further than this from its standing reference while the
                                # subject stands (thighs vertical) = leaning / resting against something
NOMINAL_HZ = 128.0
LUMBAR = "6360"
THIGHS = ("6306", "6307")
TRUNK = ("6360", "7490")

# ------------------------------------------------------------------ sensor mounting
# Sensor ID -> body position (README Section 2, Step 2). This table is the authority;
# the label inside the file is recorded and a mismatch is flagged (Sub002's first walk
# has 7449 / 7457 swapped in the file).
POSITION = {
    "6306": "Left Upper Leg", "6307": "Right Upper Leg", "6360": "Lumbar",
    "7445": "Right Hand", "7449": "Left Hand", "7450": "Left Lower Leg",
    "7452": "Right Foot", "7457": "Left Upper Arm", "7461": "Right Upper Arm",
    "7464": "Right Lower Leg", "7467": "Right Wrist", "7468": "Left Wrist",
    "7469": "Left Foot", "7490": "Sternum", "7507": "Forehead",
}

# Nominal mounting, in the sensor's own axes:
#   up       = cohort-mean gravity ("up") direction during quiet STANDING, all subjects,
#              measured from the raw data (used only to detect a flipped sensor and to
#              report how far this trial's mounting is from typical)
#   anterior = the sensor axis that points forward, verified on the initial forward
#              velocity of all 42 walks (median agreement 15-45 deg) and, for the trunk,
#              on the sign of the sit-to-stand forward lean.
#   distal   = the sensor axis that runs down the limb (x on every limb sensor). When
#              that axis is more horizontal than vertical - a thigh or a hand resting on
#              the lap at a seated start - the limb points forward, so this axis defines
#              "forward" instead of the anterior one (logged as frame_x_from). This holds
#              however the strap is rotated around the limb.
# The sensor face normal is +z for every Opal: on the trunk / head it is the anterior /
# posterior axis, on the limbs it is lateral, on the feet it is up. A sensor put in its
# strap the wrong way round is rotated 180 deg about that normal: (x, y, z) -> (-x, -y, z).
MOUNTING = {
    "6360": {"up": (-1.00, -0.02, +0.05), "anterior": (0, 0, -1), "distal": None},   # face out = posterior
    "7490": {"up": (-0.85, -0.01, +0.50), "anterior": (0, 0, +1), "distal": None},   # face out = anterior
    "7507": {"up": (-0.98, +0.02, +0.20), "anterior": (0, 0, +1), "distal": None},
    "6306": {"up": (-0.98, -0.12, -0.14), "anterior": (0, -1, 0), "distal": (1, 0, 0)},
    "6307": {"up": (-0.98, +0.12, -0.14), "anterior": (0, +1, 0), "distal": (1, 0, 0)},
    "7450": {"up": (-0.99, -0.09, -0.08), "anterior": (0, +1, 0), "distal": (1, 0, 0)},
    "7464": {"up": (-0.99, +0.12, -0.09), "anterior": (0, -1, 0), "distal": (1, 0, 0)},
    "7469": {"up": (-0.43, -0.38, +0.82), "anterior": (+1, 0, 0), "distal": (1, 0, 0)},   # face up, x to the toes
    "7452": {"up": (-0.46, +0.30, +0.84), "anterior": (+1, 0, 0), "distal": (1, 0, 0)},
    "7457": {"up": (-0.95, -0.08, +0.31), "anterior": (0, -1, 0), "distal": (1, 0, 0)},
    "7461": {"up": (-0.92, +0.18, +0.34), "anterior": (0, +1, 0), "distal": (1, 0, 0)},
    "7468": {"up": (-0.91, -0.34, +0.25), "anterior": (0, -1, 0), "distal": (1, 0, 0)},   # wrist / hand: forearm
    "7467": {"up": (-0.91, +0.35, +0.23), "anterior": (0, +1, 0), "distal": (1, 0, 0)},   # rotation varies, the
    "7449": {"up": (-0.91, -0.26, +0.32), "anterior": (0, -1, 0), "distal": (1, 0, 0)},   # horizontal axes are
    "7445": {"up": (-0.90, +0.28, +0.32), "anterior": (0, +1, 0), "distal": (1, 0, 0)},   # only nominal
}

# --------------------------------------------------------------------- Step 6 table
# Sensor group -> cut-off in Hz per signal (README Step 6 table). Angles use the gyro
# cut-off ("trunk gyro / orientation"). Groups not in the README table ("head",
# "limb") get the nearest documented setting; the log records the source.
GROUP_OF = {
    "6360": "trunk", "7490": "trunk", "7507": "head",
    "7452": "foot_shank", "7469": "foot_shank", "7450": "foot_shank", "7464": "foot_shank",
    "6306": "limb", "6307": "limb", "7457": "limb", "7461": "limb",
    "7467": "limb", "7468": "limb", "7445": "limb", "7449": "limb",
}
CUTOFF_HZ = {
    "trunk":      {"acc": 15.0, "gyro": 6.0,  "demean": False, "source": "readme_table"},
    "head":       {"acc": 15.0, "gyro": 6.0,  "demean": False, "source": "default_like_trunk"},
    "foot_shank": {"acc": 30.0, "gyro": 10.0, "demean": False, "source": "readme_table"},
    "limb":       {"acc": 30.0, "gyro": 10.0, "demean": False, "source": "default_like_foot_shank"},
}
# (task, group) -> override. Sway: 3.5 Hz to match Mancini et al. / Mobility Lab sway
# metrics, then the mean is subtracted (README: "3.5-5 Hz, then subtract the mean").
TASK_OVERRIDE = {
    ("sit_to_stand", "trunk"): {"acc": 5.0, "gyro": 5.0, "source": "readme_table_sit_to_stand"},
    ("sway", "trunk"): {"acc": 3.5, "gyro": 3.5, "demean": True, "source": "readme_table_sway"},
}
FILTER_ORDER = 4
H5_OPTS = dict(compression="gzip", compression_opts=4, shuffle=True)


# ================================================================================ data
@dataclass
class RawSensor:
    sid: str
    label_file: str
    acc: np.ndarray    # (n, 3) m/s^2, sensor frame
    gyro: np.ndarray   # (n, 3) rad/s, sensor frame
    quat: np.ndarray | None   # (n, 4) vendor orientation (w, x, y, z), sensor -> world, z up


@dataclass
class RawTrial:
    subject: str        # "Sub003"
    session: str        # "20251112" (date part of the file name)
    task: str
    stem: str
    path: Path
    time_us: np.ndarray
    t: np.ndarray       # seconds from the first sample (Step 3)
    sensors: dict[str, RawSensor]
    condition: str = ""
    status: str = ""
    time_identical: bool = True

    @property
    def fs(self) -> float:
        return (len(self.t) - 1) / (self.t[-1] - self.t[0])

    @property
    def n_cut(self) -> int:
        return int(np.searchsorted(self.t, CUT_S))


@dataclass
class Quiet:
    """First pass, per trial x sensor: the stillest window and what it gives (Step 5.1-5.2)."""
    window: slice
    gyro_std_degs: float
    acc_std: float
    ok: bool
    bias: np.ndarray   # rad/s, sensor frame
    up: np.ndarray     # unit, sensor frame
    looks_flipped: bool


@dataclass
class Correction:
    """Second pass, per trial x sensor: everything applied to the signals (Step 5.3, 6)."""
    quiet: Quiet
    bias: np.ndarray
    bias_source: str
    flipped: bool
    up_vs_nominal_deg: float
    up_vs_anterior_deg: float
    frame_ok: bool
    frame_x_from: str        # "anterior" or "distal": which nominal axis gave the forward axis
    R: np.ndarray            # (3,3) rows = body axes in sensor coords; v_body = R @ v_sensor
    quat_gravity_deg: float  # vendor quaternion vs gravity in the quiet window
    cut: dict
    ref_file: str = ""
    up_vs_standing_ref_deg: float = float("nan")
    quiet_pitch_vs_standing_deg: float = float("nan")
    quiet_roll_vs_standing_deg: float = float("nan")
    sts_axis_vs_y_deg: float = float("nan")
    warnings: list[str] = field(default_factory=list)


# ============================================================================ loading
def read_trial_labels(imu_dir: Path) -> dict[str, tuple[str, str]]:
    """h5 file name -> (condition, status), from the clean tables of organize_imu.py."""
    out: dict[str, tuple[str, str]] = {}
    for csv_path in imu_dir.glob("*.csv"):
        with open(csv_path, newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("h5_file"):
                    out[row["h5_file"]] = (row.get("condition", ""), row.get("status", ""))
    return out


def load_raw_trial(path: Path, subject: str, labels: dict[str, tuple[str, str]]) -> RawTrial:
    m = re.match(r"(\d{8})-(\d{6})_(.+)$", path.stem)
    if not m:
        raise ValueError(f"unexpected file name: {path.name}")
    task = TASK_FROM_FILE.get(m.group(3), m.group(3).lower())
    with h5py.File(path, "r") as f:
        S = f["Sensors"]
        P = f["Processed"] if "Processed" in f else None
        ids = sorted(S.keys())
        time_us = S[ids[0]]["Time"][:].astype(np.int64)
        identical = True
        sensors: dict[str, RawSensor] = {}
        for sid in ids:
            g = S[sid]
            if not np.array_equal(g["Time"][:].astype(np.int64), time_us):
                identical = False
            label = g["Configuration"].attrs.get("Label 0", b"")
            label = label.decode() if isinstance(label, bytes) else str(label)
            quat = None
            if P is not None and sid in P and "Orientation" in P[sid]:
                quat = P[sid]["Orientation"][:].astype(np.float64)
            sensors[sid] = RawSensor(sid, label, g["Accelerometer"][:].astype(np.float64),
                                     g["Gyroscope"][:].astype(np.float64), quat)
    cond, status = labels.get(path.name, ("", ""))
    t = (time_us - time_us[0]) / 1e6                                   # Step 3
    return RawTrial(subject, m.group(1), task, path.stem, path, time_us, t, sensors,
                    cond, status, identical)


# ============================================================================ helpers
def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def angle_deg(a, b) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1.0, 1.0))))


def flip(v) -> np.ndarray:
    """A sensor put in its strap the wrong way round: 180 deg about the face normal (z)."""
    v = np.asarray(v, float)
    return np.array([-v[0], -v[1], v[2]])


def forward_candidates(sid: str, flipped: bool) -> list[tuple[str, np.ndarray]]:
    """Nominal forward axes for a sensor, in order of preference, flipped if the sensor is."""
    m = MOUNTING[sid]
    out = [("anterior", np.asarray(m["anterior"], float))]
    if m["distal"] is not None:
        out.append(("distal", np.asarray(m["distal"], float)))
    return [(n, flip(v) if flipped else v) for n, v in out]


def quat_to_rotation(q_wxyz: np.ndarray) -> Rotation:
    """Vendor quaternion (w, x, y, z), sensor -> world, to a scipy Rotation."""
    return Rotation.from_quat(q_wxyz[:, [1, 2, 3, 0]])


def lowpass(x: np.ndarray, fc: float, fs: float) -> np.ndarray:
    """Zero-lag Butterworth low-pass (FILTER_ORDER, applied forward and backward)."""
    b, a = butter(FILTER_ORDER, fc / (fs / 2.0))
    return filtfilt(b, a, x, axis=0)


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def expected_posture(task: str) -> str:
    return "standing" if task in STANDING_START else "seated"


# ========================================================================= Step 4 / 5
def find_quiet(tr: RawTrial, s: RawSensor) -> Quiet:
    """Stillest QUIET_WIN_S window inside the first CUT_S seconds, and Steps 5.1-5.2 on it.

    Stillness is the norm of the three per-axis gyro standard deviations (a bias does
    not count as motion). The window is searched because some subjects move inside the
    start delay (the best 1 s is then used and the trial is flagged if even that moves).
    """
    n_cut = tr.n_cut
    win = max(2, int(round(QUIET_WIN_S * tr.fs)))
    step = max(1, int(round(QUIET_STEP_S * tr.fs)))
    if n_cut <= win:
        best = slice(0, n_cut)
    else:
        best, best_score = None, np.inf
        for i0 in range(0, n_cut - win + 1, step):
            score = np.linalg.norm(s.gyro[i0:i0 + win].std(axis=0))
            if score < best_score:
                best, best_score = slice(i0, i0 + win), score
    gstd = float(np.degrees(np.linalg.norm(s.gyro[best].std(axis=0))))
    astd = float(np.linalg.norm(s.acc[best], axis=1).std())
    up = unit(s.acc[best].mean(axis=0))
    nominal = np.asarray(MOUNTING[s.sid]["up"], float)
    return Quiet(best, gstd, astd, gstd < QUIET_GYRO_STD_MAX_DEGS and astd < QUIET_ACC_STD_MAX,
                 s.gyro[best].mean(axis=0), up, float(np.dot(up, flip(nominal))) > float(np.dot(up, nominal)))


def body_frame(up: np.ndarray, candidates: list[tuple[str, np.ndarray]]) -> tuple[np.ndarray, float, str]:
    """Rows of R are the body axes (forward, left, up) in sensor coordinates.

    v_body = R @ v_sensor. Z = up (from gravity). X = a forward axis (name, vector in
    sensor coords) with its vertical component removed. Candidates are ("anterior", v)
    and, on a limb, ("distal", v): when the limb's distal axis is at least
    LIMB_HORIZONTAL_MIN_DEG from the vertical the limb is horizontal and points forward
    (seated thigh, hand on the lap), so the distal axis is used; otherwise the anterior
    one. Y = Z x X (left). Returns (R, angle between up and the axis used - 90 deg is
    ideal, near 0 the horizontal axes are undefined -, name of the axis used).
    """
    z = unit(up)
    scored = {}
    for name, a in candidates:
        a = unit(a)
        cond = angle_deg(a, z)
        scored[name] = (a, min(cond, 180.0 - cond), name)
    if "distal" in scored and scored["distal"][1] >= LIMB_HORIZONTAL_MIN_DEG:
        a, cond, name = scored["distal"]
    else:
        a, cond, name = scored["anterior"]
    x = unit(a - np.dot(a, z) * z)
    y = np.cross(z, x)
    return np.vstack([x, y, z]), cond, name


def correct_sensor(tr: RawTrial, s: RawSensor, q: Quiet, flipped: bool,
                   bias_override: np.ndarray | None) -> Correction:
    """Step 5.3 (body frame) and the Step 6 cut-offs for one sensor, plus the checks."""
    nominal_up = np.asarray(MOUNTING[s.sid]["up"], float)
    candidates = forward_candidates(s.sid, flipped)
    if flipped:
        nominal_up = flip(nominal_up)
    R, cond, x_from = body_frame(q.up, candidates)
    quat_grav = float("nan")
    if s.quat is not None:
        up_world = quat_to_rotation(s.quat[q.window]).apply(q.up).mean(axis=0)
        quat_grav = angle_deg(up_world, [0.0, 0.0, 1.0])
    group = GROUP_OF[s.sid]
    cut = dict(CUTOFF_HZ[group])
    cut.update(TASK_OVERRIDE.get((tr.task, group), {}))
    c = Correction(
        quiet=q, bias=q.bias if bias_override is None else bias_override,
        bias_source="own_quiet_window" if bias_override is None else "session_median",
        flipped=flipped, up_vs_nominal_deg=angle_deg(q.up, nominal_up), up_vs_anterior_deg=cond,
        frame_ok=cond >= FRAME_MIN_ANGLE_DEG, frame_x_from=x_from, R=R, quat_gravity_deg=quat_grav, cut=cut,
    )
    if not q.ok:
        c.warnings.append("quiet_window_not_still")
    if bias_override is not None:
        c.warnings.append("gyro_bias_from_session")
    if not c.frame_ok:
        c.warnings.append("body_frame_poorly_conditioned")
    if s.quat is None:
        c.warnings.append("no_vendor_orientation")
    elif quat_grav > QUAT_GRAVITY_MAX_DEG:
        c.warnings.append("quaternion_disagrees_with_gravity")
    if s.label_file != POSITION[s.sid]:
        c.warnings.append(f"label_in_file={s.label_file!r}")
    return c


def standing_offsets(c: Correction, ref_up: np.ndarray, ref_file: str, sid: str, posture: str) -> None:
    """How this trial's quiet posture differs from the session's standing reference.

    The standing "up" vector expressed in this trial's body frame gives the signed
    pitch / roll of the quiet posture relative to standing (forward + / left +).
    """
    u = c.R @ unit(ref_up)
    c.ref_file = ref_file
    c.up_vs_standing_ref_deg = angle_deg(u, [0.0, 0.0, 1.0])
    # standing-up seen from a forward-flexed body points backward-up: (-sin p, 0, cos p)
    c.quiet_pitch_vs_standing_deg = float(np.degrees(np.arctan2(-u[0], u[2])))
    # ... and from a left-leaning body points right-up: (0, -sin r, cos r)
    c.quiet_roll_vs_standing_deg = float(np.degrees(np.arctan2(-u[1], u[2])))
    if sid in TRUNK and posture == "standing" and c.up_vs_standing_ref_deg > TRUNK_POSTURE_MAX_DEG:
        c.warnings.append("trunk_far_from_standing_ref")


# ============================================================================= Step 7
def body_angles(quat: np.ndarray, R: np.ndarray, quiet: slice) -> tuple[np.ndarray, np.ndarray]:
    """Pitch (forward +), roll (left +), yaw (left +, unwrapped, 0 at the quiet window),
    inclination (angle between the body up axis and the vertical, frame-independent).

    The body -> world rotation is R_wb = R_ws @ R_bs^T with R_ws the vendor quaternion
    and R_bs = R (sensor -> body). ZYX Euler angles of R_wb give (yaw, pitch, roll) for
    a frame with X forward, Y left, Z up. Returns (angles (n,4) in degrees, body -> world
    quaternion (n,4) as (w, x, y, z)).
    """
    r_wb = quat_to_rotation(quat) * Rotation.from_matrix(R).inv()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # gimbal lock (pitch near 90): roll / yaw undefined there
        yaw, pitch, roll = r_wb.as_euler("ZYX", degrees=True).T
    yaw = np.degrees(np.unwrap(np.radians(yaw)))
    yaw -= yaw[quiet].mean()
    inclination = np.degrees(np.arccos(np.clip(r_wb.as_matrix()[:, 2, 2], -1.0, 1.0)))
    angles = np.column_stack([pitch, -roll, yaw, inclination])
    q = r_wb.as_quat()[:, [3, 0, 1, 2]]   # scipy (x,y,z,w) -> (w,x,y,z)
    return angles, q


def sts_axis_check(tr: RawTrial, quiet: dict[str, Quiet], flips: dict[str, bool]) -> dict[str, float]:
    """Per sensor: signed angle (deg) between the dominant rotation axis during a
    sit-to-stand trial and the body Y (medio-lateral) axis, in the horizontal plane.

    The stand-up / sit-down is a sagittal rotation, so on the trunk and the legs this
    axis should be Y. A large value means the nominal anterior axis (and so the
    pitch / roll split) is rotated about the vertical for that sensor and session.
    Positive = the true axis is rotated from +Y towards +X. Reported, not applied.
    """
    out = {}
    for sid, s in tr.sensors.items():
        q = quiet[sid]
        R, _, _ = body_frame(q.up, forward_candidates(sid, flips[sid]))
        g = ((s.gyro - q.bias) @ R.T)[tr.n_cut:]
        moving = g[np.degrees(np.linalg.norm(g, axis=1)) > 20.0]
        if len(moving) < 10:
            out[sid] = float("nan")
            continue
        _, vec = np.linalg.eigh(moving.T @ moving)
        p = vec[:, -1] * np.sign(vec[1, -1] or 1.0)
        out[sid] = float(np.degrees(np.arctan2(p[0], p[1])))
    return out


# ====================================================================== per-trial run
def process_trial(tr: RawTrial, quiet: dict[str, Quiet], flips: dict[str, bool],
                  bias_pool: dict[str, list[np.ndarray]], ref: tuple[str, dict[str, np.ndarray]] | None,
                  sts_axis: dict[str, float], posture: tuple[str, float], out_path: Path) -> tuple[dict, list[dict]]:
    """Steps 5-7 on every sensor, written to one clean file. Returns the log rows."""
    fs, n_cut = tr.fs, tr.n_cut
    keep = slice(n_cut, len(tr.t))
    t = tr.t[keep] - tr.t[n_cut]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    corrections: dict[str, Correction] = {}
    sensor_rows = []
    with h5py.File(out_path, "w") as f:
        f.attrs.update({
            "subject": tr.subject, "session": tr.session, "task": tr.task,
            "condition": tr.condition, "status": tr.status, "source_file": tr.path.name,
            "stage": "clean", "pipeline": "preprocess_imu.py", "pipeline_version": PIPELINE_VERSION,
            "recording_start_us": int(tr.time_us[0]), "cut_s": CUT_S,
            "n_samples_raw": len(tr.t), "n_samples": len(t), "fs_hz": fs,
            "body_frame": "X forward, Y left, Z up; v_body = R_body_from_sensor @ v_sensor",
            "angles": "pitch (+ forward lean), roll (+ left lean), yaw (+ left turn), inclination "
                      "from vertical; degrees, relative to the quiet-window posture",
            "filter": f"zero-lag Butterworth order {FILTER_ORDER} (filtfilt), cut-off per sensor in attrs",
            "time_identical_all_sensors": tr.time_identical,
            "quiet_posture": posture[0], "quiet_posture_expected": expected_posture(tr.task),
        })
        f.create_dataset("Time", data=tr.time_us[keep])
        f.create_dataset("t", data=t)
        for sid, s in tr.sensors.items():
            q = quiet[sid]
            pool = bias_pool.get(sid, [])
            override = np.median(np.array(pool), axis=0) if (not q.ok and pool) else None
            c = correct_sensor(tr, s, q, flips[sid], override)
            if ref is not None and sid in ref[1]:
                standing_offsets(c, ref[1][sid], ref[0], sid, posture[0])
            c.sts_axis_vs_y_deg = sts_axis.get(sid, float("nan"))
            corrections[sid] = c

            acc_c = (s.acc @ c.R.T)[keep]                    # v_body = R @ v_sensor, row-wise
            gyr_c = ((s.gyro - c.bias) @ c.R.T)[keep]
            acc_f = lowpass(acc_c, c.cut["acc"], fs)
            gyr_f = lowpass(gyr_c, c.cut["gyro"], fs)
            if c.cut["demean"]:
                acc_f -= acc_f.mean(axis=0)
                gyr_f -= gyr_f.mean(axis=0)
            g = f.create_group(f"Sensors/{sid}")
            g.create_dataset("Accelerometer", data=acc_c.astype(np.float32), **H5_OPTS)
            g.create_dataset("Gyroscope", data=gyr_c.astype(np.float32), **H5_OPTS)
            g.create_dataset("Filtered/Accelerometer", data=acc_f.astype(np.float32), **H5_OPTS)
            g.create_dataset("Filtered/Gyroscope", data=gyr_f.astype(np.float32), **H5_OPTS)
            if s.quat is not None:
                ang, q_b = body_angles(s.quat, c.R, q.window)
                g.create_dataset("Angles", data=ang[keep].astype(np.float32), **H5_OPTS)
                g.create_dataset("Filtered/Angles", data=lowpass(ang[keep], c.cut["gyro"], fs).astype(np.float32), **H5_OPTS)
                g.create_dataset("Orientation", data=q_b[keep].astype(np.float32), **H5_OPTS)
                g.create_dataset("quiet/Orientation", data=s.quat[:n_cut].astype(np.float32))
            g.create_dataset("quiet/Time", data=tr.time_us[:n_cut])
            g.create_dataset("quiet/Accelerometer", data=s.acc[:n_cut].astype(np.float32))
            g.create_dataset("quiet/Gyroscope", data=s.gyro[:n_cut].astype(np.float32))
            g.attrs.update({
                "position": POSITION[sid], "label_in_file": s.label_file, "group": GROUP_OF[sid],
                "quiet_start_s": float(tr.t[q.window.start]), "quiet_end_s": float(tr.t[q.window.stop - 1]),
                "quiet_ok": q.ok, "quiet_gyro_std_deg_s": q.gyro_std_degs, "quiet_acc_norm_std": q.acc_std,
                "gyro_bias_rad_s": c.bias, "gyro_bias_source": c.bias_source,
                "up_sensor_frame": q.up, "flipped": c.flipped, "R_body_from_sensor": c.R,
                "frame_ok": c.frame_ok, "frame_x_from": c.frame_x_from, "up_vs_anterior_deg": c.up_vs_anterior_deg,
                "acc_cutoff_hz": c.cut["acc"], "gyro_cutoff_hz": c.cut["gyro"],
                "angles_cutoff_hz": c.cut["gyro"], "filtered_demeaned": bool(c.cut["demean"]),
                "cutoff_source": c.cut["source"], "standing_ref_file": c.ref_file,
                "quiet_pitch_vs_standing_deg": c.quiet_pitch_vs_standing_deg,
                "quiet_roll_vs_standing_deg": c.quiet_roll_vs_standing_deg,
                "sts_axis_vs_y_deg": c.sts_axis_vs_y_deg,
                "warnings": ";".join(c.warnings),
            })
            bias_d = np.degrees(c.bias)
            sensor_rows.append({
                "subject": tr.subject, "session": tr.session, "task": tr.task,
                "condition": tr.condition, "status": tr.status, "h5_file": tr.path.name,
                "sensor_id": sid, "position": POSITION[sid], "label_in_file": s.label_file,
                "label_mismatch": s.label_file != POSITION[sid],
                "quiet_posture": posture[0],
                "quiet_start_s": round(float(tr.t[q.window.start]), 3),
                "quiet_end_s": round(float(tr.t[q.window.stop - 1]), 3),
                "quiet_gyro_std_degs": round(q.gyro_std_degs, 3),
                "quiet_acc_norm_std": round(q.acc_std, 4),
                "quiet_ok": q.ok,
                "gyro_bias_x_degs": round(float(bias_d[0]), 3),
                "gyro_bias_y_degs": round(float(bias_d[1]), 3),
                "gyro_bias_z_degs": round(float(bias_d[2]), 3),
                "gyro_bias_source": c.bias_source,
                "up_x": round(float(q.up[0]), 4), "up_y": round(float(q.up[1]), 4),
                "up_z": round(float(q.up[2]), 4),
                "flipped": c.flipped,
                "up_vs_nominal_deg": round(c.up_vs_nominal_deg, 1),
                "up_vs_anterior_deg": round(c.up_vs_anterior_deg, 1),
                "frame_ok": c.frame_ok,
                "frame_x_from": c.frame_x_from,
                "standing_ref_file": c.ref_file,
                "up_vs_standing_ref_deg": round(c.up_vs_standing_ref_deg, 1),
                "quiet_pitch_vs_standing_deg": round(c.quiet_pitch_vs_standing_deg, 1),
                "quiet_roll_vs_standing_deg": round(c.quiet_roll_vs_standing_deg, 1),
                "sts_axis_vs_y_deg": round(c.sts_axis_vs_y_deg, 1),
                "quat_vs_gravity_deg": round(c.quat_gravity_deg, 2),
                "acc_cutoff_hz": c.cut["acc"], "gyro_cutoff_hz": c.cut["gyro"],
                "angles_cutoff_hz": c.cut["gyro"], "filtered_demeaned": bool(c.cut["demean"]),
                "cutoff_source": c.cut["source"],
                "warnings": ";".join(c.warnings),
            })

    def sids_where(pred) -> str:
        return " ".join(sid for sid, c in corrections.items() if pred(c))

    warn = []
    if not tr.time_identical:
        warn.append("time_arrays_differ_between_sensors")
    if abs(fs - NOMINAL_HZ) > 0.5:
        warn.append(f"unexpected_rate_{fs:.2f}Hz")
    if len(tr.sensors) != len(POSITION):
        warn.append(f"{len(tr.sensors)}_sensors")
    if t[-1] < 1.0:
        warn.append("trial_shorter_than_1s_after_cut")
    expected = expected_posture(tr.task)
    if posture[0] not in ("unknown", expected):
        warn.append(f"starts_{posture[0]}_expected_{expected}")
    trial_row = {
        "subject": tr.subject, "session": tr.session, "task": tr.task,
        "condition": tr.condition, "status": tr.status, "h5_file": tr.path.name,
        "clean_file": str(out_path.relative_to(out_path.parents[3])),
        "recording_start_us": int(tr.time_us[0]),
        "recording_duration_s": round(float(tr.t[-1]), 3),
        "cut_s": CUT_S, "n_samples_raw": len(tr.t), "n_samples_clean": len(t),
        "duration_clean_s": round(float(t[-1]), 3), "fs_hz": round(fs, 5),
        "timing_error_vs_128hz_ms": round(float((tr.t[-1] - (len(tr.t) - 1) / NOMINAL_HZ) * 1e3), 2),
        "n_sensors": len(tr.sensors),
        "quiet_posture": posture[0], "quiet_posture_expected": expected,
        "thigh_vs_standing_ref_deg": round(posture[1], 1),
        "n_quiet_ok": sum(c.quiet.ok for c in corrections.values()),
        "sensors_not_still": sids_where(lambda c: not c.quiet.ok),
        "sensors_bias_from_session": sids_where(lambda c: c.bias_source != "own_quiet_window"),
        "sensors_flipped": sids_where(lambda c: c.flipped),
        "sensors_frame_poor": sids_where(lambda c: not c.frame_ok),
        "sensors_frame_x_distal": sids_where(lambda c: c.frame_x_from == "distal"),
        "sensors_trunk_far_from_standing": sids_where(lambda c: "trunk_far_from_standing_ref" in c.warnings),
        "sensors_label_mismatch": " ".join(sid for sid, s in tr.sensors.items() if s.label_file != POSITION[sid]),
        "standing_ref_file": ref[0] if ref else "",
        "warnings": ";".join(warn),
    }
    return trial_row, sensor_rows


# ======================================================================= per-subject
def measure_posture(quiet: dict[str, Quiet], ref: tuple[str, dict[str, np.ndarray]] | None) -> tuple[str, float]:
    """Start posture of a trial from the thigh sensors: angle between each thigh's quiet
    "up" and the same thigh's standing reference, averaged. Thighs are vertical when
    standing and roughly horizontal when seated. Returns (posture, angle in deg)."""
    if ref is None:
        return "unknown", float("nan")
    angs = [angle_deg(quiet[sid].up, ref[1][sid]) for sid in THIGHS if sid in quiet and sid in ref[1]]
    if not angs:
        return "unknown", float("nan")
    a = float(np.mean(angs))
    posture = "standing" if a < POSTURE_STANDING_MAX_DEG else "seated" if a > POSTURE_SEATED_MIN_DEG else "unclear"
    return posture, a


def vote_flips(trials: list[RawTrial], quiet: dict[str, dict[str, Quiet]],
               posture: dict[str, str]) -> dict[tuple[str, str], bool]:
    """(session, sensor) -> flipped, by majority over the trials of that session that
    start standing (a seated posture makes the per-trial test less reliable; a strap is
    not re-done between trials). Falls back to every trial of the session if needed."""
    votes: dict[tuple[str, str, bool], list[bool]] = defaultdict(list)
    for tr in trials:
        for sid, q in quiet[tr.stem].items():
            votes[(tr.session, sid, posture[tr.stem] == "standing")].append(q.looks_flipped)
    out = {}
    for sess in {tr.session for tr in trials}:
        for sid in POSITION:
            v = votes.get((sess, sid, True)) or votes.get((sess, sid, False)) or []
            out[(sess, sid)] = sum(v) > len(v) / 2
    return out


def standing_reference(trials: list[RawTrial], quiet: dict[str, dict[str, Quiet]]
                       ) -> dict[str, tuple[str, dict[str, np.ndarray]]]:
    """session -> (file name, {sensor: up}) from the stillest standing-start trial:
    sway first (30 s of quiet standing), then 360 turn, then walk. Only used to report
    how far a seated start is from upright (sensor_log.csv)."""
    pref = {"sway": 0, "turn_360": 1, "walk": 2}
    out = {}
    for sess in {tr.session for tr in trials}:
        cands = [tr for tr in trials if tr.session == sess and tr.task in pref]
        if not cands:
            continue
        best = min(cands, key=lambda tr: (pref[tr.task], quiet[tr.stem][LUMBAR].gyro_std_degs
                                          if LUMBAR in quiet[tr.stem] else np.inf))
        out[sess] = (best.path.name, {sid: q.up for sid, q in quiet[best.stem].items()})
    return out


def process_subject(sdir: Path, tasks: set[str] | None) -> tuple[list[dict], list[dict]]:
    subject = sdir.name
    imu = sdir / "imu"
    out_dir = imu / OUT_DIR_NAME
    labels = read_trial_labels(imu)
    trials = [load_raw_trial(p, subject, labels) for p in sorted((imu / "rawData").glob("*.h5"))]
    if not trials:
        return [], []

    # pass 1: quiet windows for every trial x sensor (also the ones not written this run)
    quiet = {tr.stem: {sid: find_quiet(tr, s) for sid, s in tr.sensors.items()} for tr in trials}
    refs = standing_reference(trials, quiet)
    posture = {tr.stem: measure_posture(quiet[tr.stem], refs.get(tr.session)) for tr in trials}
    flips = vote_flips(trials, quiet, {k: v[0] for k, v in posture.items()})
    # gyro bias is stable within a day: still trials of the session back up the others
    bias_pool: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    for tr in trials:
        for sid, q in quiet[tr.stem].items():
            if q.ok:
                bias_pool[(tr.session, sid)].append(q.bias)

    # the sit-to-stand flexion axis, per session: a check on the frame's horizontal axes
    sts_axes: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for tr in trials:
        if tr.task == "sit_to_stand":
            for sid, a in sts_axis_check(tr, quiet[tr.stem], {sid: flips[(tr.session, sid)] for sid in tr.sensors}).items():
                sts_axes[tr.session][sid].append(a)
    sts_axis = {sess: {sid: float(np.nanmedian(v)) for sid, v in d.items()} for sess, d in sts_axes.items()}

    # pass 2: correct, filter, angles, write
    trial_rows, sensor_rows = [], []
    for tr in trials:
        if tasks and tr.task not in tasks:
            continue
        trial_row, rows = process_trial(
            tr, quiet[tr.stem], {sid: flips[(tr.session, sid)] for sid in tr.sensors},
            {sid: bias_pool[(tr.session, sid)] for sid in tr.sensors},
            refs.get(tr.session), sts_axis.get(tr.session, {}), posture[tr.stem], out_dir / f"{tr.stem}.h5")
        trial_rows.append(trial_row)
        sensor_rows.extend(rows)
        flags = [f"{k.replace('sensors_', '').replace('_', ' ')}: {trial_row[k]}"
                 for k in ("sensors_not_still", "sensors_flipped", "sensors_label_mismatch",
                           "sensors_trunk_far_from_standing", "warnings")
                 if trial_row[k]]
        print(f"{subject}  {tr.stem:36s} {trial_row['n_samples_clean']:6d} samples "
              f"{trial_row['duration_clean_s']:6.1f} s   {' | '.join(flags)}")
    write_csv(trial_rows, out_dir / "trial_log.csv")
    write_csv(sensor_rows, out_dir / "sensor_log.csv")
    return trial_rows, sensor_rows


# ============================================================================= loader
@dataclass
class CleanSensor:
    sid: str
    position: str
    acc: np.ndarray                # (n,3) corrected, unfiltered, body frame, m/s^2
    gyro: np.ndarray               # (n,3) corrected, unfiltered, body frame, rad/s
    angles: np.ndarray | None      # (n,4) pitch, roll, yaw, inclination in degrees
    quat: np.ndarray | None        # (n,4) body -> world (w,x,y,z)
    acc_f: np.ndarray              # filtered versions (Step 6 table)
    gyro_f: np.ndarray
    angles_f: np.ndarray | None
    attrs: dict


@dataclass
class CleanTrial:
    subject: str
    session: str
    task: str
    condition: str
    status: str
    source_file: str
    time_us: np.ndarray
    t: np.ndarray
    fs: float
    sensors: dict[str, CleanSensor]
    attrs: dict


def load_clean_trial(path: Path) -> CleanTrial:
    """Read one cleanData/<stem>.h5 back into arrays (float32 on disk)."""
    def dec(v):
        return v.decode() if isinstance(v, bytes) else v
    with h5py.File(path, "r") as f:
        a = {k: dec(v) for k, v in f.attrs.items()}
        sensors = {}
        for sid, g in f["Sensors"].items():
            sa = {k: dec(v) for k, v in g.attrs.items()}
            sensors[sid] = CleanSensor(
                sid, sa["position"], g["Accelerometer"][:], g["Gyroscope"][:],
                g["Angles"][:] if "Angles" in g else None,
                g["Orientation"][:] if "Orientation" in g else None,
                g["Filtered/Accelerometer"][:], g["Filtered/Gyroscope"][:],
                g["Filtered/Angles"][:] if "Filtered/Angles" in g else None, sa)
        return CleanTrial(a["subject"], a["session"], a["task"], a["condition"], a["status"],
                          a["source_file"], f["Time"][:], f["t"][:], float(a["fs_hz"]), sensors, a)


# =============================================================================== main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Dataset root (default: %(default)s).")
    ap.add_argument("--preprocessed", type=Path, default=None,
                    help="Folder holding SubXXX/imu/ (default: <dataset>/preprocessed).")
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="Only these subjects, e.g. 003 Sub005. Default: all with imu/rawData/.")
    ap.add_argument("--tasks", nargs="*", choices=sorted(TASK_FROM_FILE.values()),
                    help="Only write these tasks (default: all). Every trial is still read for the session checks.")
    args = ap.parse_args()

    pre = args.preprocessed or (args.dataset / "preprocessed")
    if not pre.is_dir():
        sys.exit(f"not a directory: {pre}")

    def norm_name(s: str) -> str:
        d = re.sub(r"\D", "", s)
        return f"Sub{int(d):03d}" if d else s

    want = {norm_name(s) for s in args.subjects} if args.subjects else None
    subjects = sorted(p for p in pre.glob("Sub*") if (p / "imu" / "rawData").is_dir()
                      and (want is None or p.name in want))
    if want and want - {p.name for p in subjects}:
        print(f"no imu/rawData/ for: {', '.join(sorted(want - {p.name for p in subjects}))}", file=sys.stderr)
    print(f"preprocessed : {pre}")
    print(f"subjects     : {len(subjects)}  ({', '.join(p.name for p in subjects)})")
    print(f"cut {CUT_S} s | quiet window {QUIET_WIN_S} s, still if gyro std < {QUIET_GYRO_STD_MAX_DEGS} deg/s "
          f"and |acc| std < {QUIET_ACC_STD_MAX} m/s2 | filter: order {FILTER_ORDER} filtfilt")

    all_trials, all_sensors = [], []
    tasks = set(args.tasks) if args.tasks else None
    for sdir in subjects:
        tr_rows, se_rows = process_subject(sdir, tasks)
        all_trials.extend(tr_rows)
        all_sensors.extend(se_rows)

    all_dir = pre / ALL_DIR_NAME
    if want is None and tasks is None:
        write_csv(all_trials, all_dir / "clean_trial_log.csv")
        write_csv(all_sensors, all_dir / "clean_sensor_log.csv")
        print(f"\nwrote {all_dir / 'clean_trial_log.csv'}  ({len(all_trials)} trials)")
        print(f"wrote {all_dir / 'clean_sensor_log.csv'}  ({len(all_sensors)} rows)")
    else:
        print(f"\n(partial run: the combined logs under {all_dir.name}/ were not rewritten)")

    n_not_still = sum(1 for r in all_sensors if not r["quiet_ok"])
    n_fallback = sum(1 for r in all_sensors if r["gyro_bias_source"] != "own_quiet_window")
    n_flip = sum(1 for r in all_sensors if r["flipped"])
    n_frame = sum(1 for r in all_sensors if not r["frame_ok"])
    print(f"trials {len(all_trials)} | sensor rows {len(all_sensors)} | not still {n_not_still} "
          f"(bias from session: {n_fallback}) | flipped {n_flip} | frame poorly conditioned {n_frame}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
