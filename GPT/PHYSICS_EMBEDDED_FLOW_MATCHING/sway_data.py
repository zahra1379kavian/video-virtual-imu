"""Read the study's standing signals on matched windows without changing its exports."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CODE = ROOT / "sensor_reconstruction/track_fusion/experiments/reconstruction"
sys.path[:0] = [str(ROOT), str(CODE / "sway_analysis"), str(CODE / "study")]

# The study scripts set up their own feature and tracking imports.
import followup as study  # noqa: E402
from imu_feature_math import GRAVITY, lowpass, sway_signals  # noqa: E402
from paths import WORK  # noqa: E402

m = study.m
SITE, ACC = "6360", "Accelerometer"
STRIDE = 8  # Native 128 Hz to 16 Hz, after filtering.


@dataclass
class Clip:
    subject: str
    condition: str
    fs: float
    height: float
    x: np.ndarray  # Two horizontal axes at 16 Hz, unit-gain gravity proxy in m/s².
    y: np.ndarray  # Filtered, centered target at 16 Hz, used only to fit or score.
    worn: np.ndarray  # Native 3-axis force
    route: np.ndarray
    reversed: np.ndarray


def make_clip(subject, condition, fs, part, window, base, times, route, worn, gain):
    height, support, xy = part
    assert support[window].all() and abs(fs - 128) < 0.1 and height > 0
    for sign in (1, -1):
        acc = m.p.standing_values(base, xy, height, np.diff(times), sign * gain)[ACC]
        if sign == 1:
            np.testing.assert_allclose(route[window], acc[window], atol=1e-7, rtol=0)
    gravity = -GRAVITY * xy[window] / height
    x = lowpass(gravity, fs, 3.5)[::STRIDE]
    y = sway_signals(worn[window], fs)["acceleration"][::STRIDE]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return Clip(subject, condition, fs, height, x - x.mean(0), y - y.mean(0),
                worn[window], route[window], acc[window])


def read_standing(row, gain):
    worn, body, route = study.unpack(row)
    t, fs = body["video_t"], body["fs"]
    n = round(20 * fs)
    a = (len(t) - n) // 2
    window = slice(a, a + n)
    if a < 0:
        return None
    for trial in (worn, body, route):
        np.testing.assert_allclose(t, trial["video_t"], rtol=0, atol=1e-7)
        sensor = trial["sensors"][SITE]
        valid = sensor["valid"] & trial["valid"] & np.isfinite(sensor["values"][ACC]).all(1)
        if not valid[window].all():
            return None
    _, kin = m.fusion.body(row)
    parts = m.displacement(row, body, kin, *m.cameras(row))
    if SITE not in parts or not parts[SITE][1][window].all():
        return None
    return make_clip(row["subject"], row["condition"], fs, parts[SITE], window,
                     body["sensors"][SITE]["values"], t,
                     route["sensors"][SITE]["values"][ACC],
                     worn["sensors"][SITE]["values"][ACC], gain)


def load(pool):
    catalog = study.catalog().query("task == 'sway'")
    dev = catalog.query("cohort == 'development'")
    ev = catalog.query("cohort == 'evaluation'")
    assert set(dev.subject).isdisjoint(ev.subject)
    calibration = pd.read_csv(m.OUT / "calibration.csv", dtype={"sensor": str})
    ratios = calibration[calibration.sensor == SITE]
    assert set(ratios.subject) == set(dev.subject)
    by_person = ratios.groupby("subject").ratio.median()
    gain = max(0.15, by_person.median())
    print("Development tilt gain", gain)
    groups = []
    for rows in (dev, ev):
        # The saved development exports use leave-one-person-out calibration.
        gains = [max(0.15, by_person.drop(s, errors="ignore").median()) for s in rows.subject]
        usable = [c for c in pool.map(read_standing, rows.to_dict("records"), gains) if c]
        complete = set.intersection(*[
            {c.subject for c in usable if c.condition == condition}
            for condition in ("eyes_open", "eyes_closed")
        ])
        pairs = [c for c in usable if c.subject in complete]
        print(rows.cohort.iloc[0], "catalog, valid, paired clips, people",
              len(rows), len(usable), len(pairs), len(complete))
        assert pairs and len(pairs) == 2 * len(complete)
        groups.append(pairs)
    return groups[0], groups[1], gain


def renders(gain):
    """Same tracked trajectories and central eight seconds as the report's Appendix C.6."""
    import controlled as c

    examples = []
    saved = pd.read_json(WORK / "controlled.json").set_index(["mm", "hz", "method"])
    for folder, mm, hz in c.CASES:
        scene = json.loads((folder / "scene.json").read_text())
        assert (scene["mm"], scene["hz"]) == (mm, hz)
        with np.load(folder / "simulation/kinematics.npz") as data:
            t = data["times"]
            base = {"Orientation": data[SITE + "_orientation"], ACC: data[SITE + "_acceleration"]}
            meta = dict(clip=folder, clip_id=folder.name, task="sway",
                        mesh_height_m=float(data["mesh_height"]), height_m=scene["height"])
        _, kin = m.fusion.body(meta)
        with np.load(WORK / "tracks" / (folder.name + ".npz")) as bg:
            span = np.nanmedian(np.ptp(bg["xy"][:, :, 1], axis=1))
        frames = pd.DataFrame([vars(c.row(folder)) | dict(height_m=scene["height"], height_px=span)])
        with patch.object(m, "TRACKING", WORK / "alltracker"):
            part = m.displacement(meta, dict(video_t=t, fs=128), kin, WORK, frames)[SITE]
        keep = (t >= 2) & (t < c.SECONDS - 2)
        _, truth, _, _ = c.truth(t, mm, hz, scene["lever"])
        route = m.p.standing_values(base, part[2], part[0], np.diff(t), gain)[ACC]
        clip = make_clip(str(mm), str(hz), 128, part, keep, base, t, route, truth, gain)
        for method, force in [("Tilt", clip.route), ("Inverted", clip.reversed)]:
            err = c.rms(c.centered(force - clip.worn))
            np.testing.assert_allclose(err, saved.loc[(mm, hz, method), "acc"], atol=1e-9, rtol=0)
        examples.append(clip)
    print("Verified both original tilt scores on", len(examples), "renders")
    return examples
