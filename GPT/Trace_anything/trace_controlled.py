"""Score experimental lumbar estimates alongside the unchanged sway benchmark."""

import json

import numpy as np
import pandas as pd
from conditions import SECONDS
from controlled import UP, centered, evaluate, fit, rms, row, truth
from paths import WORK
from scipy.spatial.transform import Rotation
from standing_calibration import ACC, LUMBAR, m


def compare(folder, a, f, extra_sources):
    """Use the original four baseline scores and the same cached render inputs."""
    yield from evaluate(folder, a, f)
    scene = json.loads((folder / "scene.json").read_text())
    with np.load(folder / "simulation/kinematics.npz") as data:
        t = data["times"]
        mesh = float(data["mesh_height"])
        values = {
            "Orientation": data[LUMBAR + "_orientation"],
            ACC: data[LUMBAR + "_acceleration"],
        }
    base = {"sensors": {LUMBAR: {"values": values}}, "video_t": t, "fs": 128}
    meta = {
        "clip": folder,
        "clip_id": folder.name,
        "task": "sway",
        "mesh_height_m": mesh,
        "height_m": scene["height"],
    }
    _, kin = m.fusion.body(meta)
    with np.load(WORK / "tracks" / (folder.name + ".npz")) as bg:
        span = np.nanmedian(np.ptp(bg["xy"][:, :, 1], axis=1))
    frames = pd.DataFrame(
        [vars(row(folder)) | {"height_m": scene["height"], "height_px": span}]
    )
    original = m.TRACKING
    try:
        m.TRACKING = WORK / "alltracker"
        part = m.displacement(meta, base, kin, WORK, frames)[LUMBAR]
    finally:
        m.TRACKING = original
    keep = (t >= 2) & (t < SECONDS - 2)
    assert part[1][keep].all()
    ti = t[keep]
    x, acc, g, gyro = truth(ti, a, f, scene["lever"])
    # Match controlled.evaluate's columns and units for these additional methods.
    for key, v, xy in extra_sources(base, part):
        rot = Rotation.from_quat(v["Orientation"][keep][:, [1, 2, 3, 0]])
        grav = rot.inv().apply(UP)
        force = v[ACC][keep]
        amplitude, phase, residual = fit(ti, xy[keep, 1] * 1000, f)
        diff = force - acc
        # Projected gravity error and the remaining translational term need
        # not be orthogonal. Neither sum their RMS values nor fit to reference.
        e_g = grav - g
        e_trans = diff - e_g
        rr = np.fft.rfft(residual) / len(residual)
        hz = np.fft.rfftfreq(len(residual), 1 / 128)
        jitter = np.sqrt(2 * np.sum(abs(rr[(hz > 2) & (hz <= 6)]) ** 2))
        fields = {
            "mm": a,
            "hz": f,
            "method": key,
            "amplitude": amplitude,
            "gain": amplitude / a if a else np.nan,
            "phase": phase,
            "residual": rms(residual),
            "jitter": jitter,
            "scale": scene["height"] / mesh,
            "position_error": 1000 * rms(centered(xy[keep, 1] - x)),
            "acc": rms(centered(diff)),
            "raw_acc": rms(diff),
            "translation": rms(centered(e_trans)),
            "gravity": rms(centered(e_g)),
            "gyro": np.degrees(rms(v["Gyroscope"][keep] - gyro)),
            "gravity_bias": np.linalg.norm(e_g.mean(0)),
            "reference": rms(centered(acc)),
            "lateral_r": np.corrcoef(force[:, 1], acc[:, 1])[0, 1] if a else np.nan,
        }
        assert np.isfinite(
            [
                fields[k]
                for k in (
                    "acc",
                    "raw_acc",
                    "translation",
                    "gravity",
                    "gyro",
                    "residual",
                )
            ]
        ).all()
        yield fields
