"""Review examples and AllTracker renders. The ideal check needs no study data."""

from pathlib import Path

import numpy as np
import pandas as pd
from analytic_pendulum import ACC, GYRO, G, reconstruct, tilt_only
from imu_feature_math import sway_signals
from sway_extraction import regular_sway
from sway_math import spectral_features

FS = 128
H = 0.986
GAIN = 1.95
OUT = Path(__file__).resolve().parent / "tables"


def identity(n):
    return {"Orientation": np.tile([1.0, 0, 0, 0], (n, 1)), ACC: np.zeros((n, 3))}


def rms(x):
    return np.sqrt(np.mean(x**2))


def score(t, acceleration):
    a = sway_signals(acceleration, FS)["acceleration"]
    grid, y = regular_sway(t, a, prefiltered=True)
    rows = spectral_features(grid, y, 10, ["AP", "ML"], "m²/s⁴")
    mean = next(r["value"] for r in rows if r["measure"] == "spectral_30_planar")
    return {"ml_rms_m_s2": rms(a[:, 1]), "mean_hz": mean}


def mixture(gains=None):
    t = np.arange(20 * FS) / FS
    w = 2 * np.pi * np.array([0.25, 1.0])
    waves = np.sin(t[:, None] * w) * [0.005, 0.00164]
    x = waves.sum(1)
    xy = np.c_[0 * x, x]
    base = identity(len(t))
    results = {
        "reference": np.c_[0 * x, -waves @ (G / H + w**2), 0 * x + G],
        "review_tilt": np.c_[0 * x, -GAIN * G * x / H, 0 * x + G],
        "sign_only": tilt_only(base, xy, H, np.diff(t), GAIN, corrected=True)[ACC],
        "analytic_unit": reconstruct(base, xy, H, np.diff(t))[ACC],
    }
    if gains is not None:
        results["joint"] = reconstruct(base, xy, H, np.diff(t), gains)[ACC]
    return pd.DataFrame([dict(method=k, **score(t, y)) for k, y in results.items()])


def ideal_sweeps(controls):
    t = np.arange(12 * FS) / FS
    keep = (t >= 2) & (t < 10)
    base = identity(len(t))
    rows = []
    for mm in (1, 5, 20):
        for hz in (0.25, 0.5, 1, 1.5):
            x, truth, gravity, gyro = controls.truth(t, mm, hz, H)
            xy = np.c_[0 * x, x]
            for name, values in (
                ("legacy", tilt_only(base, xy, H, np.diff(t), GAIN)),
                ("sign_only", tilt_only(base, xy, H, np.diff(t), GAIN, corrected=True)),
                ("analytic_unit", reconstruct(base, xy, H, np.diff(t))),
            ):
                y, pred = truth[keep, 1], values[ACC][keep, 1]
                target, rate = gyro[keep, 0], values[GYRO][keep, 0]
                rows.append(
                    {
                        "mm": mm,
                        "hz": hz,
                        "method": name,
                        "full_over_gravity": rms(y) / rms(gravity[keep, 1]),
                        "force_rms_ratio": rms(pred) / rms(y),
                        "gyro_rms_ratio": rms(rate) / rms(target),
                        "force_r": np.corrcoef(y, pred)[0, 1],
                        "gyro_r": np.corrcoef(target, rate)[0, 1],
                    }
                )
    return pd.DataFrame(rows)


def renders(controls):
    import json
    from unittest.mock import patch

    from experiment import LUMBAR, METHODS, PRIVATE, ROOT, p, predict_site, study
    from scipy.spatial.transform import Rotation

    gains = p.read(PRIVATE / "gains.pkl")[LUMBAR]
    old = pd.read_json(controls.WORK / "controlled.json").set_index(["mm", "hz", "method"])
    current = pd.read_csv(ROOT / "results/problem2/tables/controlled_sway.csv").set_index(
        ["mm", "hz", "method"]
    )
    rows = []
    for folder, mm, hz in controls.CASES:
        scene = json.loads((folder / "scene.json").read_text())
        assert (mm, hz) == (scene["mm"], scene["hz"])
        with np.load(folder / "simulation/kinematics.npz") as data:
            t = data["times"]
            base = {
                "Orientation": data[LUMBAR + "_orientation"],
                ACC: data[LUMBAR + "_acceleration"],
                GYRO: data[LUMBAR + "_gyroscope"],
            }
            meta = {
                "clip": folder,
                "clip_id": folder.name,
                "task": "sway",
                "mesh_height_m": float(data["mesh_height"]),
                "height_m": scene["height"],
            }
        rot = Rotation.from_quat(base["Orientation"][:, [1, 2, 3, 0]])
        base["Angles"] = p.kinematics_values(rot, base[ACC], np.diff(t))["Angles"]
        _, kin = study.fusion.body(meta)
        with np.load(controls.WORK / "tracks" / (folder.name + ".npz")) as bg:
            span = np.nanmedian(np.ptp(bg["xy"][:, :, 1], axis=1))
        frames = pd.DataFrame(
            [vars(controls.row(folder)) | {"height_m": scene["height"], "height_px": span}]
        )
        with patch.object(study, "TRACKING", controls.WORK / "alltracker"):
            part = study.displacement(meta, {"video_t": t, "fs": FS}, kin, controls.WORK, frames)[
                LUMBAR
            ]
        keep = (t >= 2) & (t < controls.SECONDS - 2)
        assert part[1][keep].all()
        _, truth, _, gyro = controls.truth(t[keep], mm, hz, scene["lever"])
        for method in METHODS:
            values = base if method == "body" else predict_site(method, base, part, t, gains)
            pred = values[ACC][keep]
            rate = values[GYRO][keep]
            error = rms(controls.centered(pred - truth))
            gyro_error = rms(rate - gyro)
            if method in ("legacy", "repo_bands", "repo_unit"):
                ref = old if method == "legacy" else current
                name = "Unit" if method == "repo_unit" else "Tilt"
                saved = ref.loc[(mm, hz, name)]
                np.testing.assert_allclose(
                    [error, np.degrees(gyro_error)], [saved.acc, saved.gyro], rtol=0, atol=1e-8
                )
            metrics = {
                "mm": mm,
                "hz": hz,
                "method": method,
                "force_rmse_m_s2": error,
                "gyro_rmse_rad_s": gyro_error,
            }
            if mm:
                for name, x, y in (
                    ("force", pred[:, 1], truth[:, 1]),
                    ("gyro", rate[:, 0], gyro[:, 0]),
                ):
                    a, phase, _ = controls.fit(t[keep], x, hz)
                    b, ref_phase, _ = controls.fit(t[keep], y, hz)
                    metrics[name + "_r"] = np.corrcoef(x, y)[0, 1]
                    metrics[name + "_gain"] = a / b
                    metrics[name + "_phase_deg"] = (phase - ref_phase + 180) % 360 - 180
            rows.append(metrics)
    return pd.DataFrame(rows)


def main():
    import controlled as controls
    from experiment import LUMBAR, METHODS, PRIVATE, p

    mix = mixture(p.read(PRIVATE / "gains.pkl")[LUMBAR]["joint"])
    print(mix.to_string(index=False))
    mix.to_csv(OUT / "mixed_frequency.csv", index=False)
    sweep = ideal_sweeps(controls)
    print(sweep[sweep.mm == 5].round(5).to_string(index=False))
    sweep.to_csv(OUT / "ideal_sweeps.csv", index=False)
    rendered = renders(controls)
    assert len(rendered) == 13 * len(METHODS)
    print(rendered[rendered.mm > 0].groupby("method").median().round(5).to_string())
    rendered.to_csv(OUT / "rendered_trials.csv", index=False)


if __name__ == "__main__":
    main()
