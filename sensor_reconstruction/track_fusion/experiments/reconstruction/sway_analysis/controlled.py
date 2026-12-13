"""Compare drive response, residuals, gravity and translation in nominal sensor axes."""

from paths import WORK
from conditions import CASES, TIMES, SECONDS
from standing_rerun import fixed_pose, m, LUMBAR, ACC
from track_sway import row
import json
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 0.0, 9.80665])


def truth(t, a, f, h):
    # Ankle-pivoted circle in the left/up plane. Analytical translation includes
    # centripetal acceleration. Sensor axes are forward, left, up at zero lean.
    w = 2 * np.pi * f
    # PyTorch3D projects positive X to image left. Anatomical left for this
    # facing person is image right (confirmed by RTMW shoulder labels).
    x, dx = -a * 0.001 * np.sin(w * t), -a * 0.001 * w * np.cos(w * t)
    ddx = -w * w * x
    z = np.sqrt(h * h - x * x)
    ddz = -(x * ddx + dx**2) / z - (x * dx) ** 2 / z**3
    rot = Rotation.from_euler("x", -np.arcsin(x / h))
    tr = rot.inv().apply(np.column_stack((x * 0, ddx, ddz)))
    gravity = rot.inv().apply(UP)
    gyro = np.column_stack((-dx / z, x * 0, x * 0))
    return x, tr + gravity, gravity, gyro


def rms(v):
    return np.sqrt(np.mean(v * v))


def centered(v):
    return v - v.mean(axis=0)


def fit(t, values, f):
    # Linear trend and sinusoid fitted together. Positive phase denotes a lead.
    design = np.column_stack((np.ones_like(t), t - t.mean()))
    if f:
        design = np.column_stack(
            (design, -np.sin(2 * np.pi * f * t), -np.cos(2 * np.pi * f * t))
        )
    coefs = np.linalg.lstsq(design, values, rcond=None)[0]
    residual = values - design @ coefs
    if f:
        b, c = coefs[-2:]
        return np.hypot(b, c), np.degrees(np.arctan2(c, b)), residual
    return np.nan, np.nan, residual


def evaluate(folder, a, f, traces=None):
    scene = json.loads((folder / "scene.json").read_text())
    assert a == scene["mm"] and f == scene["hz"]
    with np.load(folder / "simulation/kinematics.npz") as data:
        t = data["times"]
        values = {
            s: dict(
                values={
                    key: data[s + "_" + name]
                    for name, key in [
                        ("orientation", "Orientation"),
                        ("gyroscope", "Gyroscope"),
                        ("acceleration", ACC),
                    ]
                }
            )
            for s in m.SITES
        }
        mesh = float(data["mesh_height"])
    for sensor in values.values():
        v = sensor["values"]
        rot = Rotation.from_quat(v["Orientation"][:, [1, 2, 3, 0]])
        v["Angles"] = m.p.kinematics_values(rot, v[ACC], np.diff(t))["Angles"]
    base = dict(sensors=values, video_t=t, fs=128)
    meta = dict(
        clip=folder,
        clip_id=folder.name,
        task="sway",
        mesh_height_m=mesh,
        height_m=scene["height"],
    )
    raw, kin = m.fusion.body(meta)
    grid = np.arange(t[0], t[-1] + 1.0e-7, 1 / 30)
    assert len(grid) >= len(TIMES) - 1
    j = m.p.INDEX[LUMBAR]
    with np.load(WORK / "tracks" / (folder.name + ".npz")) as bg:
        span = np.nanmedian(np.ptp(bg["xy"][:, :, 1], axis=1))
    frames = pd.DataFrame(
        [vars(row(folder)) | dict(height_m=scene["height"], height_px=span)]
    )
    views = m.fusion.observations(
        meta, raw, kin, grid, frames, WORK, WORK / "alltracker", ("alltracker",)
    )
    (view,) = views
    keep = (t >= 2) & (t < SECONDS - 2)
    mid = (grid >= 2) & (grid < SECONDS - 2)
    assert view["packs"]["alltracker"][1][mid][:, [j, m.p.INDEX["7490"]]].all()
    frozen, corr = fixed_pose(base, kin, views, grid, folder.name)
    original = m.TRACKING
    try:
        m.TRACKING = WORK / "alltracker"
        parts = m.displacement(meta, base, kin, WORK, frames)
    finally:
        m.TRACKING = original
    assert parts[LUMBAR][1][keep].all()
    gains = pd.read_csv(WORK / "standing/gains.csv", dtype={"sensor": str}).set_index(
        "sensor"
    )
    tilt = m.tilt_values(base, parts, gains.tilt.to_dict())
    reversed_tilt = m.tilt_values(base, parts, (-gains.tilt).to_dict())
    left = np.median(kin["joints"][:, 1] - kin["joints"][:, 2], axis=0)
    left[2] = 0.0
    left /= np.linalg.norm(left)
    ti = t[keep]
    x, acc, g, gyro = truth(ti, a, f, scene["lever"])
    if a:
        np.testing.assert_allclose(fit(ti, x * 1000, f)[:2], [a, 0], atol=1.0e-8)
    sources = [
        ("Body", base, kin[LUMBAR + "_position"] @ left),
        ("Fixed", frozen, m.p.interp(t, grid, corr[:, j]) @ left),
        ("Tilt", tilt, parts[LUMBAR][2][:, 1]),
        ("Inverted", reversed_tilt, parts[LUMBAR][2][:, 1]),
    ]
    for key, trial, path in sources:
        v = trial["sensors"][LUMBAR]["values"]
        rot = Rotation.from_quat(v["Orientation"][keep][:, [1, 2, 3, 0]])
        grav = rot.inv().apply(UP)
        force = v[ACC][keep]
        if traces is not None:
            traces["Reference"] = ti, 1000 * x, centered(acc[:, 1])
            traces[key] = ti, 1000 * centered(path[keep]), centered(force[:, 1])
        amplitude, phase, residual = fit(ti, path[keep] * 1000, f)
        diff = force - acc
        # Projected gravity error and the remaining translational term need
        # not be orthogonal. Neither sum their RMS values nor fit to reference.
        e_g = grav - g
        e_trans = diff - e_g
        rr = np.fft.rfft(residual) / len(residual)
        hz = np.fft.rfftfreq(len(residual), 1 / 128)
        jitter = np.sqrt(2 * np.sum(abs(rr[(hz > 2) & (hz <= 6)]) ** 2))
        fields = dict(
            mm=a,
            hz=f,
            method=key,
            amplitude=amplitude,
            gain=amplitude / a if a else np.nan,
            phase=phase,
            residual=rms(residual),
            jitter=jitter,
            scale=scene["height"] / mesh,
            position_error=1000 * rms(centered(path[keep] - x)),
            acc=rms(centered(diff)),
            raw_acc=rms(diff),
            translation=rms(centered(e_trans)),
            gravity=rms(centered(e_g)),
            gyro=np.degrees(rms(v["Gyroscope"][keep] - gyro)),
            gravity_bias=np.linalg.norm(e_g.mean(0)),
            reference=rms(centered(acc)),
            lateral_r=np.corrcoef(force[:, 1], acc[:, 1])[0, 1] if a else np.nan,
        )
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


def main():
    result = pd.DataFrame([r for case in CASES for r in evaluate(*case)])
    assert len(result) == 4 * len(CASES)
    print(result.round(4).to_string(index=False))
    print(
        result.query("mm>0")
        .groupby("method")
        .median(numeric_only=True)
        .round(5)
        .to_string()
    )
    result.to_json(WORK / "controlled.json", orient="records", indent=2)


if __name__ == "__main__":
    main()
