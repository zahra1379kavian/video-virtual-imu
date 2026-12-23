"""Independent geometry, signal, coverage and reproducibility checks."""

import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import h5py
from scipy.spatial.transform import Rotation
from paths import WORK, SMPL
from sensor_reconstruction import virtual_imu
from conditions import CASES, TIMES, FPS
from controlled import fit, truth, UP, m
import standing_calibration as s


def check(folder, a, f):
    h = json.loads((folder / "scene.json").read_text())["lever"]
    t = np.linspace(0, 4, 4001)
    x, force, grav, rate = truth(t, a, f, h)
    # Differentiate a rotating lever numerically, then express it in sensor axes.
    rot = Rotation.from_euler("x", np.arcsin(a * 0.001 * np.sin(2 * np.pi * f * t) / h))
    pts = rot.apply([0.0, 0.0, h])
    np.testing.assert_allclose(pts[:, 1], x, atol=1e-10)
    np.testing.assert_allclose(
        rot.apply(grav), np.broadcast_to(UP, grav.shape), atol=1e-10
    )
    np.testing.assert_allclose(
        np.diff(pts, n=2, axis=0) * 1.0e6, (rot.apply(force) - UP)[1:-1], atol=2.0e-5
    )
    np.testing.assert_allclose(
        (rot[:-2].inv() * rot[2:]).as_rotvec() * 500, rate[1:-1], atol=4.0e-6
    )
    # Use decoded pixel color only for a direction check, never for reconstruction.
    with h5py.File(folder / "pose.h5") as file:
        xy = file["keypoints/clean_xy"][:, :23]
        assert np.isfinite(xy).all() and np.median(xy[:, 5, 0] - xy[:, 6, 0]) > 0
    cap = cv2.VideoCapture(str(folder / "input.mp4"))
    assert cap.get(cv2.CAP_PROP_FPS) == FPS
    cx = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        stripe = img[267:308, 350:610].astype(float)
        weights = np.maximum(0, stripe[:, :, 0] - stripe[:, :, 2] - 20).sum(0)
        cx.append(weights @ np.arange(len(weights)) / weights.sum())
    cap.release()
    assert len(cx) == len(TIMES)
    if a:
        amplitude, phase, _ = fit(TIMES, np.array(cx), f)
        assert abs(phase) < 25 and 0.25 < amplitude / a < 0.5
    with np.load(WORK / "alltracker" / (folder.name + ".npz")) as tracks:
        np.testing.assert_allclose(tracks["times"], TIMES[::3])
    return dict(frames=len(cx), mm=a, hz=f)


def main():
    cv2.setNumThreads(1)
    cases = [check(*case) for case in CASES]
    files = [
        *Path(__file__).parent.glob("*.py"),
        SMPL,
        Path(m.__file__),
        Path(s.__file__),
        Path(s.f.__file__),
        Path(m.p.__file__),
        Path(m.fusion.__file__),
        m.p.EXT / "motion.py",
        m.p.EXT / "multisite_tracking/tracking.py",
        m.p.EXT / "walking_reconstruction/tracking.py",
        m.p.EXT / "walking_reconstruction/walking.py",
        m.p.EXT / "shared/evaluation.py",
        Path(m.extractor.__file__),
        m.OUT / "calibration.csv",
        s.f.WORK / "body_tilt_calibration.csv",
        m.OUT / "virtual_imu_catalog.csv",
        m.OUT / "routes.csv.gz",
        s.REFERENCE,
        Path(virtual_imu.__file__),
        WORK / "standing/standing_calibration.csv",
        WORK / "standing/paired_intervals.csv",
        WORK / "standing/gains.csv",
        WORK / "standing/spectra.pkl",
        WORK / "controlled.json",
    ]
    files.extend(
        path
        for folder, _, _ in CASES
        for path in (
            folder / "input.mp4",
            folder / "timing.npz",
            folder / "motion.pt",
            folder / "simulation/kinematics.npz",
            WORK / "alltracker" / (folder.name + ".npz"),
        )
    )
    files += list((Path.home() / ".cache/fall_pose_models").glob("rtmw*.pth"))
    files.append(m.STORAGE / "upstream/checkpoints/alltracker.pth")
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    result = dict(cases=cases, device="Linux CPU (cached video inference)", hashes=hashes)
    (WORK / "checks.json").write_text(json.dumps(result, indent=2))
    print("Passed", len(cases), "clips,", sum(c["frames"] for c in cases), "frames")


if __name__ == "__main__":
    main()
