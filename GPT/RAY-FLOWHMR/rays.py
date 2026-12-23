"""Offline, video-only depth corrections on the existing WIMUSim trajectories."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass(frozen=True)
class Camera:
    rotation: np.ndarray  # world to camera
    center: np.ndarray  # world coordinates
    K: np.ndarray

    def project(self, points):
        q = (points - self.center) @ self.rotation.T
        if np.any(q[..., 2] <= 0):
            raise ValueError("Point behind the camera")
        p = q @ self.K.T
        return p[..., :2] / p[..., 2:]


def intrinsics(width=2688, height=1520):
    """Full-frame resolution from the report and camera_geometry's diagonal focal length."""
    f = np.hypot(width, height)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def fit_camera(joints, pixels, K):
    """Fit a static perspective camera and check it on every third frame.

    Expects matching [shoulders, elbows, wrists, hips, knees, ankles] pairs.
    Uses no IMU observations. Failure returns no camera, never an invented ray.
    """
    ok = np.isfinite(pixels).all(-1) & np.isfinite(joints).all(-1)
    held = (np.arange(len(ok)) % 3 == 1)[:, None]
    train, test = ok & ~held, ok & held
    torso = pixels[:, :2] - pixels[:, 6:8]
    spans = np.linalg.norm(torso[train[:, :2] & train[:, 6:8]], axis=-1)
    if len(spans) < 6 or train.sum() < 60 or test.sum() < 15:
        return None, np.nan
    scale = float(np.median(spans))
    if scale < 10:
        return None, np.nan
    x, y = joints[train].astype(float), pixels[train].astype(float)
    cv2.setRNGSeed(40758)
    try:
        found, rot, trans, idx = cv2.solvePnPRansac(
            x, y, K, None, flags=cv2.SOLVEPNP_EPNP, iterationsCount=150,
            reprojectionError=max(6, 0.25 * scale),
        )
        if not found or len(idx) < max(24, 0.35 * len(x)):
            return None, np.nan
        idx = idx.ravel()
        rot, trans = cv2.solvePnPRefineLM(x[idx], y[idx], K, None, rot, trans)
        R = cv2.Rodrigues(rot)[0]
    except cv2.error:
        return None, np.nan
    camera = Camera(R, -R.T @ trans.ravel(), K)
    if not np.isfinite(camera.center).all() or np.min((joints[ok] - camera.center) @ R[2]) <= 0:
        return None, np.nan
    residual = np.linalg.norm(camera.project(joints[test]) - pixels[test], axis=-1)
    error = float(np.median(residual))
    return (camera if error <= 0.42 * scale else None), error


def smooth_delta(x, fs, hz):
    """Low-pass residual with a quarter-second odd extension at either end."""
    sos = butter(4, hz, fs=fs, output="sos")
    return sosfiltfilt(sos, x, axis=0, padlen=min(round(fs / 4), len(x) - 1)) - x


def along_ray(x, delta, center):
    """Closest point to x + delta on the line through the camera and x, minus x."""
    r = x - center
    den = np.sum(r * r, axis=-1, keepdims=True)
    if np.any(den < 1e-12):
        raise ValueError("Undefined camera ray")
    fraction = np.sum(r * delta, axis=-1, keepdims=True) / den
    if np.any(fraction <= -1):
        raise ValueError("Depth must stay positive")
    return fraction * r


def corrections(sites, root, camera, fs, hz):
    """Return world displacement changes, each with shape [time, 15, 3]."""
    all_xyz = smooth_delta(sites, fs, hz)
    depth = along_ray(sites, all_xyz, camera.center)
    root_xyz = smooth_delta(root, fs, hz)
    root_depth = along_ray(root, root_xyz, camera.center)
    # A one-dimensional control without a camera. Use the direction in which
    # the pelvis covers most distance, ignoring vertical displacement.
    xy = root[:, :2] - root[:, :2].mean(axis=0)
    axis = np.r_[np.linalg.eigh(xy.T @ xy)[1][:, -1], 0.0]
    return {
        "ray": depth,
        "travel": (all_xyz @ axis)[..., None] * axis,
        "transverse": all_xyz - depth,
        "xyz": all_xyz,
        "root_ray": np.broadcast_to(root_depth[:, None], sites.shape),
        "root_xyz": np.broadcast_to(root_xyz[:, None], sites.shape),
    }


def acceleration(x, fs):
    """WIMUSim takes two successive centered differences on the native clock."""
    return np.gradient(np.gradient(x, axis=0), axis=0) * fs**2
