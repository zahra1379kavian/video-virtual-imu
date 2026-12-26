"""Step B. Image motion on every frame (30 Hz, full resolution) of one camera view of one clip.

Two sets of regions are tracked with pyramidal Lucas-Kanade from the previous frame:
  sites     the study's 15 sensor-site patches and 3 background patches, with the study's own code and settings
            (sensor_reconstruction/track_fusion/tracking/shared/tracking.py), so new camera views are measured
            exactly like the cached ones: per frame (shift x, shift y, rotation, scale - 1) of a similarity fit;
  segments  11 whole body segments (head, thorax, pelvis, upper arms, forearms, thighs, shanks) with up to 60-140
            corners each: similarity fit by least squares and by a robust (Cauchy-weighted) fit, a 2x2 affine fit,
            the residual and the lever (root sum of squared distances of the points from their centroid).
Times are on the camera's own clock (frame index / frame rate). No worn data is read.
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from sensor_reconstruction.track_fusion.tracking.shared import tracking as base  # noqa: E402
from sensor_reconstruction.track_fusion.tracking.shared.inputs import PARTS, landmarks, pose, torso_size  # noqa: E402

# name: (keypoints a, keypoints b, start fraction, end fraction, radius as a fraction of trunk length, corners)
SEGMENTS = {
    "head": ([3, 4], [3, 4], 0.0, 0.0, 0.22, 100),
    "thorax": ([5, 6], [11, 12], 0.05, 0.50, 0.30, 140),
    "pelvis": ([5, 6], [11, 12], 0.62, 1.00, 0.27, 140),
    "upperarm_L": ([5], [7], 0.15, 0.85, 0.10, 60), "upperarm_R": ([6], [8], 0.15, 0.85, 0.10, 60),
    "forearm_L": ([7], [9], 0.15, 0.90, 0.08, 60), "forearm_R": ([8], [10], 0.15, 0.90, 0.08, 60),
    "thigh_L": ([11], [13], 0.15, 0.85, 0.14, 100), "thigh_R": ([12], [14], 0.15, 0.85, 0.14, 100),
    "shank_L": ([13], [15], 0.15, 0.90, 0.10, 80), "shank_R": ([14], [16], 0.15, 0.90, 0.10, 80),
}
SEGMENT_NAMES = list(SEGMENTS)
NSEG, NFIT = len(SEGMENTS), 14


def segment_lines(xy):
    """End points (NSEG, 2, 2) of each segment's axis at one frame (NaN where a keypoint is missing)."""
    out = np.full((NSEG, 2, 2), np.nan)
    for k, (a, b, f0, f1, _, _) in enumerate(SEGMENTS.values()):
        pa, pb = landmarks(xy, a), landmarks(xy, b)
        if k == 0 and not np.isfinite(pa).all():
            pa = pb = landmarks(xy, [1, 2]) if np.isfinite(landmarks(xy, [1, 2])).all() else xy[0]
        out[k, 0], out[k, 1] = pa + f0 * (pb - pa), pa + f1 * (pb - pa)
    return out


def seed_segments(image, lines, trunk):
    h, w = image.shape
    points, groups = [], []
    for k, (_, _, _, _, rf, n) in enumerate(SEGMENTS.values()):
        p0, p1 = lines[k]
        if not np.isfinite(lines[k]).all():
            continue
        radius = float(np.clip(trunk * rf, 6, 110))
        lo = np.maximum(np.floor(np.minimum(p0, p1) - radius - 2).astype(int), 1)
        hi = np.minimum(np.ceil(np.maximum(p0, p1) + radius + 2).astype(int), [w - 1, h - 1])
        if hi[0] - lo[0] < 6 or hi[1] - lo[1] < 6:
            continue
        box = image[lo[1]:hi[1], lo[0]:hi[0]]
        mask = np.zeros(box.shape, np.uint8)
        a, b = [tuple(np.round(v - lo).astype(int)) for v in (p0, p1)]
        cv2.line(mask, a, b, 255, max(int(round(2 * radius)), 3))
        corners = cv2.goodFeaturesToTrack(box, n, .01, 4, mask=mask, blockSize=3)
        if corners is not None:
            points.extend(corners[:, 0] + lo)
            groups.extend([k] * len(corners))
    return np.asarray(points, np.float32).reshape(-1, 2), np.asarray(groups, int)


def fit(p, q):
    """Similarity (least squares and robust) and affine fits of the motion p -> q of one region."""
    out = np.full(NFIT, np.nan)
    cp, cq = p.mean(0), q.mean(0)
    dp, dq = p - cp, q - cq
    norm = np.sum(dp * dp)
    out[0:2] = cq - cp
    out[13] = np.sqrt(norm)
    if norm < 40:
        return out
    a = np.sum(dp * dq) / norm
    b = np.sum(dp[:, 0] * dq[:, 1] - dp[:, 1] * dq[:, 0]) / norm
    out[2:4] = np.arctan2(b, a), np.hypot(a, b) - 1
    w = np.ones(len(p))
    for _ in range(4):
        cpw, cqw = w @ p / w.sum(), w @ q / w.sum()
        ep, eq = p - cpw, q - cqw
        nw = w @ np.sum(ep * ep, axis=1)
        aw = w @ np.sum(ep * eq, axis=1) / nw
        bw = w @ (ep[:, 0] * eq[:, 1] - ep[:, 1] * eq[:, 0]) / nw
        res = eq - ep @ np.array([[aw, -bw], [bw, aw]]).T
        r = np.linalg.norm(res, axis=1)
        s = 1.4826 * np.median(r) + 1e-3
        w = 1.0 / (1.0 + (r / (2.5 * s)) ** 2)
    out[4:6] = cqw - cpw
    out[6:8] = np.arctan2(bw, aw), np.hypot(aw, bw) - 1
    try:
        m = np.linalg.lstsq(dp, dq, rcond=None)[0].T
        out[8:12] = m.ravel()
    except np.linalg.LinAlgError:
        pass
    out[12] = np.sqrt(np.mean(r ** 2))
    return out


def track(job):
    """job: dict(view_id, video, pose, cam_start, cam_end, margin, segments, out). Returns (view_id, status)."""
    out = Path(job["out"]) / f"{job['view_id']}.npz"
    if out.exists():
        return job["view_id"], "cached"
    cv2.setNumThreads(1)
    times, xy = pose(job["pose"])
    cap = cv2.VideoCapture(job["video"], cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened():
        return job["view_id"], "decode_open_failed"
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = max(0, int(np.floor((job["cam_start"] - job["margin"]) * fps)))
    last = min(total, int(np.ceil((job["cam_end"] + job["margin"]) * fps)) + 1)
    local = np.arange(first, last) / fps
    if len(local) < 30:
        cap.release()
        return job["view_id"], "no_frames"
    i = np.searchsorted(times, local).clip(1, len(times) - 1)
    near = np.where(np.abs(times[i] - local) < np.abs(times[i - 1] - local), i, i - 1)
    sampled = xy[near].copy()
    sampled[np.abs(times[near] - local) > .7 / fps] = np.nan
    body = torso_size(sampled)
    if np.isfinite(body).sum() < 20:
        cap.release()
        return job["view_id"], "torso_not_seen"
    trunk = np.nanmedian(body)
    if not np.isfinite(trunk) or trunk < 12:
        cap.release()
        return job["view_id"], "no_scaled_torso"
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    background = base.choose_background(sampled[::5], width, height)
    size = len(PARTS) + len(background)
    deltas = np.full((len(local), size, 4), np.nan)
    counts = np.zeros((len(local), size), np.int16)
    seg = np.full((len(local), NSEG, NFIT), np.nan)
    seg_counts = np.zeros((len(local), NSEG), np.int16)
    previous = None
    points, groups = np.empty((0, 2), np.float32), np.empty(0, int)
    spoints, sgroups = np.empty((0, 2), np.float32), np.empty(0, int)
    prev_center, prev_mid = np.full((size, 2), np.nan), np.full((NSEG, 2), np.nan)
    n = 0
    try:
        for j, marks in enumerate(sampled):
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            origin, vectors = base.centers(marks)
            center = np.vstack([origin, background])
            lines = segment_lines(marks)
            mid = lines.mean(1)
            if previous is not None and (len(points) or len(spoints)):
                # the study's site patches, unchanged
                if len(points):
                    shift = np.nan_to_num(center[groups] - prev_center[groups]).clip(-80., 80.)
                    nxt, keep = np.empty_like(points), np.zeros(len(points), bool)
                    for select in [groups < len(PARTS), *[groups == k for k in range(len(PARTS), size)]]:
                        if select.any():
                            nxt[select], keep[select] = base.flow(previous, image, points[select], shift[select])
                    for k in np.unique(groups[keep]):
                        idx = (groups == k) & keep
                        counts[j, k] = idx.sum()
                        if counts[j, k] >= 4 and np.isfinite(center[k]).all():
                            deltas[j, k] = base.rigid_delta(points[idx], nxt[idx], prev_center[k])
                    points, groups = nxt[keep], groups[keep]
                # whole segments
                if len(spoints):
                    shift = np.nan_to_num(mid[sgroups] - prev_mid[sgroups]).clip(-80., 80.)
                    nxt, keep = base.flow(previous, image, spoints, shift)
                    for k in np.unique(sgroups[keep]):
                        idx = (sgroups == k) & keep
                        seg_counts[j, k] = idx.sum()
                        if seg_counts[j, k] >= 8:
                            seg[j, k] = fit(spoints[idx].astype(float), nxt[idx].astype(float))
                    spoints, sgroups = nxt[keep], sgroups[keep]
            scale = body[j] if np.isfinite(body[j]) else trunk
            if j % 5 == 0 or len(points) < 12:
                points, groups = base.seed(image, origin, vectors, scale, background)
            if job["segments"] and (j % 5 == 0 or len(spoints) < 40):
                spoints, sgroups = seed_segments(image, lines, scale)
            previous, prev_center, prev_mid = image, center, mid
    finally:
        cap.release()
    if n < 30:
        return job["view_id"], "short_decode"
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".partial.npz")
    np.savez_compressed(temp, camera_times=local[:n], xy=sampled[:n].astype(np.float32), deltas=deltas[:n].astype(np.float32),
                        counts=counts[:n], seg=seg[:n].astype(np.float32), seg_counts=seg_counts[:n], fps=fps)
    os.replace(temp, out)
    return job["view_id"], "tracked"
