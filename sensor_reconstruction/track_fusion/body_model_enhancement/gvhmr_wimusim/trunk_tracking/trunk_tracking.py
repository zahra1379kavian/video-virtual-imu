"""Full-resolution torso tracking; no recorded IMU enters either tracker."""
import av
import cv2
import h5py
import numpy as np


TORSO = [5, 6, 12, 11]


def load_pose(path):
    with h5py.File(path) as handle:
        return handle['timestamps'][:], handle['keypoints/clean_xy'][:], handle['flags/usable_raw'][:]


def read_clip(row, rgb=False):
    pose_times, xy, usable = load_pose(row['pose'])
    selected = (pose_times >= row['camera_start_s']) & (pose_times <= row['camera_end_s'])
    torso = xy[selected][:, TORSO]
    good = usable[selected][:, TORSO].all(1) & np.isfinite(torso).all((1, 2))
    if not good.any():
        raise ValueError('No usable torso in the paired interval')
    extent = torso[good].reshape(-1, 2)
    lower = np.floor(extent.min(0) - 32).astype(int).clip(0)
    upper = np.ceil(extent.max(0) + 32).astype(int)
    frames, times, indices = [], [], []
    tolerance = .51 * np.median(np.diff(pose_times))
    with av.open(row['source_video']) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        upper = np.minimum(upper, [stream.width, stream.height])
        container.seek(int(max(0, row['camera_start_s'] - 1) / float(stream.time_base)), stream=stream)
        for frame in container.decode(stream):
            stamp = float(frame.pts * frame.time_base)
            if stamp < row['camera_start_s'] - 1e-8:
                continue
            if stamp > row['camera_end_s'] + 1e-8:
                break
            index = np.searchsorted(pose_times, stamp)
            candidates = np.clip([index - 1, index], 0, len(pose_times) - 1)
            index = candidates[np.argmin(abs(pose_times[candidates] - stamp))]
            if abs(pose_times[index] - stamp) > tolerance:
                raise ValueError('Decoded PTS does not match the pose clock')
            image = frame.to_ndarray(format='rgb24' if rgb else 'gray')
            frames.append(image[lower[1]:upper[1], lower[0]:upper[0]].copy())
            times.append(stamp)
            indices.append(index)
    times = np.asarray(times)
    if len(times) < 300 or np.any(np.diff(times) <= 0):
        raise ValueError('Paired view has fewer than 300 frames or nonmonotone PTS')
    coverage = (times[-1] - times[0]) / (row['paired_end_s'] - row['paired_start_s'])
    boundary_gap = max(times[0] - row['camera_start_s'], row['camera_end_s'] - times[-1])
    if coverage < .95 or np.max(np.diff(times)) > .12 or boundary_gap > .05:
        raise ValueError('Paired view has insufficient coverage or a decoded gap above 0.12 s')
    return np.stack(frames), times, xy[indices] - lower, usable[indices], lower, coverage


def band_labels(points, polygon):
    shoulder = polygon[:2].mean(0)
    pelvis = polygon[2:].mean(0)
    axis = pelvis - shoulder
    fraction = (points - shoulder) @ axis / np.dot(axis, axis)
    return np.where(fraction <= .35, 0, np.where(fraction >= .65, 1, -1))


def seed_corners(gray, polygon, settings):
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 255)
    points = cv2.goodFeaturesToTrack(gray, settings['corners'], settings['quality_level'], settings['min_distance_px'], mask=mask, blockSize=3)
    if points is None:
        return np.empty((0, 2), np.float32), np.empty(0, int)
    points = points[:, 0]
    return points, band_labels(points, polygon)


def lk_tracks(frames, times, xy, usable, settings):
    displacement = np.full((len(times), 2, 2), np.nan)
    counts = np.zeros((len(times), 2), int)
    attempted = np.zeros(len(times), int)
    accepted = np.zeros(len(times), int)
    reseeded = np.zeros(len(times), bool)
    cumulative = np.zeros((2, 2))
    points, labels = np.empty((0, 2), np.float32), np.empty(0, int)
    last_seed = -np.inf
    parameters = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    for index, gray in enumerate(frames):
        if index and len(points):
            attempted[index] = len(points)
            forward, status, _ = cv2.calcOpticalFlowPyrLK(frames[index - 1], gray, points[:, None], None, **parameters)
            backward, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, frames[index - 1], forward, None, **parameters)
            forward, backward = forward[:, 0], backward[:, 0]
            valid = status[:, 0].astype(bool) & reverse[:, 0].astype(bool) & (np.linalg.norm(backward - points, axis=1) < settings['fb_threshold_px'])
            valid &= np.isfinite(forward).all(1) & (forward[:, 0] >= 0) & (forward[:, 0] < gray.shape[1]) & (forward[:, 1] >= 0) & (forward[:, 1] < gray.shape[0])
            accepted[index] = valid.sum()
            for band in range(2):
                selected = valid & (labels == band)
                counts[index, band] = selected.sum()
                if counts[index, band] >= settings['minimum_band_points']:
                    cumulative[band] += np.median(forward[selected] - points[selected], axis=0)
                    displacement[index, band] = cumulative[band]
            points, labels = forward[valid], labels[valid]
        good = usable[index, TORSO].all() and np.isfinite(xy[index, TORSO]).all()
        if good and (times[index] - last_seed >= settings['reseed_seconds'] or len(points) < settings['minimum_band_points'] * 2):
            points, labels = seed_corners(gray, xy[index, TORSO], settings)
            last_seed = times[index]
            reseeded[index] = True
            if index == 0:
                displacement[index] = 0
                counts[index] = [(labels == band).sum() for band in range(2)]
    return dict(displacement_px=displacement, band_points=counts, attempted_points=attempted, accepted_points=accepted, reseeded=reseeded)


def cotracker_tracks(frames, xy, usable, predictor, device, settings):
    import torch

    valid = usable[:, TORSO].all(1) & np.isfinite(xy[:, TORSO]).all((1, 2))
    query_frame = int(np.flatnonzero(valid)[0])
    polygon = xy[query_frame, TORSO]
    lower, upper = polygon.min(0), polygon.max(0)
    grid_x, grid_y = np.meshgrid(np.linspace(lower[0], upper[0], 20), np.linspace(lower[1], upper[1], 20))
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()]).astype(np.float32)
    labels = band_labels(points, polygon)
    # A fixed native torso crop preserves torso pixels before the model's standard 384 x 512 resize.
    shape = predictor.interp_shape
    resized = np.stack([cv2.resize(frame, (shape[1], shape[0])) for frame in frames])
    scale = np.array([(shape[1] - 1) / (frames.shape[2] - 1), (shape[0] - 1) / (frames.shape[1] - 1)])
    tracks = np.full((len(frames), len(points), 2), np.nan)
    visible = np.zeros((len(frames), len(points)), bool)
    chunk_size = settings['cotracker_frames'] or len(frames)
    current = points.copy()
    chunk_starts = []
    alive = np.ones(len(points), bool)
    with torch.inference_mode():
        for start in range(query_frame, len(frames) - 1, chunk_size - 1):
            end = min(len(frames), start + chunk_size)
            video = torch.from_numpy(resized[start:end]).permute(0, 3, 1, 2)[None].to(device=device, dtype=torch.float32)
            queries = np.column_stack([np.zeros(len(points)), current * scale]).astype(np.float32)
            chunk_tracks, chunk_visible = predictor(video, queries=torch.from_numpy(queries)[None].to(device))
            chunk_tracks = chunk_tracks[0].cpu().numpy() / scale
            chunk_visible = chunk_visible[0].cpu().numpy()
            tracks[start:end] = chunk_tracks
            visible[start:end] = chunk_visible & alive
            alive &= chunk_visible[-1]
            current = chunk_tracks[-1]
            chunk_starts.append(start)
            del video, chunk_tracks, chunk_visible
    displacement = np.full((len(frames), 2, 2), np.nan)
    counts = np.zeros((len(frames), 2), int)
    # Fixed-query displacements avoid changes in the visible set moving the band centre.
    for index in range(len(frames)):
        for band in range(2):
            selected = visible[index] & (labels == band)
            counts[index, band] = selected.sum()
            if counts[index, band] >= settings['minimum_band_points']:
                displacement[index, band] = np.median(tracks[index, selected] - points[selected], axis=0)
    return dict(displacement_px=displacement, band_points=counts, point_tracks_px=tracks, visibility=visible, query_points_px=points, query_frame=query_frame, chunk_starts=np.array(chunk_starts))
