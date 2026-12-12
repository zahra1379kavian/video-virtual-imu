"""Select participant intervals using same-camera OSNet appearance references."""

import json

import av
import cv2
import numpy as np

from pose_outputs import pending_path


SELECTION_VERSION = "osnet-same-camera-intervals-v1"
REFERENCE_TASKS = ["sway_open", "sway_close", "360_turn", "sit_to_stand", "tug", "walking"]


def appearance_samples(folder, video, timestamps, tracks, model, digest):
    stat = video.stat()
    signature = dict(tracks_sha256=digest, video=str(video.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns, reid_sha256=model.weights_sha256, sampling_seconds=2)
    path = folder / "appearance_features.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as stored:
            if json.loads(str(stored["signature"])) == signature:
                return {name: stored[name] for name in ["frames", "track_ids", "boxes", "features"]}
    by_id, requests = {}, {}
    for frame, items in enumerate(tracks):
        for item in items:
            by_id.setdefault(int(item[4]), []).append((frame, item[:4]))
    for track_id, items in by_id.items():
        sample_times = np.arange(timestamps[items[0][0]], timestamps[items[-1][0]], 2)
        times = timestamps[[item[0] for item in items]]
        indices = np.unique(np.r_[np.searchsorted(times, sample_times), np.linspace(0, len(items) - 1, 5).astype(int)])
        for index in indices:
            frame, box = items[min(int(index), len(items) - 1)]
            requests.setdefault(frame, []).append((track_id, box))
    frames, ids, boxes, features = [], [], [], []
    cap = cv2.VideoCapture(str(video))
    try:
        for frame, items in sorted(requests.items()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = cap.read()
            if not ok:
                with av.open(str(video)) as container:
                    image = next((decoded.to_ndarray(format="bgr24") for index, decoded in enumerate(container.decode(video=0)) if index == frame), None)
                if image is None:
                    raise RuntimeError(f"Cannot sample {video}, frame {frame}")
            valid = []
            for track_id, box in items:
                clipped = np.clip(box, [0, 0, 0, 0], [image.shape[1] - 1, image.shape[0] - 1, image.shape[1] - 1, image.shape[0] - 1])
                if np.all(clipped[2:] - clipped[:2] >= 2):
                    valid.append((track_id, clipped))
            if not valid:
                continue
            batch = np.asarray(model.get_features(np.asarray([box for _, box in valid], dtype=np.float32), image), dtype=np.float32)
            batch /= np.maximum(np.linalg.norm(batch, axis=1, keepdims=True), 1e-9)
            for (track_id, box), feature in zip(valid, batch):
                if np.all(np.isfinite(feature)) and np.linalg.norm(feature) > .5:
                    frames.append(frame)
                    ids.append(track_id)
                    boxes.append(box)
                    features.append(feature)
    finally:
        cap.release()
    if not features:
        raise RuntimeError(f"No usable participant appearance samples in {folder}")
    samples = dict(frames=np.asarray(frames), track_ids=np.asarray(ids), boxes=np.asarray(boxes), features=np.asarray(features))
    with pending_path(folder, path.name).open("wb") as handle:
        np.savez_compressed(handle, signature=json.dumps(signature, sort_keys=True), **samples)
    pending_path(folder, path.name).replace(path)
    return samples


def box_iou(first, second):
    intersection = np.maximum(np.minimum(first[2:], second[2:]) - np.maximum(first[:2], second[:2]), 0).prod()
    union = (first[2:] - first[:2]).prod() + (second[2:] - second[:2]).prod() - intersection
    return float(intersection / max(float(union), 1e-9))


def participant_reference(samples, tracks, width, height, reviewed_rows=None):
    positive = np.zeros(len(samples["frames"]), dtype=bool)
    for row in reviewed_rows or []:
        positive |= (samples["track_ids"] == int(row["track_id"])) & (samples["frames"] >= int(row["start_frame"])) & (samples["frames"] <= int(row["end_frame"]))
    method, dominance = "reviewed_tracklets", None
    if not positive.any():
        ranked = []
        for track_id in np.unique(samples["track_ids"]):
            boxes = samples["boxes"][samples["track_ids"] == track_id]
            size = boxes[:, 2:] - boxes[:, :2]
            upright = np.mean(size[:, 0] / size[:, 1] <= .8)
            inside = np.mean((boxes[:, 0] > 4) & (boxes[:, 1] > 4) & (boxes[:, 2] < width - 4) & (boxes[:, 3] < height - 4))
            frames = sum(np.any(items[:, 4] == track_id) for items in tracks)
            score = frames * float(np.median(size[:, 1])) ** 2 * (.3 + .7 * upright) * (.3 + .7 * inside)
            ranked.append((score, int(track_id)))
        ranked.sort(reverse=True)
        positive = samples["track_ids"] == ranked[0][1]
        dominance = ranked[0][0] / max(ranked[1][0], 1e-9) if len(ranked) > 1 else None
        method = "dominant_standing_track"
    indices = np.flatnonzero(positive)
    indices = indices[np.linspace(0, len(indices) - 1, min(24, len(indices))).astype(int)]
    gallery = samples["features"][indices]
    positive_ids = set(map(int, samples["track_ids"][positive]))
    negatives = []
    for index in np.flatnonzero(~positive):
        frame = int(samples["frames"][index])
        selected = [item[:4] for item in tracks[frame] if int(item[4]) in positive_ids]
        if selected and max(box_iou(samples["boxes"][index], box) for box in selected) < .15 and np.max(gallery @ samples["features"][index]) < .8:
            negatives.append(index)
    negative_gallery = []
    for track_id in np.unique(samples["track_ids"][negatives]):
        indices = [index for index in negatives if samples["track_ids"][index] == track_id]
        negative_gallery.extend(samples["features"][indices][np.linspace(0, len(indices) - 1, min(12, len(indices))).astype(int)])
    reference = dict(features=gallery, negatives=np.asarray(negative_gallery), height=float(np.median(samples["boxes"][positive, 3] - samples["boxes"][positive, 1])))
    reference["details"] = dict(method=method, track_ids=sorted(positive_ids), dominance_ratio=dominance, manually_reviewed=method == "reviewed_tracklets")
    return reference


def participant_intervals(timestamps, tracks, samples, reference):
    similarities = np.max(samples["features"] @ reference["features"].T, axis=1)
    negatives = np.max(samples["features"] @ reference["negatives"].T, axis=1) if len(reference["negatives"]) else np.zeros(len(similarities))
    by_id = {}
    for frame, items in enumerate(tracks):
        for item in items:
            by_id.setdefault(int(item[4]), []).append((frame, item))
    chosen = np.full(len(tracks), -1, dtype=int)
    candidates = [[] for _ in tracks]
    details = []
    for track_id, items in sorted(by_id.items()):
        mask = samples["track_ids"] == track_id
        if not mask.any():
            continue
        frames = np.asarray([frame for frame, _ in items])
        positive = np.interp(timestamps[frames], timestamps[samples["frames"][mask]], similarities[mask])
        negative = np.interp(timestamps[frames], timestamps[samples["frames"][mask]], negatives[mask])
        valid = (positive >= .58) & (positive - negative >= .04)
        for (frame, item), score, accepted in zip(items, positive, valid):
            if accepted and item[3] - item[1] >= .12 * reference["height"]:
                candidates[frame].append((float(score), track_id, item[:4]))
        details.append(dict(track_id=track_id, frames=len(items), mean_similarity=float(similarities[mask].mean()), lowest_similarity=float(similarities[mask].min()), highest_similarity=float(similarities[mask].max()), mean_other_person_similarity=float(negatives[mask].mean())))
    for frame, items in enumerate(candidates):
        if not items:
            continue
        items.sort(key=lambda item: (-item[0], item[1]))
        score, track_id, box = items[0]
        ambiguous = any(score - other_score < .04 and box_iou(box, other_box) < .3 for other_score, _, other_box in items[1:])
        if not ambiguous:
            chosen[frame] = track_id
    available = np.asarray([bool(len(items)) for items in tracks])
    report = dict(version=SELECTION_VERSION, model="OSNet x0.25 MSMT17", reference=reference["details"], minimum_similarity=.58, minimum_identity_margin=.04, sampling_seconds=2, total_frames=len(tracks), selected_frames=int(np.sum(chosen >= 0)), uncertain_frames=int(np.sum(available & (chosen < 0))), no_track_frames=int(np.sum(~available)), candidates=details, manually_reviewed=False)
    return chosen, report
