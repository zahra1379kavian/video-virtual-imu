"""AllTracker torso displacement in the original camera pixels."""
from functools import lru_cache
from pathlib import Path
import sys

import cv2
import numpy as np

from sensor_reconstruction.track_fusion.body_model_enhancement.gvhmr_wimusim.trunk_tracking import trunk_tracking as tracking


SIZE = 256
CONFIDENCE = .1
WINDOW = 16
ITERATIONS = 4


def torso_bands(shape, polygon):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 1)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    y, x = np.nonzero(mask)
    labels = tracking.band_labels(np.column_stack([x, y]), polygon)
    bands = np.zeros((2, *shape), np.uint8)
    for band in range(2):
        keep = labels == band
        bands[band, y[keep], x[keep]] = 255
    return bands


@lru_cache(maxsize=1)
def load_model(repo, checkpoint, device):
    import torch

    sys.path.insert(0, str(Path(repo).resolve()))
    from nets.alltracker import Net

    model = Net(WINDOW, init_weights=False)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model'])
    torch.cuda.set_device(device)
    return model.to(device).eval()


def dense_tracks(model, frames, masks, minimum_points, native=False):
    import torch

    h, w = frames.shape[1:3]
    if native:
        pad = [(0, max(0, SIZE - size)) for size in (h, w)]
        images = np.pad(frames, [(0, 0), *pad, (0, 0)], mode='edge')
        masks = np.pad(masks, [(0, 0), *pad])
        scale = np.ones(2)
    else:
        resolution = (SIZE, SIZE)
        images = np.stack([cv2.resize(frame, resolution) for frame in frames])
        masks = [cv2.resize(mask, resolution, interpolation=cv2.INTER_NEAREST) for mask in masks]
        scale = SIZE / np.array([w, h])
    video = torch.from_numpy(images).permute(0, 3, 1, 2)[None].float()
    with torch.inference_mode():
        flow, confidence, _, _ = model.forward_sliding(video, iters=ITERATIONS)
        flow = flow[0].numpy()
        confidence = confidence[0, :, 1].numpy()
    displacement = np.full((len(frames), 2, 2), np.nan)
    counts = np.zeros((len(frames), 2), np.int32)
    for band, mask in enumerate(masks):
        y, x = np.nonzero(mask)
        if len(x) < minimum_points:
            continue
        points = np.column_stack([x, y])
        for index in range(len(frames)):
            movement = flow[index][:, y, x].T if index else np.zeros_like(points)
            observed = (points + movement) / scale
            visible = confidence[index, y, x] > CONFIDENCE if index else np.ones(len(x), bool)
            valid = visible & np.isfinite(observed).all(1) & (observed >= 0).all(1) & (observed < [w, h]).all(1)
            counts[index, band] = valid.sum()
            if counts[index, band] >= minimum_points:
                displacement[index, band] = np.median(movement[valid], axis=0) / scale
    return displacement, counts


def torso_tracks(model, frames, xy, usable, minimum_points, native=False):
    torso = xy[:, tracking.TORSO]
    good = usable[:, tracking.TORSO].all(1) & np.isfinite(torso).all((1, 2))
    seed = int(np.flatnonzero(good)[0])
    masks = torso_bands(frames.shape[1:3], torso[seed])
    displacement, counts = dense_tracks(model, frames[seed:], masks, minimum_points, native)
    displacement = np.pad(displacement, ((seed, 0), (0, 0), (0, 0)), constant_values=np.nan)
    counts = np.pad(counts, ((seed, 0), (0, 0)))
    return dict(displacement_px=displacement, band_points=counts, query_frame=seed)
