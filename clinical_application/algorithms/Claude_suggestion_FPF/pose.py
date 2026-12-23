"""Stored 2D video keypoints -> input windows of the frozen pose encoder (MotionBERT).

Reads video keypoints only. No worn-sensor file and no fall label is opened.
"""
from functools import partial
from pathlib import Path

import h5py
import numpy as np
import torch

from .paths import PREPROCESSED
from .third_party.motionbert_dstformer import DSTformer

CHECKPOINT = Path('/Data/zkavian/unimts_task_probe/motionbert/MB_release_latest_epoch.bin')
FOLDERS = {'walking': 'walking', 'turn_360': '360_turn', 'sit_to_stand': 'sit_to_stand', 'tug': 'tug', 'sway_eyes_open': 'sway_open', 'sway_eyes_closed': 'sway_close'}
CAMERAS = ['ch1', 'ch2', 'ch3', 'ch4', 'ch5']
FRAMES = 243          # the clip length MotionBERT was pre-trained with
MINIMUM_USABLE = .85  # pre-training hid about 15 % of the joints; frames and windows with more missing are not used
GAP = 15              # a visible stretch ends when the next seen frame is more than 15 frames (0.5 s) later
SHORTEST = 90         # frames (3 s): shorter stretches are not used


def coco_to_h36m(x):
    """The conversion of the MotionBERT release (lib/data/dataset_action.py), for (frames, 17, channels)."""
    y = np.zeros_like(x)
    y[:, 0] = (x[:, 11] + x[:, 12]) * .5
    y[:, 1], y[:, 2], y[:, 3] = x[:, 12], x[:, 14], x[:, 16]
    y[:, 4], y[:, 5], y[:, 6] = x[:, 11], x[:, 13], x[:, 15]
    y[:, 8] = (x[:, 5] + x[:, 6]) * .5
    y[:, 7] = (y[:, 0] + y[:, 8]) * .5
    y[:, 9] = x[:, 0]
    y[:, 10] = (x[:, 1] + x[:, 2]) * .5
    y[:, 11], y[:, 12], y[:, 13] = x[:, 5], x[:, 7], x[:, 9]
    y[:, 14], y[:, 15], y[:, 16] = x[:, 6], x[:, 8], x[:, 10]
    return y


def crop_scale(motion):
    """Person-centred scaling to [-1, 1] over one window (crop_scale of the release, scale 1)."""
    seen = motion[motion[..., 2] != 0][:, :2]
    if len(seen) < 4:
        return np.zeros_like(motion)
    low, high = seen.min(0), seen.max(0)
    scale = max(high - low)
    if scale == 0:
        return np.zeros_like(motion)
    result = motion.copy()
    result[..., :2] = ((motion[..., :2] - (low + high - scale) / 2) / scale - .5) * 2
    result[..., :2] = np.clip(result[..., :2], -1, 1)
    result[motion[..., 2] == 0] = 0
    return result


def read_keypoints(path):
    with h5py.File(path) as source:
        xy = source['keypoints/clean_xy'][:, :17].astype(np.float64)
        usable = source['flags/usable_raw'][:, :17] & np.isfinite(xy).all(-1) & (source['track_id'][:] >= 0)[:, None]
        times = source['timestamps'][:]
    full = np.concatenate([np.where(usable[..., None], xy, 0.), usable[..., None].astype(float)], axis=-1)
    body = coco_to_h36m(full)
    # a combined joint is usable only when all its parts are
    parts = {0: [11, 12], 8: [5, 6], 7: [5, 6, 11, 12], 10: [1, 2]}
    confidence = coco_to_h36m(usable[..., None].astype(float))[..., 0]
    for joint, members in parts.items():
        confidence[:, joint] = usable[:, members].all(1)
    body[..., 2] = (confidence >= 1).astype(float)
    body[body[..., 2] == 0] = 0
    return times, body


def visible_runs(body):
    """Stretches of frames in which the person is seen: at least 15 of the 17 joints usable.

    Gaps of under half a second inside a stretch are kept (their joints stay zero, as hidden
    frames were in pre-training). Stretches under three seconds are not used.
    """
    seen = body[..., 2].mean(1) >= MINIMUM_USABLE
    if not seen.any():
        return []
    index = np.flatnonzero(seen)
    breaks = np.flatnonzero(np.diff(index) > GAP) + 1
    runs = [(part[0], part[-1] + 1) for part in np.split(index, breaks)]
    return [(start, stop) for start, stop in runs if stop - start >= SHORTEST]


def windows(body):
    """Windows of at most 243 frames inside the visible stretches; a tail gets one window that ends with the stretch."""
    pieces = []
    for start, stop in visible_runs(body):
        length = stop - start
        starts = list(range(start, start + max(length - FRAMES, 0) + 1, FRAMES))
        if length > FRAMES and length % FRAMES:
            starts.append(stop - FRAMES)
        for first in starts:
            piece = body[first:min(first + FRAMES, stop)]
            if piece[..., 2].mean() >= MINIMUM_USABLE:
                pieces.append(crop_scale(piece))
    return pieces


def load_encoder(device):
    state = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)['model_pos']
    state = {name.removeprefix('module.'): value for name, value in state.items()}
    model = DSTformer(dim_in=3, dim_out=3, dim_feat=512, dim_rep=512, depth=5, num_heads=8, mlp_ratio=2, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), maxlen=243, num_joints=17)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def embed(model, pieces):
    device = next(model.parameters()).device
    out = []
    with torch.inference_mode():
        for piece in pieces:
            x = torch.from_numpy(piece[None].astype(np.float32)).to(device)
            out.append(model.get_representation(x).mean((1, 2))[0].cpu().numpy())   # mean over frames and joints
    return np.stack(out) if out else np.empty((0, 512))
