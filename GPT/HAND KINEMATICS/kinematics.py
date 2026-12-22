"""A walking adaptation of KIPS sections 3.1 and 3.2. No pressure decoder."""

import numpy as np
import torch
from torch import nn

WIDTH = 64
STRIDE = 32
OFF, BEFORE, STILL, AFTER = range(4)
# Keep the parameter count fixed when ablating the inputs.
CHANNELS = {"binary": 2, "foot": 2, "pose": 2 + 6 + 18, "kinematics": 2 + 6 + 5 * 18}


def observations(times, joints, right, foot):
    """Express transport in the current heading and legs relative to the pelvis.

    SMPL-X world coordinates use z up. Reflect right-sided examples and put
    the target leg first. The two foot channels are scalar magnitudes.
    """
    t = np.asarray(times, float)
    if len(t) < 3 or np.any(np.diff(t) <= 0) or not np.isfinite(t).all():
        raise ValueError("Expected increasing timestamps")
    left = joints[:, 1] - joints[:, 2]
    left[:, 2] = 0
    width = np.linalg.norm(left, axis=1, keepdims=True)
    if np.any(width < 1e-5):
        raise ValueError("Cannot determine pelvis heading")
    left /= width
    up = np.broadcast_to([0, 0, 1.0], left.shape)
    frame = np.stack([np.cross(left, up), -left if right else left, up], axis=2)
    leg = [2, 5, 8, 11] if right else [1, 4, 7, 10]
    other = [4, 7, 10] if right else [5, 8, 11]
    lengths = np.linalg.norm(np.diff(joints[:, leg[:3]], axis=1), axis=2)
    scale = np.median(lengths.sum(axis=1))
    if scale < 1e-5:
        raise ValueError("Degenerate leg")
    root = joints[:, 0]
    relative = (joints[:, leg[1:] + other] - root[:, None]) @ frame / scale
    d = relative.reshape(len(t), -1)
    v = np.gradient(d, t, axis=0)
    a = np.gradient(v, t, axis=0)
    root_v = np.gradient(root, t, axis=0)
    root_a = np.gradient(root_v, t, axis=0)
    transport = np.stack([root_v, root_a], axis=1) @ frame
    x = np.column_stack(
        [
            foot,
            transport.reshape(len(t), 6),
            d,
            v,
            a,
            np.diff(v, axis=0, prepend=v[:1]),
            np.diff(a, axis=0, prepend=a[:1]),
        ]
    )
    if not np.isfinite(x).all():
        raise ValueError("Non-finite kinematics")
    return x.astype(np.float32)


def phases(mask, radius=3):
    """Label the nearest three model ticks before/after each still interval."""
    labels = np.where(mask, STILL, OFF)
    for k in range(1, radius + 1):
        labels[k:][(labels[k:] == OFF) & mask[:-k]] = AFTER
        labels[:-k][(labels[:-k] == OFF) & mask[k:]] = BEFORE
    return labels


def transitions(sequences):
    # KIPS Eq. 13 with one extra edge, AFTER -> BEFORE for short swing gaps.
    allowed = np.array([[1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 1, 1], [1, 1, 0, 1]])
    counts = np.ones((4, 4))
    for labels in sequences:
        np.add.at(counts, (labels[:-1], labels[1:]), 1)
    counts *= allowed
    return counts / counts.sum(axis=1, keepdims=True)


def forward(emission, matrix):
    """KIPS Eq. 14 with a fresh, uniform initial prior for each foot clip."""
    posterior = np.empty_like(emission, dtype=float)
    posterior[0] = emission[0]
    for i in range(1, len(emission)):
        p = (posterior[i - 1] @ matrix) * emission[i]
        posterior[i] = p / p.sum()
    return posterior


def windows(n):
    if n < WIDTH:
        raise ValueError("Need at least 64 model samples")
    starts = np.arange(0, n - WIDTH + 1, STRIDE)
    if starts[-1] != n - WIDTH:
        starts = np.append(starts, n - WIDTH)
    return starts[:, None] + np.arange(WIDTH)


def merge(n, predictions):
    index = windows(n)
    sums = np.zeros((n, 4))
    np.add.at(sums, index, predictions)
    return sums / np.bincount(index.ravel())[:, None]


class PhaseModel(nn.Module):
    def __init__(self, binary=False):
        super().__init__()
        self.binary = binary
        self.encoder = nn.GRU(
            CHANNELS["kinematics"], 32, batch_first=True, bidirectional=True
        )
        self.readout = nn.Linear(64, 4)

    def forward(self, x):
        logits = self.readout(self.encoder(x)[0])
        if self.binary:
            # Retain exactly the same initial weights for OFF and STILL.
            logits[..., [BEFORE, AFTER]] = -torch.inf
        return logits


def fit_predict(train_x, train_y, test_x, mode, seed, device, epochs=8):
    """All arrays are lists of individual foot sequences. No test labels."""
    torch.manual_seed(seed)
    pool = np.concatenate(train_x).astype(float)
    center, scale = pool.mean(axis=0), pool.std(axis=0).clip(min=1e-5)

    def inputs(clips):
        xs = []
        for x in clips:
            z = ((x - center) / scale).clip(-6, 6)
            z[:, CHANNELS[mode] :] = 0
            xs.append(z[windows(len(x))])
        return torch.as_tensor(np.concatenate(xs), device=device, dtype=torch.float32)

    x = inputs(train_x)
    y = torch.as_tensor(
        np.concatenate([a[windows(len(a))] for a in train_y]),
        device=device,
        dtype=torch.long,
    )
    if mode == "binary":
        y = y.masked_fill(y != STILL, OFF)
    model = PhaseModel(binary=mode == "binary").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    for _ in range(epochs):
        for ids in torch.randperm(len(y), device=device).split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[ids])
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, 4), y[ids].reshape(-1)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        probabilities = torch.cat(
            [model(b).softmax(-1) for b in inputs(test_x).split(256)]
        )
        batches = np.split(
            probabilities.cpu().numpy(),
            np.cumsum([len(windows(len(a))) for a in test_x])[:-1],
        )
    return [merge(len(a), pred) for a, pred in zip(test_x, batches, strict=True)]
