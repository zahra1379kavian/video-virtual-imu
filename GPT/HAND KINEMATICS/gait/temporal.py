"""Detect terminal and initial contacts from virtual shank and foot signals."""

import numpy as np
import torch
from preprocessing.imu.movement_phase.algorithms import close_gaps, runs
from preprocessing.imu.movement_phase.evaluation import match_events
from torch import nn

from prepare import DECIMATE, SIDES


def labels(n, intervals):
    swing = np.zeros(n, bool)
    for tc, ic in intervals:
        swing[tc:ic] = True
    return swing[::DECIMATE]


def decode(p, t, fs):
    """Both learned methods use the same crossings and gap and duration rules."""
    native = np.interp(t, t[::DECIMATE], p)
    active = close_gaps(native >= 0.5, round(0.06 * fs))
    pairs = [
        (a, b)
        for a, b in runs(active)
        if a > 0 and b < len(t) and 0.16 <= t[b] - t[a] <= 0.85
    ]
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def offset_control(train):
    """Fit fixed event offsets by training-participant median, separately by event."""
    deltas = {}
    for w in train:
        errors = deltas.setdefault(w["person"], [[], []])
        for side in SIDES:
            for i in range(2):
                ref = w["t"][w["ref"][side][:, i]]
                base = w["t"][w["current"][side][:, i]]
                errors[i].extend(
                    ref[a] - base[b] for a, b in match_events(ref, base, 0.25)
                )
    return np.median(
        [[np.median(v) for v in person] for person in deltas.values()], axis=0
    )


def shifted(intervals, offset, fs, n):
    shifted = intervals + np.rint(np.asarray(offset) * fs).astype(int)
    # Preserve paired contact order, counts and bounds even in very short swings.
    if (
        (shifted < 0).any()
        or (shifted >= n).any()
        or (np.diff(shifted.ravel()) <= 0).any()
    ):
        return intervals.copy()
    return shifted


def windows(n):
    if n < 128:
        raise ValueError("Need two seconds of continuous motion")
    starts = np.unique(np.r_[np.arange(0, n - 127, 64), n - 128])
    return starts[:, None] + np.arange(128)


class Detector(nn.Module):
    def __init__(self, temporal):
        super().__init__()
        self.temporal = temporal
        if temporal:
            self.encoder = nn.GRU(10, 32, batch_first=True, bidirectional=True)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(10, 112), nn.GELU(), nn.Linear(112, 64), nn.GELU()
            )
        self.out = nn.Linear(64, 1)

    def forward(self, x):
        z = self.encoder(x)
        if self.temporal:
            z = z[0]
        return self.out(z).squeeze(-1)


def fit_predict(train_x, train_y, test_x, temporal, seed, device, epochs=8):
    torch.manual_seed(seed)
    pooled = np.concatenate(train_x).astype(float)
    mu, sd = pooled.mean(0), pooled.std(0).clip(min=1e-6)

    def batch(arrays):
        data = np.concatenate([a[windows(len(a))] for a in arrays])
        return torch.as_tensor(data, dtype=torch.float32, device=device)

    def normalize(arrays):
        return [((a - mu) / sd).clip(-6, 6).astype(np.float32) for a in arrays]

    x = batch(normalize(train_x))
    y = batch(train_y)
    model = Detector(temporal).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    order = torch.Generator(device=device).manual_seed(seed)
    model.train()
    for _ in range(epochs):
        for ii in torch.randperm(len(y), generator=order, device=device).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[ii]), y[ii])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        p = (
            torch.cat([model(b).sigmoid() for b in batch(normalize(test_x)).split(256)])
            .cpu()
            .numpy()
        )
    if not np.isfinite(p).all():
        raise ValueError("Non-finite predictions")
    output = []
    pos = 0
    for arr in test_x:
        idx = windows(len(arr))
        total = np.bincount(idx.ravel(), weights=p[pos : pos + len(idx)].ravel())
        output.append(total / np.bincount(idx.ravel()))
        pos += len(idx)
    assert pos == len(p)
    return output
