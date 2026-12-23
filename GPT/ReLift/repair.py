"""ReLift-inspired 2-D repair for the points in one AllTracker anatomical patch.

Inputs have shape [batch, points, frames, 2] in 320-pixel crop coordinates.
Visibility is per point and frame. No depths, IMUs or pose fits are inputs.
"""

import torch
from torch import nn
from torch.nn import functional as F

CHUNK = 4
WIDTH = 48
FRAMES = 48
SEED = 42136


def initialize(flow, visible):
    """Interpolate bounded gaps, hold after last sighting and report gap distances."""
    if not visible[..., 0].all():
        raise ValueError("A reference observation is required for every point")
    n = flow.shape[-2]
    idx = torch.arange(n, device=flow.device)
    left = torch.where(visible, idx, 0).cummax(-1).values
    right = torch.where(visible, idx, n).flip(-1).cummin(-1).values.flip(-1)
    right = torch.where(right < n, right, left)
    alpha = (idx - left) / (right - left).clamp_min(1)

    def take(i):
        return flow.gather(-2, i[..., None].expand_as(flow))

    x = torch.lerp(take(left), take(right), alpha[..., None])
    gap = torch.minimum(idx - left, (right - idx).abs())
    return x, gap


class Block(nn.Module):
    """Attention first over time per point, then over points per time chunk."""

    def __init__(self):
        super().__init__()
        self.time = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.space = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.norm_t = nn.LayerNorm(WIDTH)
        self.norm_s = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, WIDTH * 2),
            nn.GELU(),
            nn.Linear(WIDTH * 2, WIDTH),
        )

    def forward(self, x):
        b, p, t, d = x.shape
        v = self.norm_t(x).reshape(b * p, t, d)
        x = x + self.time(v, v, v, need_weights=False)[0].reshape(b, p, t, d)
        v = self.norm_s(x).transpose(1, 2).reshape(b * t, p, d)
        y = self.space(v, v, v, need_weights=False)[0]
        x = x + y.reshape(b, t, p, d).transpose(1, 2)
        return x + self.ff(x)


class PatchCorrector(nn.Module):
    """Predict a residual per initialized 2-D displacement, as in Sec. 3.3."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(10 * CHUNK, WIDTH)
        self.anchor = nn.Linear(2, WIDTH)
        self.time = nn.Parameter(torch.randn(1, 1, FRAMES // CHUNK, WIDTH) * 0.02)
        self.blocks = nn.Sequential(Block(), Block(), nn.LayerNorm(WIDTH))
        self.head = nn.Linear(WIDTH, 2 * CHUNK)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, visible, gap, pixels):
        b, p, n, _ = x.shape
        # Add spatial and temporal deviations to the paper's displacement,
        # observed displacement, availability and distance-to-observation.
        anchor = (pixels - pixels.mean(1, keepdim=True)) / 20
        dx = x - x[:, :, :1]
        step = dx.diff(dim=2)
        innovation = F.pad(step, (0, 0, 1, 0)) - F.pad(step, (0, 0, 0, 1))
        peer = dx - dx.median(dim=1, keepdim=True).values
        mask = visible[..., None].float()
        tokens = torch.cat(
            [
                dx * 2,
                dx * mask * 2,
                mask,
                gap[..., None].clamp_max(40) / 40,
                peer * 10,
                innovation * 10,
            ],
            dim=-1,
        )
        pad = (-n) % CHUNK
        tokens = F.pad(tokens, (0, 0, 0, pad)).reshape(b, p, -1, CHUNK * 10)
        h = self.embed(tokens) + self.anchor(anchor)[:, :, None] + self.time[:, :, : tokens.size(2)]
        residual = self.head(self.blocks(h)).reshape(b, p, n + pad, 2)
        return x + 0.1 * residual[:, :, :n]


def synthetic(batch, points, *, corrupt=True):
    """Generate independent 10 Hz patches. Noise scales here are in crop pixels."""
    b, p, n = batch, points, FRAMES
    t = torch.arange(n).view(1, 1, n, 1)
    xy = torch.randn(b, p, 2) * 9
    # Smooth translation, plus a small varying local affine deformation.
    freq = 0.10 + 1.9 * torch.rand(b, 1, 1, 5).square()
    phase = torch.rand(b, 1, 1, 5)
    wave = torch.sin(2 * torch.pi * (t * freq / 10 + phase))
    amp = 0.025 + 0.4 * torch.rand(b, 1, 1, 1).square()
    motion = (wave / (1 + 4 * freq)) @ torch.randn(b, 1, 5, 2)
    deform = (wave[..., :2] * xy[:, :, None] / 10) * 0.06
    clean = amp * (motion + deform)
    clean = clean - clean[:, :, :1]
    if not corrupt:
        return clean, torch.ones(b, p, n, dtype=torch.bool), xy, clean

    def drift(count):
        noise = torch.randn(b, count, n, 2).cumsum(dim=2)
        return noise * torch.rand(b, 1, 1, 1) * 0.012

    # Random walks shared across the patch and specific to each point.
    obs = clean + drift(1) + drift(p)
    obs += torch.randn_like(obs) * torch.rand(b, 1, 1, 1) * 0.018

    # Temporarily follow an unrelated surface, even while flagged visible.
    def span(max_length):
        begin = torch.randint(1, n, (b, p, 1, 1))
        length = torch.randint(1, max_length + 1, (b, p, 1, 1))
        return (t >= begin) & (t < begin + length)

    wrong = span(8) & (torch.rand(b, p, 1, 1) < 0.35)
    obs += wrong * torch.randn(b, p, 1, 2) * (0.05 + 0.55 * torch.rand(b, 1, 1, 1))
    missing = span(14) & (torch.rand(b, p, 1, 1) < 0.30)
    obs[:, :, 0] = 0
    return obs, ~missing[..., 0], xy, clean


def objective(prediction, target, visible):
    """Equation 6 in crop units. All points move and missing samples count twice."""
    e = (prediction - target) * 10
    w = 2 - visible.float()

    def squared(errors, weights):
        return (errors.square().sum(-1) * weights).sum() / weights.sum()

    return squared(e, w) + 4 * squared(e.diff(dim=2), w[:, :, 1:])
