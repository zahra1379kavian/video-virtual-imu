"""Small paired flow experiment for fixed-frame horizontal lumbar specific force."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

G = 9.80665
RATE = 16
LAG = RATE // 2
WINDOW = 8 * RATE
BATCH = 32
UPDATES = 240
VARIANTS = {"Direct": (False, 0), "Direct+physics": (False, 1),
            "FM": (True, 0), "PEFM": (True, 1)}


def triangle(x, lag=LAG):
    """Unit-area triangular average over ±0.5 s. No padded samples in the loss."""
    return F.avg_pool1d(F.avg_pool1d(x, lag, 1), lag, 1)[..., 1:-1]


def translation(x, height, lag=LAG):
    """Triangular average of d'' for x=-g*d/h, via a wide second difference."""
    return -(height / G) * (RATE / lag) ** 2 * (
        x[..., 2 * lag:] - 2 * x[..., lag:-lag] + x[..., :-2 * lag]
    )


def residual(x, y, height):
    # In physical units, y ≈ x + d''. This weak form avoids framewise d''.
    return triangle(y - x) - translation(x, height)


def simple(x, height):
    """Gravity plus a deliberately smoothed translational term for a non-neural control."""
    padded = np.pad(x, ((LAG, LAG), (0, 0)), mode="reflect")
    b = translation(padded.T, height).T
    return np.stack((x, b - b.mean(0)), axis=-1)


def least_squares(train):
    features = np.concatenate([simple(c.x, c.height).reshape(-1, 2) for c in train])
    target = np.concatenate([c.y.ravel() for c in train])
    return np.linalg.lstsq(features, target, rcond=None)[0]


def upsample(a):
    """Linear 2x interpolation with a deterministic backward pass on this CUDA build."""
    left = torch.cat([a[..., :1], a[..., :-1]], dim=-1)
    right = torch.cat([a[..., 1:], a[..., -1:]], dim=-1)
    return torch.stack([0.75 * a + 0.25 * left, 0.75 * a + 0.25 * right], -1).flatten(-2)


class Field(nn.Module):
    """Shared single-axis 1-D U-Net. The time channel is constant for direct models."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv1d(4, 16, 5, padding=2)
        self.down = nn.ModuleList(nn.Conv1d(a, b, 4, 2, 1)
                                  for a, b in [(16, 16), (16, 32), (32, 32)])
        self.middle = nn.Conv1d(32, 32, 5, padding=2)
        self.up = nn.ModuleList(nn.Conv1d(a, b, 5, padding=2)
                                for a, b in [(64, 32), (48, 16), (32, 16)])
        self.out = nn.Conv1d(16, 1, 3, padding=1)

    def forward(self, z, t):
        emb = torch.cat([t, torch.sin(torch.pi * t), torch.cos(torch.pi * t)], dim=1)
        a = F.gelu(self.stem(torch.cat([z, emb.expand(-1, -1, z.size(-1))], dim=1)))
        skips = []
        for layer in self.down:
            skips.append(a)
            a = F.gelu(layer(a))
        a = F.gelu(self.middle(a))
        for layer, skip in zip(self.up, reversed(skips)):
            a = upsample(a)
            a = F.gelu(layer(torch.cat([a, skip], dim=1)))
        return self.out(a)


def tensor(series, device):
    # Treat AP and ML as separate examples governed by the same equation.
    return torch.as_tensor(np.stack(series).transpose(0, 2, 1).copy(),
                           dtype=torch.float32, device=device).flatten(0, 1)[:, None]


def fit(train, variant, device, seed):
    flow, weight = VARIANTS[variant]
    torch.manual_seed(seed)
    field = Field().to(device)
    x = tensor([c.x for c in train], device)
    y = tensor([c.y for c in train], device)
    heights = torch.tensor([c.height for c in train], device=device, dtype=x.dtype)
    heights = heights.repeat_interleave(2)[:, None, None]
    # Clip centering already removed offsets. Use training-only scalar RMS per domain.
    sx, sy = x.square().mean().sqrt(), y.square().mean().sqrt()
    if not (sx > 0 and sy > 0):
        raise ValueError("Signals must have nonzero scale")
    x0, x1 = x / sx, y / sy
    opt = torch.optim.AdamW(field.parameters(), lr=5e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, UPDATES)
    windows = torch.cat([x0, x1], dim=1).unfold(2, WINDOW, 1).transpose(1, 2)
    # Generate the same batches and stratified times for each matched variant.
    ids = torch.randint(len(x), (UPDATES, BATCH), device=device)
    starts = torch.randint(windows.size(1), ids.shape, device=device)
    times = (torch.arange(BATCH, device=device) + torch.rand(ids.shape, device=device)) / BATCH
    for i in range(UPDATES):
        source, target = windows[ids[i], starts[i]].chunk(2, dim=1)
        tau = times[i, :, None, None] * int(flow)
        delta = target - source
        velocity = field(source + tau * delta, tau)
        loss = F.mse_loss(velocity, delta)
        if weight:
            # Eq. 11 and Appendix B.2.2: use x0 + v, not the intermediate z + v.
            implied = sy * (source + velocity)
            r = residual(sx * source, implied, heights[ids[i]])
            loss = loss + weight * (r / sx).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(field.parameters(), 1.0)
        opt.step()
        sched.step()
    if not torch.isfinite(loss):
        raise ArithmeticError("Training diverged")
    return field.eval(), sx, sy


@torch.no_grad()
def predict(model, sources, steps):
    """Deterministic Euler integration from video only, returned in m/s²."""
    field, sx, sy = model
    z = tensor(sources, sx.device) / sx
    for k in range(steps):
        tau = z.new_full((len(z), 1, 1), k / steps)
        z = z + field(z, tau) / steps
    out = (sy * z).reshape(len(sources), 2, -1).transpose(1, 2).cpu().numpy()
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite prediction")
    return out
