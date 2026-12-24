"""Learned kinematics-to-IMU translator: a small dilated temporal network.

Input   the body model's virtual signals at all 15 sites (0.1-6 Hz part), the routed export, the
        gravity direction in each virtual sensor frame, and the task.
Output  the worn sensors' accelerometer and gyroscope (15 sites, above 0.1 Hz) in the worn frame.

Everything that is fitted (scales, mount rotations, weights) uses training people only.
Signals are scaled per task and channel so that standing sway (about 0.05 m/s^2) and walking
(several m/s^2) carry comparable weight in the loss.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import vimu

TASKS = vimu.TASKS
MIRROR_SITE = [0, 1, 2, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13]      # swap left and right sensors
TRUE_VECTOR = np.array([1.0, -1.0, 1.0], np.float32)                  # acceleration, gravity: flip left-right axis
AXIAL_VECTOR = np.array([-1.0, 1.0, -1.0], np.float32)                # angular velocity mirrors with the opposite signs


class Scales:
    """Per-task, per-channel RMS of inputs and targets, from training clips only."""

    def __init__(self, items):
        self.x = np.ones((len(TASKS), items[0]["x_dyn"].shape[1]), np.float32)
        self.y = np.ones((len(TASKS), items[0]["y_dyn"].shape[1]), np.float32)
        for k, task in enumerate(TASKS):
            group = [d for d in items if d["task"] == task]
            if not group:
                continue
            n = sum(len(d["x_dyn"]) for d in group)
            self.x[k] = np.sqrt(sum((d["x_dyn"] ** 2).sum(0) for d in group) / n) + 1e-6
            w = sum(d["mask"].sum(0) for d in group)
            self.y[k] = np.sqrt(sum(((d["y_dyn"] ** 2) * d["mask"]).sum(0) for d in group) / np.maximum(w, 1)) + 1e-6
        # one scale per site and signal (not per axis), so the three axes keep their relative size;
        # left and right sensors share it, so a mirrored clip is scaled the same way
        self.x = self._per_triplet(self.x)
        self.y = self._per_triplet(self.y)

    @staticmethod
    def _symmetric(t):
        return np.sqrt((t ** 2 + t[:, MIRROR_SITE] ** 2) / 2)

    @staticmethod
    def _per_triplet(a):
        t = np.sqrt((a.reshape(a.shape[0], -1, 3) ** 2).mean(2))            # (task, blocks * 15)
        t = np.concatenate([Scales._symmetric(t[:, i:i + 15]) for i in range(0, t.shape[1], 15)], axis=1)
        return np.repeat(t, 3, axis=1).astype(np.float32)


_KAT = None


def kat(clip_id):
    """Keypoint-anchored translational acceleration (T, 45), built by experiments/05_keypoints/build_kat.py."""
    global _KAT
    if _KAT is None:
        import pickle
        with (vimu.PRIVATE / "kat_v1.pkl").open("rb") as f:
            _KAT = pickle.load(f)
    return _KAT[clip_id]


_EXTRA = {}


def extra(name, clip_id):
    """Any further (T, 45) accelerometer-like input block stored as private/<name>.pkl, {clip_id: array}.

    Used as "x:<name>" in a config's inputs, e.g. "x:tat_all_x1" for the track-anchored translation of experiment 13.
    """
    if name not in _EXTRA:
        import pickle
        with (vimu.PRIVATE / f"{name}.pkl").open("rb") as f:
            _EXTRA[name] = pickle.load(f)
    return _EXTRA[name][clip_id]


def features(item, scales, use=("body", "rout", "grav", "task")):
    """(T, C) network input for one clip."""
    k = TASKS.index(item["task"])
    x = item["x_dyn"] / scales.x[k]
    cols = []
    if "body" in use:
        cols.append(x[:, :90])
    if "rout" in use:
        cols.append(x[:, 90:])
    if "grav" in use:
        cols.append(item["x_grav"])
    if "kat" in use:
        cols.append(kat(item["clip_id"]) / scales.x[k][:45])        # scaled like the body accelerometer
    for name in use:
        if name.startswith("x:"):
            cols.append(extra(name[2:], item["clip_id"]) / scales.x[k][:45])
    if "task" in use:
        onehot = np.zeros((len(x), len(TASKS)), np.float32)
        onehot[:, k] = 1
        cols.append(onehot)
    return np.concatenate(cols, axis=1).astype(np.float32)


class Block(nn.Module):
    def __init__(self, width, kernel, dilation, dropout):
        super().__init__()
        pad = (kernel - 1) // 2 * dilation
        self.norm = nn.GroupNorm(8, width)
        self.conv1 = nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(width, width, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.conv1(F.gelu(self.norm(x)))
        return x + self.drop(self.conv2(F.gelu(h)))


class Translator(nn.Module):
    """Stride-4 stem (128 -> 32 Hz), dilated residual blocks, linear upsampling head, plus a
    full-rate linear path so the network can pass a rotated copy of its input straight through."""

    def __init__(self, c_in, c_out, width=192, dilations=(1, 2, 4, 8, 16, 1, 2, 4, 8, 16), kernel=5, dropout=0.15, down=4):
        super().__init__()
        self.down = down
        self.stem = nn.Conv1d(c_in, width, 2 * down + 1, stride=down, padding=down)
        self.blocks = nn.ModuleList(Block(width, kernel, d, dropout) for d in dilations)
        self.norm = nn.GroupNorm(8, width)
        self.head = nn.Sequential(nn.Conv1d(width, width, 5, padding=2), nn.GELU(), nn.Conv1d(width, c_out, 1))
        self.direct = nn.Conv1d(c_in, c_out, 1)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):                       # x: (B, C, T), T divisible by `down`
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        h = F.interpolate(F.gelu(self.norm(h)), size=x.shape[-1], mode="linear", align_corners=False)
        return self.head(h) + self.direct(x)


def stft_loss(pred, target, mask, sizes=(64, 256)):
    """Magnitude-spectrogram distance; keeps the amount of motion per band, which squared error shrinks."""
    total = 0.0
    b, c, t = pred.shape
    keep = mask.all(dim=2).float().reshape(-1)          # channels valid over the whole crop
    for n in sizes:
        if t < n:
            continue
        window = torch.hann_window(n, device=pred.device)
        sp = torch.stft(pred.reshape(-1, t), n, hop_length=n // 4, window=window, return_complex=True).abs()
        st = torch.stft(target.reshape(-1, t), n, hop_length=n // 4, window=window, return_complex=True).abs()
        diff = (sp - st).abs().mean(dim=(1, 2))
        total = total + (diff * keep).sum() / keep.sum().clamp(min=1)
    return total


def mirror_block(a, sign):
    """Mirror a (..., 45) site-major block across the sagittal plane."""
    t = a.reshape(*a.shape[:-1], 15, 3)[..., MIRROR_SITE, :] * sign
    return t.reshape(a.shape)


def mirror(x, y, m, layout):
    """Left-right mirrored copy of one crop. layout lists the kind of each 45-wide input block."""
    out, start = [], 0
    for kind in layout:
        if kind == "task":
            out.append(x[..., start:])
            break
        out.append(mirror_block(x[..., start:start + 45], AXIAL_VECTOR if kind == "gyr" else TRUE_VECTOR))
        start += 45
    y2 = np.concatenate([mirror_block(y[..., :45], TRUE_VECTOR), mirror_block(y[..., 45:], AXIAL_VECTOR)], axis=-1)
    m2 = np.concatenate([mirror_block(m[..., :45], 1), mirror_block(m[..., 45:], 1)], axis=-1).astype(bool)
    return np.concatenate(out, axis=-1), y2, m2


def input_layout(use):
    layout = []
    if "body" in use:
        layout += ["acc", "gyr"]
    if "rout" in use:
        layout += ["acc", "gyr"]
    if "grav" in use:
        layout += ["acc"]
    if "kat" in use:
        layout += ["acc"]
    layout += ["acc" for name in use if name.startswith("x:")]
    if "task" in use:
        layout += ["task"]
    return layout


def crops(items, feats, scales, length, batch, rng, task_power=0.5, layout=None, mirror_p=0.0):
    """Random crops: tasks drawn in proportion to duration**task_power, clips in proportion to length."""
    dur = np.array([len(d["y_dyn"]) for d in items], float)
    task_index = np.array([TASKS.index(d["task"]) for d in items])
    task_total = np.array([dur[task_index == k].sum() for k in range(len(TASKS))])
    weight = dur * (task_total[task_index] ** (task_power - 1.0))
    weight /= weight.sum()
    picks = rng.choice(len(items), size=batch, p=weight)
    c_in, c_out = feats[0].shape[1], items[0]["y_dyn"].shape[1]
    x = np.zeros((batch, length, c_in), np.float32)
    y = np.zeros((batch, length, c_out), np.float32)
    m = np.zeros((batch, length, c_out), bool)
    for j, i in enumerate(picks):
        n = len(items[i]["y_dyn"])
        start = rng.integers(0, max(n - length, 0) + 1)
        sl = slice(start, min(start + length, n))
        size = sl.stop - sl.start
        xi, yi, mi = feats[i][sl], items[i]["y_dyn"][sl] / scales.y[task_index[i]], items[i]["mask"][sl]
        if mirror_p and rng.random() < mirror_p:
            xi, yi, mi = mirror(xi, yi, mi, layout)
        x[j, :size], y[j, :size], m[j, :size] = xi, yi, mi
    return x, y, m


def train(items, config, device="cuda", log=None, monitor=None):
    """Fit scales and network on `items` (training people only). Returns (model, scales)."""
    rng = np.random.default_rng(config.get("seed", 0))
    torch.manual_seed(config.get("seed", 0))
    scales = Scales(items)
    use = tuple(config.get("inputs", ("body", "rout", "grav", "task")))
    feats = [features(d, scales, use) for d in items]
    model = Translator(feats[0].shape[1], items[0]["y_dyn"].shape[1], width=config.get("width", 192),
                       dilations=tuple(config.get("dilations", (1, 2, 4, 8, 16, 1, 2, 4, 8, 16))),
                       dropout=config.get("dropout", 0.15)).to(device)
    steps = config.get("steps", 3000)
    opt = torch.optim.AdamW(model.parameters(), lr=config.get("lr", 2e-3), weight_decay=config.get("weight_decay", 0.02))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=config.get("lr", 2e-3), total_steps=steps, pct_start=0.1)
    length, batch = config.get("length", 768), config.get("batch", 48)
    lam, noise, site_drop = config.get("stft", 0.0), config.get("noise", 0.05), config.get("site_drop", 0.0)
    model.train()
    for step in range(steps):
        x, y, m = crops(items, feats, scales, length, batch, rng, config.get("task_power", 0.5),
                        input_layout(use), config.get("mirror", 0.0))
        x, y, m = (torch.from_numpy(a).to(device).transpose(1, 2) for a in (x, y, m))
        if noise:
            x = x + noise * torch.randn_like(x)
        if site_drop:                                  # hide whole input channels so no single site is relied on
            x = x * (torch.rand(x.shape[0], x.shape[1], 1, device=device) > site_drop)
        pred = model(x)
        loss = (((pred - y) ** 2) * m).sum() / m.sum().clamp(min=1)
        if lam:
            loss = loss + lam * stft_loss(pred, y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if log and (step + 1) % config.get("log_every", 500) == 0:
            extra = monitor(model, scales) if monitor else ""
            log(f"step {step + 1}/{steps} loss {loss.item():.4f} {extra}")
    model.eval()
    return model, scales


@torch.no_grad()
def predict(model, scales, item, config, device="cuda"):
    """Worn-frame dynamic signal (T, 90) in physical units for one clip."""
    use = tuple(config.get("inputs", ("body", "rout", "grav", "task")))
    x = features(item, scales, use)
    n = len(x)
    pad = (-n) % model.down
    if pad:
        x = np.concatenate([x, np.repeat(x[-1:], pad, axis=0)])
    out = model(torch.from_numpy(x).to(device).T[None])[0].T.cpu().numpy()[:n]
    return out * scales.y[TASKS.index(item["task"])]
