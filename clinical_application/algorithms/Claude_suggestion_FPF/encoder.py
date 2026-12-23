"""The published UniMTS graph encoder, frozen. No weight is changed anywhere in this package."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from .paths import CHECKPOINT, CHECKPOINT_SHA256
from .third_party.unimts_model import ST_GCN_18


EMBEDDING = 512


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def load_encoder(checkpoint=CHECKPOINT, device='cpu', expected_sha256=CHECKPOINT_SHA256):
    if expected_sha256 and sha256(checkpoint) != expected_sha256:
        raise ValueError('The checkpoint is not the released UniMTS file this protocol names.')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    graph = {name[4:]: value for name, value in state.items() if name.startswith('acc.')}
    if graph['data_bn.weight'].numel() != 22 * 3:
        raise ValueError('The released encoder takes three acceleration axes per joint.')
    model = ST_GCN_18(in_channels=3)
    model.load_state_dict(graph, strict=True)
    return model.eval().requires_grad_(False).to(device)


def embed(model, windows, batch=64):
    """windows: (n, 3, 200, 22, 1) in m/s^2 -> (n, 512)."""
    if len(windows) == 0:
        return np.empty((0, EMBEDDING), dtype=np.float32)
    device = next(model.parameters()).device
    data = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
    parts = []
    with torch.inference_mode():
        for chunk in data.split(batch):
            parts.append(model(chunk.to(device)).flatten(1).cpu().numpy())
    result = np.concatenate(parts)
    if result.shape != (len(windows), EMBEDDING) or not np.isfinite(result).all():
        raise ValueError('The encoder returned an unexpected embedding.')
    return result
