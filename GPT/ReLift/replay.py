"""Run the same point trajectories through each alternative before patch reduction."""

from collections import Counter

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from repair import initialize

METHODS = ("current", "visibility", "linear", "smooth", "repair")


def median_step(flow, keep=None):
    """Match tracker_pilot.deltas, including the four-point, two-frame rule."""
    change = np.diff(flow.astype(float), axis=0)
    if flow.shape[1] < 4:
        return np.full((len(change), 2), np.nan)
    if keep is None:
        return np.median(change, axis=1)
    pairs = keep[1:] & keep[:-1] & np.isfinite(change).all(2)
    if pairs.all():
        return np.median(change, axis=1)
    ans = np.full((len(change), 2), np.nan)
    for i in np.flatnonzero(pairs.sum(1) >= 4):
        ans[i] = np.median(change[i, pairs[i]], axis=0)
    return ans


@torch.inference_mode()
def alternatives(flow, scores, pixels, model):
    # AllTracker train_stage2.py uses channel 0 for visibility, 1 for confidence.
    visible = scores[..., 0] > 0.85
    confident = scores[..., 1] > 0.1
    visible[0] = confident[0] = True
    assert np.isfinite(flow).all() and np.isfinite(scores).all()
    mask = torch.from_numpy(visible.T)[None]
    x, gap = initialize(torch.from_numpy(flow.transpose(1, 0, 2))[None], mask)
    anchors = torch.as_tensor(pixels, dtype=torch.float32)[None]
    repaired = model(x, mask, gap, anchors)[0].numpy().transpose(1, 0, 2)
    linear = x[0].numpy().transpose(1, 0, 2)
    smooth = gaussian_filter1d(linear, 1, axis=0)
    steps = {
        "current": median_step(flow, confident),
        "visibility": median_step(flow, visible),
        "linear": median_step(linear),
        "smooth": median_step(smooth),
        "repair": median_step(repaired),
    }
    counts = Counter(
        point_frames=visible[1:].size,
        masked=int((~visible).sum()),
        confidence_rejected=int((~confident).sum()),
        passed_confidence_only=int((confident & ~visible).sum()),
        gap_runs=int((visible[:-1] & ~visible[1:]).sum()),
        patches=1,
    )
    return steps, counts


def replay(filename, folder, model, sites):
    """Save study-compatible tracks privately and check the reconstructed control."""
    with np.load(folder / "raw" / filename) as data:
        baseline = data["alltracker"]
        tracks = {key: np.full_like(baseline, np.nan) for key in METHODS}
        counts = {s: Counter() for s in sites}
        for label in (key for key in data if key.endswith("_flow")):
            chunk = label.split("_")[0]
            flow, scores = data[label], data[chunk + "_scores"]
            pixels = data[chunk + "_pixels"]
            scale = data[chunk + "_scale"].item()
            section = slice(int(chunk) + 1, int(chunk) + len(flow))
            for j, site in enumerate(sites):
                select = pixels[:, 0] == j
                if select.sum() < 4:
                    counts[site]["under_four_seeds"] += 1
                    continue
                steps, info = alternatives(
                    flow[:, select], scores[:, select], pixels[select, 1:], model
                )
                counts[site].update(info)
                for key, step in steps.items():
                    tracks[key][section, j] = step / scale

        np.testing.assert_allclose(tracks["current"], baseline, rtol=0, atol=1e-6)
        for key in METHODS[1:]:
            out = folder / key / filename
            out.parent.mkdir(exist_ok=True)
            np.savez(
                out,
                indices=data["indices"],
                times=data["times"],
                fps=data["fps"],
                alltracker=tracks[key],
            )
        for site, info in counts.items():
            j = sites.index(site)
            info["steps"] = len(baseline) - 1
            for method, delta in tracks.items():
                info[method + "_missing"] = int(np.isnan(delta[1:, j, 0]).sum())
        return counts, {
            "frames": len(baseline),
            "max_diff_px": float(data["max_diff_px"]),
            "mask_diff": int(data["mask_diff"]),
        }
