"""Fit one small patch model entirely on synthetic data and check transfer separately."""

import argparse
import json
import time
from pathlib import Path

import torch
from scipy.ndimage import gaussian_filter1d

from repair import SEED, PatchCorrector, initialize, objective, synthetic


@torch.no_grad()
def validate(model):
    torch.manual_seed(SEED + 1)
    rows = []
    for corrupt in (False, True):
        obs, keep, xy, target = synthetic(128, 20, corrupt=corrupt)
        x, gap = initialize(obs, keep)
        predicted = model(x, keep, gap, xy)
        methods = {
            "linear": x,
            "smooth": torch.from_numpy(gaussian_filter1d(x.numpy(), 1, axis=2)),
            "repair": predicted,
        }
        for name, estimate in methods.items():
            e = estimate - target
            # Include the error of the actual downstream median step, not only
            # the errors of individual points the estimator was trained on.
            d = estimate.diff(dim=2).quantile(0.5, dim=1) - target.diff(dim=2).quantile(0.5, dim=1)
            row = {
                "input": "corrupted" if corrupt else "clean",
                "method": name,
                "position_rmse_px": e.square().mean().sqrt().item(),
                "median_step_rmse_px": d.square().mean().sqrt().item(),
            }
            if corrupt:
                row["missing_rmse_px"] = e[~keep].square().mean().sqrt().item()
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    model = PatchCorrector()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=0.00002)
    start = time.monotonic()
    for i in range(1, args.steps + 1):
        flow, keep, xy, target = synthetic(16, 12)
        x, gap = initialize(flow, keep)
        loss = objective(model(x, keep, gap, xy), target, keep)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if i in (1, 50) or i % 250 == 0:
            print(f"{i}/{args.steps} loss {loss.item():.5f} after {time.monotonic() - start:.1f}s")
    torch.save(model.state_dict(), args.folder / "model.pt")
    metrics = {
        "steps": args.steps,
        "seed": SEED,
        "torch": torch.__version__,
        "device": "cpu",
        "parameters": sum(p.numel() for p in model.parameters()),
        "holdout_patches_per_condition": 128,
        "validation": validate(model.eval()),
    }
    print(json.dumps(metrics, indent=2))
    (args.folder / "synthetic.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
