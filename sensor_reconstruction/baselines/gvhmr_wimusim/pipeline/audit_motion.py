"""Quantify reconstructed foot motion during the model's predicted stationary periods."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .common import write_json


def audit(folder):
    data = np.load(folder / 'simulation/kinematics.npz')
    timing = np.load(folder / 'timing.npz')
    prediction = torch.load(folder / 'gvhmr/hmr4d_results.pt', map_location='cpu')
    probability = prediction['net_outputs']['static_conf_logits'].sigmoid().numpy().reshape(-1, 6)
    target = data['times']
    foot_speed = np.linalg.norm(np.gradient(data['joints'][:, [10, 11]], target, axis=0), axis=2)
    rows = []
    for side, column, sid in [('left', 0, '7469'), ('right', 1, '7452')]:
        confidence = probability[:, [0, 1] if side == 'left' else [2, 3]].min(1)
        selected = np.interp(target, timing['model_timestamps'], confidence) > .8
        selected &= (target >= target[0] + .25) & (target <= target[-1] - .25)
        speed = foot_speed[selected, column]
        gyro = np.linalg.norm(data[sid + '_gyroscope'][selected], axis=1)
        height = data['joints'][selected, 10 if side == 'left' else 11, 2]
        rows.append(dict(side=side, predicted_stationary_samples=int(selected.sum()), median_foot_speed_m_s=float(np.median(speed)) if len(speed) else None, p95_foot_speed_m_s=float(np.percentile(speed, 95)) if len(speed) else None, p95_foot_gyro_deg_s=float(np.degrees(np.percentile(gyro, 95))) if len(gyro) else None, predicted_stationary_height_range_m=[float(height.min()), float(height.max())] if len(height) else None))
    result = dict(feet=rows, interpretation='Uses GVHMR ankle/toe stationary probabilities above 0.8; these are model predictions, not independent contact labels. Residual movement can prevent the unchanged IMU extractor from finding stationary anchors.', metric_distance_independently_validated=False)
    write_json(folder / 'simulation/contact_review.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clips', type=Path, nargs='+')
    args = parser.parse_args()
    for folder in args.clips:
        print(folder.name, json.dumps(audit(folder.resolve())))


if __name__ == '__main__':
    main()
