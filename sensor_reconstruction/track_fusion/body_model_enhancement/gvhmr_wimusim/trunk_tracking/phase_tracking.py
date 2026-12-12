"""Conditional tracker C: dense phase flow from a complex steerable pyramid."""
import sys
from pathlib import Path

import cv2
import numpy as np

from . import trunk_tracking as tracking


def coefficients(image, settings):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'outputs/step1/dependencies'))
    from pyrtools.pyramids import SteerablePyramidFreq

    # Even padding avoids the pyramid's odd-dimension reconstruction warning.
    padded = np.pad(image.astype(float), ((0, image.shape[0] % 2), (0, image.shape[1] % 2)), mode='reflect')
    pyramid = SteerablePyramidFreq(padded, height=settings['phase_levels'], order=3, is_complex=True)
    return {key: value for key, value in pyramid.pyr_coeffs.items() if isinstance(key, tuple)}


def phase_flow(previous, current, shape):
    xx, xy, yy, bx, by = [np.zeros(shape) for _ in range(5)]
    for key, before in previous.items():
        after = current[key]
        gx = (np.angle(np.roll(before, -1, 1) * before.conj()) + np.angle(before * np.roll(before, 1, 1).conj())) / 2
        gy = (np.angle(np.roll(before, -1, 0) * before.conj()) + np.angle(before * np.roll(before, 1, 0).conj())) / 2
        phase = np.angle(after * before.conj())
        weight = abs(before) * abs(after)
        weight[weight < np.quantile(weight, .3)] = 0
        scale = 2 ** key[0]
        gx, gy, phase, weight = [cv2.resize(value, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR) for value in [gx / scale, gy / scale, phase, weight]]
        xx += weight * gx * gx
        xy += weight * gx * gy
        yy += weight * gy * gy
        bx -= weight * gx * phase
        by -= weight * gy * phase
    determinant = xx * yy - xy ** 2
    valid = determinant > max(np.max(determinant) * 1e-8, 1e-12)
    flow = np.full(shape + (2,), np.nan)
    flow[:, :, 0][valid] = (yy[valid] * bx[valid] - xy[valid] * by[valid]) / determinant[valid]
    flow[:, :, 1][valid] = (xx[valid] * by[valid] - xy[valid] * bx[valid]) / determinant[valid]
    return flow


def phase_tracks(frames, xy, usable, settings):
    displacement = np.full((len(frames), 2, 2), np.nan)
    counts = np.zeros((len(frames), 2), int)
    cumulative = np.zeros((2, 2))
    height, width = frames.shape[1:]
    grid_y, grid_x = np.mgrid[:height, :width]
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    previous = None
    for index, frame in enumerate(frames):
        current = coefficients(frame, settings)
        good = usable[index, tracking.TORSO].all() and np.isfinite(xy[index, tracking.TORSO]).all()
        if good:
            polygon = xy[index, tracking.TORSO]
            mask = np.zeros((height, width), np.uint8)
            cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
            mask = cv2.erode(mask, np.ones((7, 7), np.uint8)).astype(bool)
            labels = tracking.band_labels(points, polygon).reshape(height, width)
            if index == 0:
                displacement[index] = 0
            else:
                flow = phase_flow(previous, current, (height, width))
                for band in range(2):
                    selected = mask & (labels == band) & np.isfinite(flow).all(2)
                    counts[index, band] = selected.sum()
                    if counts[index, band] >= settings['phase_minimum_pixels']:
                        cumulative[band] += np.median(flow[selected], axis=0)
                        displacement[index, band] = cumulative[band]
        previous = current
    return dict(displacement_px=displacement, band_points=counts)
