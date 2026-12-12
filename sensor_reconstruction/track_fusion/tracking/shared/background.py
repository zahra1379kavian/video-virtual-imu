"""Read patch tracks and measure shared background motion."""

import warnings

import numpy as np

from .evaluation import BANDS, band, rms
from .inputs import PARTS


def view_data(row, views, output):
    result = []
    for v in views:
        path = output / 'tracks' / (v.view_id + '.npz')
        if not path.is_file():
            continue
        with np.load(path) as f:
            t, xy, d, n, fs = [f[key] for key in ['times', 'xy', 'deltas', 'counts', 'fps']]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            bg = np.nanmedian(d[:, len(PARTS):, :2], axis=1)
        usable = np.isfinite(bg).all(1)
        shift = d[:, :len(PARTS), :2] - np.nan_to_num(bg)[:, None, :]
        result.append(dict(row=v, t=t, xy=xy, delta=d, shifts=shift, background=bg, background_rms=rms(bg[usable]) if usable.any() else np.nan, counts=n, fs=float(fs)))
    return result


def background_scores(meta, views):
    scores = []
    for view in views:
        bg, times = view['background'], view['t']
        good = np.isfinite(bg).all(1)
        power = {}
        if good.sum() >= 30:
            filled = np.column_stack([np.interp(times, times[good], axis[good]) for axis in bg.T])
            power = {name: rms(band(filled, view['fs'], *BANDS[name])) for name in ['slow', 'mid', 'high']}
        row = view['row']
        scores.append(meta | dict(camera=row.camera, shake_rms_px_per_frame=view['background_rms'], torso_fraction=row.torso_fraction, feet_fraction=row.feet_fraction) | power)
    return scores
