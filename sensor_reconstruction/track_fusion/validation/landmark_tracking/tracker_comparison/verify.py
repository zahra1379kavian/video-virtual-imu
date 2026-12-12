"""Verify held-out fits, sample-level extractor compatibility and the final comparison tables."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd

from compare import CHOICE
from sweep import FEATURES, KEYS, OUT, clip_trials, step1


def check_fits(part, refs):
    inputs = pd.read_csv(OUT / f'inputs_{part}.csv.gz').merge(refs, on=['subject', 'condition'])
    fits = pd.read_csv(OUT / f'fits_{part}.csv.gz')
    auditable = fits.merge(inputs, on=['subject', 'condition', *KEYS], validate='many_to_one')
    n = 0
    for _, g in auditable.groupby(CHOICE):
        model = g.conversion.iloc[0]
        source = {'scaled': 'pendulum', 'rescale': 'current', 'rescale_tilt': 'tilt', 'rescale_tilt_matched': 'tilt'}[model]
        reference = 'real_tilt' if model == 'rescale_tilt_matched' else 'real'
        y = g[reference + '_horizontal']
        x = g[source + '_horizontal']
        ready = g.used.notna() & np.isfinite(x) & np.isfinite(y)
        if model != 'scaled':
            ready &= g.movement_rms_mm.notna()
        ids = set(g.loc[ready, 'subject'])
        for test in g[g.gain.notna()].itertuples():
            assert set(test.training_subjects.split(',')) == ids - {test.subject}
            n += 1
        held = g[g.gain.notna()].head(1)
        if held.empty:
            continue
        test = held.iloc[0]
        train = g[ready & g.subject.ne(test.subject)]
        weights = json.loads(test.weights)
        design = np.column_stack([train[source + '_horizontal']]) if model == 'scaled' else np.column_stack([train[source + '_horizontal'], train.movement_rms_mm])
        actual = train[reference + '_horizontal'].to_numpy()
        w = np.array(list(weights.values()))
        # Nonnegative least-squares optimality on the independently reconstructed training design.
        gradient = design.T @ (design @ w - actual)
        assert (w >= 0).all() and (gradient >= -1e-7).all()
        np.testing.assert_allclose(w * gradient, 0, atol=1e-7)
    return n


def check_waveform():
    table = pd.read_csv(step1.MANIFEST)
    rows = table[(table.subject == 'Sub029') & (table.condition == 'eyes_closed')]
    pred = pd.read_csv(OUT / 'predictions_original.csv.gz')
    fits = pd.read_csv(OUT / 'fits_original.csv.gz')
    with TemporaryDirectory() as tmp:
        for conversion in ['pendulum', 'scaled', 'rescale']:
            opts = dict(tracker='lk', motion='pelvis', camera='average', upper_hz=3.5, sensor_height_m=.9, retrack=False, conversion=conversion)
            args = SimpleNamespace(**opts)
            selection = dict(subject='Sub029', condition='eyes_closed', **{k: opts[k] for k in KEYS}, conversion=conversion)
            views, _ = step1.read_views(rows, args, Path(tmp))
            folder = Path(rows.frozen_clip.dropna().unique().item())
            template = folder / 'simulation/simulated_imu.h5' if conversion == 'rescale' else json.loads((folder / 'clip.json').read_text())['aligned']
            path = Path(tmp) / conversion / 'simulation/simulated_imu.h5'
            step1.write_sensor(path, template, views, args, selection)
            real, base = clip_trials(rows)
            trial = step1.crop_video(step1.load_trial(path), real['video_t'][0] - 1e-7, real['video_t'][-1] + 1e-7)
            np.testing.assert_allclose(trial['video_t'], real['video_t'], rtol=0, atol=1e-7)
            trial['valid'] &= base['valid']
            if conversion != 'pendulum':
                fit = fits[fits[list(selection)].eq(pd.Series(selection)).all(axis=1)].iloc[0]
                xy = trial['sensors']['6360']['values']['Accelerometer'][:, :2]
                center = xy[trial['valid']].mean(0)
                xy[:] = center + fit.gain * (xy - center)
            found = step1.sway_rows(trial).groupby('feature').value.mean().reindex(step1.TARGETS)
            expected = pred[pred[list(selection)].eq(pd.Series(selection)).all(axis=1)][FEATURES].iloc[0]
            np.testing.assert_allclose(found, expected, rtol=1e-9, atol=1e-12)


def main():
    refs = pd.read_csv(OUT / 'references.csv')
    total = sum(check_fits(part, refs) for part in ['original', 'three_region'])
    check_waveform()
    scores = pd.read_csv(OUT / 'all_settings.csv')
    assert len(scores) == 384 * 4 * 2
    assert (scores.n_camera <= scores.n_reference).all()
    assert scores.groupby(['condition', 'feature']).n_reference.nunique().eq(1).all()
    best = pd.read_csv(OUT / 'best_predictions.csv')
    stats = pd.read_csv(OUT / 'best_settings.csv')
    for row in stats.itertuples():
        g = best[best.condition == row.condition]
        f = row.feature
        estimate = g[f].fillna(g['current_' + f])
        actual = g['real_' + f]
        np.testing.assert_allclose((estimate - actual).abs().mean(), row.full_mae, atol=1e-12)
        np.testing.assert_allclose(estimate.corr(actual, method='spearman'), row.full_rho, atol=1e-12)
    print(f'Verified {total} leave-one-person-out training sets, all 3,072 primary metric rows, all selected MAEs and rank correlations, and three Step 1 HDF5 waveform comparisons.')


if __name__ == '__main__':
    main()
