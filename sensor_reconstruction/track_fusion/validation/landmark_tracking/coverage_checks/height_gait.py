"""Rerun the development height correction on all walking clips with a measured height."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from study_paths import STUDY_STORE, WORK
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
RUNS = PROJECT / 'Results/GVHMR_WIMUSim/runs'
COHORTS = dict(development=RUNS / 'pilot_clock_checked_20261027', evaluation=RUNS / 'main_clock_checked_20261027')
FROZEN = (COHORTS['evaluation'] / 'frozen_project_v3').resolve()
STEP3 = HERE.parents[1] / 'visualization/step1/step3'
OUTPUT = STEP3 / 'strict'
sys.path[:0] = [str(FROZEN), str(FROZEN / 'reconstruct_sensors_by_camera/vendor/WIMUSim')]
from sensor_reconstruction import virtual_imu
from sensor_reconstruction.common import write_csv
from sensor_reconstruction.compare_pilot import crop_video, extract_features, load_trial
from sensor_reconstruction.report_pilot import primary_features


def corrected_clip(row, scale, scratch):
    original = Path(row.clip)
    folder = scratch / original.name
    comparison = folder / 'comparison'
    comparison.mkdir(parents=True)
    (folder / 'clip.json').symlink_to(original / 'clip.json')
    # The frozen aggregator uses the report as a coverage marker and reads both sources.
    for name in ['report.json', 'real_strides.csv', 'real_temporal.csv']:
        (comparison / name).symlink_to(original / 'comparison' / name)
    with np.load(original / 'simulation/motion.npz') as arrays:
        motion = dict(arrays)
    motion['rest'] *= scale
    motion['translation'] *= scale
    with h5py.File(row.simulated_imu) as baseline:
        target = baseline['Native/timestamps'][:]
        valid = baseline['Native/valid'][:]
        epoch = baseline['Native/Time'][:]
    rate = 1 / np.median(np.diff(target))
    times, sensors, _, _ = virtual_imu.simulate(motion, rate=rate, cutoff=6, target_times=target)
    # The baseline export already carries the aligned native clock and metadata for these exact samples.
    output = folder / 'simulated_imu.h5'
    virtual_imu.export_hdf5(output, times, sensors, row.simulated_imu, dict(scale=scale, source_clip=original.name))
    with h5py.File(output) as scaled:
        for name, expected in [('Time', epoch), ('valid', valid), ('timestamps', target)]:
            np.testing.assert_array_equal(scaled['Native/' + name][:], expected)
    trial = crop_video(load_trial(output), target[valid][0], target[valid][-1])
    np.testing.assert_allclose(trial['video_t'][[0, -1]], [row.paired_start_s, row.paired_end_s], rtol=0, atol=1e-7)
    _, details = extract_features(trial, folder)
    for name in ['strides', 'temporal']:
        items = details[name]
        write_csv(comparison / f'simulated_{name}.csv', items, None if items else ['status'])
    strides = [dict(subject=row.subject, clip=original.name, **s) for s in details['strides']]
    return folder, strides


def corrected_participant(job):
    subject, cohort, scale, clips = job
    strides = []
    with TemporaryDirectory(prefix='step3_gait_') as temp:
        folders = []
        for row in clips.itertuples():
            folder, items = corrected_clip(row, scale, Path(temp))
            folders.append(folder)
            strides.extend(items)
        speed = next(r for r in primary_features(folders) if r['feature'] == 'gait_speed')
    print(f'{subject} completed {len(clips)} clips', flush=True)
    return dict(cohort=cohort, height_scale=scale, clips=len(clips), **speed), strides


def run(workers):
    jobs = []
    for cohort, root in COHORTS.items():
        catalog = pd.read_csv(root / 'dataset_catalog.csv')
        heights = pd.read_csv(root / 'body_scale_by_participant.csv').set_index('subject')
        for subject, clips in catalog[catalog.task == 'walk'].groupby('subject'):
            height = heights.loc[subject]
            if pd.notna(height.recorded_height_m):
                scale = height.recorded_height_m / height.canonical_mesh_height_median_m
                jobs.append((subject, cohort, scale, clips))
    speeds, all_strides = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for speed, strides in pool.map(corrected_participant, jobs):
            speeds.append(speed)
            all_strides.extend(strides)
    speeds = pd.DataFrame(speeds)
    archive = PROJECT / 'Results/GVHMR_WIMUSim_enhancement/analysis/step2/primary_by_participant.csv'
    pilot = pd.read_csv(archive).query("feature == 'gait_speed' and route == 'R1a'").set_index('subject').sort_index()
    repeated = speeds.query("cohort == 'development'").set_index('subject').sort_index()
    pd.testing.assert_index_equal(repeated.index, pilot.index)
    for name in ['real', 'simulated', 'real_n', 'simulated_n']:
        np.testing.assert_allclose(repeated[name], pilot[name], rtol=0, atol=1e-7, equal_nan=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    speeds.to_csv(OUTPUT / 'height_gait_by_participant.csv', index=False)
    pd.DataFrame(all_strides).to_csv(OUTPUT / 'height_gait_strides.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    run(parser.parse_args().workers)
