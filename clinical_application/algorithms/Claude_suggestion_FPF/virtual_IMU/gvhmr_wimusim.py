"""Simulate all 15 sites from saved GVHMR motion on the original clip timelines."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace
import warnings

import h5py
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from preprocessing.imu.preprocess_imu import MOUNTING, body_frame, forward_candidates
from reconstruct_sensors_by_camera import virtual_imu
from reconstruct_sensors_by_camera.common import sha256, write_json
from reconstruct_sensors_by_camera.setup_pilot import REVISIONS, STORAGE
from ..paths import DATA_ROOT


OUTPUTS = STORAGE / 'outputs'
CATALOG = OUTPUTS / 'paper_alltracker/virtual_imu_catalog.csv'
MODEL = STORAGE / 'checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz'
METHOD = 'GVHMR + WIMUSim'
FIELDS = ['clip_id', 'subject', 'task', 'condition', 'cohort', 'samples', 'sensors']
CLOCK = ['Time', 'timestamps', 'u', 'source_sample_index', 'valid']


def gvhmr_motion(source, provenance):
    origin = Path(provenance.get('motion', source.with_name('motion.npz')))
    path = origin / 'simulation/motion.npz' if origin.is_dir() else origin
    if path.is_file():
        with np.load(path) as archive:
            motion = dict(archive)
    else:
        path = origin / 'gvhmr/hmr4d_results.pt'
        motion = virtual_imu.load_gvhmr(path, origin / 'timing.npz', MODEL)
    # The additional walk and TUG bouts already use the reference camera clock.
    offset = 0. if 'bouts' in source.parts else provenance.get('offset_s', 0.)
    motion['times'] = motion['times'] + offset
    return motion, dict(motion=str(path), motion_sha256=sha256(path), applied_offset_s=offset)


def sensor_values(values, valid):
    orientation = values['orientation']
    rotation = Rotation.from_quat(orientation[:, [1, 2, 3, 0]])
    yaw, pitch, roll = rotation.as_euler('ZYX', degrees=True).T
    yaw = np.degrees(np.unwrap(np.radians(yaw)))
    inclination = np.degrees(np.arccos(np.clip(rotation.as_matrix()[:, 2, 2], -1, 1)))
    angles = np.column_stack([pitch, -roll, yaw - yaw[0], inclination])
    return dict(Accelerometer=values['acceleration'][valid], Gyroscope=values['gyroscope'][valid], Orientation=orientation[valid], Angles=angles[valid])


def generate(record):
    row = SimpleNamespace(**record)
    source = Path(row.source_body)
    dest = Path(row.virtual_imu)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix('.partial')
    with h5py.File(source) as ref:
        attrs = dict(ref.attrs)
        alignment = json.loads(attrs['alignment_metadata'])
        original = json.loads(attrs['simulation_provenance'])
        if attrs['stage'] != 'simulated' or 'reconstruction' in attrs or not alignment['simulated'] or original.get('foot_stationary_sensitivity', {}).get('enabled'):
            raise ValueError(f'Expected an unmodified simulation at {source}')
        if source.parents[1].name != row.clip_id or any(alignment[k] != getattr(row, k) for k in ['subject', 'task', 'condition']):
            raise ValueError(f'Inconsistent clip identity at {source}')
        native = ref['Native']
        times = native['timestamps'][:]
        valid = native['valid'][:]
        ticks = native['Time'][:][valid]
        if set(native['Sensors']) != set(virtual_imu.SENSORS) or valid.sum() != row.samples or not np.all(np.diff(ticks) > 0):
            raise ValueError(f'Incomplete clip at {source}')
        np.testing.assert_array_equal(valid, (times >= times[0] + .25) & (times <= times[-1] - .25))
        np.testing.assert_allclose(times[valid][[0, -1]], [row.paired_start_s, row.paired_end_s], atol=1e-7, rtol=0)
        # Some recovered clips store only the target video clock. Never infer a rate from waveforms.
        rate = original.get('sampling_rate_hz', 1 / np.median(np.diff(times)))
        motion, settings = gvhmr_motion(source, original)
        settings['rate_source'] = 'simulation_provenance' if 'sampling_rate_hz' in original else 'median video timestamp interval'
        settings.update(revisions=REVISIONS, cutoff_hz=6, sampling_rate_hz=rate, device='cpu', placement='nominal', hardware='zero noise and bias')
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Gimbal lock detected')
            _, sensors, _, _ = virtual_imu.simulate(motion, rate, 6, times)
        arrays = {sid: sensor_values(s, valid) for sid, s in sensors.items()}
        if set(arrays) != set(virtual_imu.SENSORS):
            raise ValueError(f'Incomplete simulation for {row.clip_id}')
        with h5py.File(temp, 'w') as out:
            out.attrs.update(attrs)
            out.attrs.update(clip_id=row.clip_id, recorded_condition=attrs['condition'], condition=row.condition, imu_source=str(dest), reconstruction=METHOD, status='virtual_imu')
            out.attrs.update(simulation_provenance=json.dumps(settings), source_body=str(source), source_body_sha256=sha256(source))
            group = out.create_group('Native')
            for name in CLOCK:
                group[name] = native[name][:][valid]
            for sid, values in arrays.items():
                site = group.create_group('Sensors/' + sid)
                metadata = dict(native['Sensors'][sid].attrs)
                if 'accelerometer_pathway' in metadata or 'gyroscope_pathway' in metadata:
                    raise ValueError(f'Unexpected routed sensor in {source}')
                site.attrs.update(metadata)
                frame, _, _ = body_frame(np.asarray(MOUNTING[sid]['up']), forward_candidates(sid, False))
                site.attrs.update(R_body_from_sensor=frame, flipped=False, frame_source='WIMUSim nominal anatomical axes')
                site['valid'] = np.ones(row.samples, dtype=bool)
                for name, data in values.items():
                    site.create_dataset(name, data=data, compression='lzf')
        differences = dict.fromkeys(['Accelerometer', 'Gyroscope', 'Orientation', 'Angles'], 0.)
        with h5py.File(temp) as saved:
            for sid, values in arrays.items():
                site = saved['Native/Sensors'][sid]
                if site.attrs['position'] != virtual_imu.SENSORS[sid][0] or not site['valid'][:].all():
                    raise ValueError(f'Invalid site {sid} in {temp}')
                for name, data in values.items():
                    if not np.isfinite(data).all() or not np.array_equal(site[name][:], data):
                        raise ValueError(f'Invalid {name} for {sid} in {temp}')
                    archived = native['Sensors'][sid][name][:][valid]
                    differences[name] = max(differences[name], np.abs(data - archived).max())
                np.testing.assert_allclose(np.linalg.norm(values['Orientation'], axis=1), 1., atol=1e-5)
        if differences['Orientation'] > 1e-8:
            raise ValueError(f'GVHMR pose or timestamp mismatch at {source}')
    temp.replace(dest)
    audit = {k: record[k] for k in FIELDS}
    audit.update(start_us=ticks[0], end_us=ticks[-1], sha256=sha256(dest), motion=settings['motion'], motion_sha256=settings['motion_sha256'], simulation_rate_hz=rate)
    return audit | {'max_delta_' + k: v for k, v in differences.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUTS / 'gvhmr_wimusim')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    output = args.output.resolve()
    columns = FIELDS + ['sampling_rate_hz', 'paired_start_s', 'paired_end_s', 'camera', 'reference_camera', 'camera_clock_uncertainty_s', 'source_body']
    clips = pd.read_csv(CATALOG, usecols=columns, float_precision='round_trip')
    subjects = pd.read_csv(DATA_ROOT / 'labels.csv', usecols=['subject'])
    if set(clips.subject) != set(subjects.subject) or not clips.clip_id.is_unique or not clips.sensors.eq(15).all():
        raise ValueError('Incomplete or duplicate clip inventory')
    clips['virtual_imu'] = [str(output / 'virtual_imu' / r.subject / r.task / r.condition / (r.clip_id + '.h5')) for r in clips.itertuples()]
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        records = []
        for record in pool.map(generate, clips.to_dict('records'), chunksize=2):
            records.append(record)
            if len(records) % 100 == 0 or len(records) == len(clips):
                print(f'{len(records)}/{len(clips)} clips', flush=True)
    audit = pd.DataFrame(records)
    counts = clips.groupby(['subject', 'task', 'condition']).size().rename('clips').reset_index()
    coverage = subjects.merge(clips[['task', 'condition']].drop_duplicates(), how='cross').merge(counts, how='left')
    coverage['clips'] = coverage.clips.fillna(0).astype(int)
    coverage['sites'] = np.where(coverage.clips > 0, len(virtual_imu.SENSORS), 0)
    coverage.to_csv(output / 'subject_task_coverage.csv', index=False)
    clips.to_csv(output / 'virtual_imu_catalog.csv', index=False)
    audit.to_csv(output / 'verified_signal_files.csv', index=False)
    files = [Path(__file__), Path(virtual_imu.__file__), CATALOG, MODEL, *output.glob('*.csv')]
    report = dict(reconstruction=METHOD, revisions=REVISIONS, device='cpu', workers=args.workers, clips=len(clips), participants=len(subjects), sites={k: v[0] for k, v in virtual_imu.SENSORS.items()})
    report.update(available_tests=(coverage.clips > 0).sum(), missing=coverage[coverage.clips == 0].to_dict('records'), sha256={str(f): sha256(f) for f in files})
    report['max_absolute_difference_from_archive'] = audit.filter(like='max_delta_').max().to_dict()
    write_json(output / 'verification.json', report)
    print(report['max_absolute_difference_from_archive'])


if __name__ == '__main__':
    main()
