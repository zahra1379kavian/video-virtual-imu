"""Check every Stage 3 export and compare re-extracted features to the in-memory run."""

from hashlib import sha256
import json

import h5py
import numpy as np
import pandas as pd

from shared.evaluation import CLIP_KEYS, FEATURE_KEYS, load_paired_clip
from shared.inputs import PARTS, RUN, catalog
from walking_reconstruction.experiment import OUT


def verify():
    settings = json.loads((OUT / 'settings.json').read_text())
    for name, expected in settings['code_sha256'].items():
        assert sha256((OUT.parent / name).read_bytes()).hexdigest() == expected, name
    assert sha256((RUN / 'manifest.csv').read_bytes()).hexdigest() == settings['manifest_sha256']
    folds = settings['folds']
    clips = catalog().query("task == 'walk'")
    dev = set(clips.query("cohort == 'development'").subject)
    assert set(folds['evaluation']['training_subjects']) == dev
    for held in dev:
        assert set(folds[held]['training_subjects']) == dev - {held}
    coverage = pd.read_csv(OUT / 'scoreboard/scoreboard_coverage.csv')
    assert set(coverage.query("status=='scored'").clip_id) == set(clips.clip_id)
    rows = []
    for row in clips.itertuples():
        path = OUT / 'candidate_imu' / row.clip_id / 'simulation/simulated_imu.h5'
        with h5py.File(path) as file, h5py.File(row.simulated_imu) as original:
            assert set(file['Native/Sensors']) == set(PARTS)
            np.testing.assert_array_equal(file['Native/Time'][:], original['Native/Time'][:])
            modified = set(file.attrs['track_anchored_modified_sensors'].split(','))
            modified.discard('')
            paired = load_paired_clip(row._asdict(), row.simulated_imu)['time_us']
            indices = np.searchsorted(file['Native/Time'][:], paired)
            np.testing.assert_array_equal(file['Native/Time'][:][indices], paired)
            outside = np.ones(len(file['Native/Time']), dtype=bool)
            outside[indices] = False
            actual = set()
            for sid in PARTS:
                group = file['Native/Sensors'][sid]
                assert set(group) == set(original[group.name])
                for ch, field in group.items():
                    current, old = field[:], original[field.name][:]
                    if sid in modified and ch in ['Accelerometer', 'Gyroscope']:
                        np.testing.assert_array_equal(current[outside], old[outside])
                        if not np.array_equal(current, old, equal_nan=True):
                            actual.add((sid, ch))
                    else:
                        np.testing.assert_array_equal(current, old)
            if not settings['decision']['use_impacts']:
                assert actual == {(sid, 'Accelerometer') for sid in ['6360','7490','7507']}
        prior = RUN / 'virtual_imu' / row.clip_id / 'simulation/simulated_imu.h5'
        rows.append(dict(clip_id=row.clip_id, subject=row.subject, cohort=row.cohort, samples=len(paired), sensors=len(PARTS), changed_channels=len(actual), prior_sha256=sha256(prior.read_bytes()).hexdigest(), candidate_sha256=sha256(path.read_bytes()).hexdigest()))
    pd.DataFrame(rows).to_csv(OUT / 'export_verification.csv', index=False)
    keys = CLIP_KEYS + FEATURE_KEYS
    tables = []
    for path in [OUT / 'walking_features.csv', OUT / 'scoreboard/features.csv']:
        table = pd.read_csv(path, dtype={key:str for key in keys}).fillna({key:'' for key in keys})
        candidate = table.query("method=='candidate'").set_index(keys).value
        assert candidate.index.is_unique
        tables.append(candidate)
    comparison = pd.concat(tables,axis=1,keys=['in_memory','export']).sort_index()
    assert comparison.notna().all().all()
    error = np.abs(comparison['export'] - comparison.in_memory)
    scaled = error / (1 + comparison.in_memory.abs())
    info = dict(files=len(rows), participants=clips.subject.nunique(), native_time_and_sensor_checks=True, compared_feature_values=len(comparison), max_scaled_feature_difference=float(scaled.max()), max_feature_difference=float(error.max()))
    (OUT / 'verification.json').write_text(json.dumps(info,indent=2) + '\n')
    assert scaled.max() < .001, comparison.loc[scaled.idxmax()]
    print(info)


if __name__ == '__main__':
    verify()
