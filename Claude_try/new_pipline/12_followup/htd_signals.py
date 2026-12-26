"""Virtual sensors from the HTD-refined body for every clip that has a finished refinement.

Calls 01b_body/compare.py::one unchanged (same WIMUSim path for GVHMR, the jerk-matched smoothing control and
HTD-Refine; same checks that the re-simulated GVHMR equals the stored body signals). Results per clip are kept in
private/htd_meta/<clip_id>.pkl so the run can be resumed while the refinement is still going.

26 clips whose only raw files are in the study's archive fail here and are left out: the archive motion is not the
motion their stored signals were made from (it does not cover 12 of the clips in time, and for the other 14 the
re-simulated gyroscope correlates at most 0.999 and at the median 0.84 with the stored one, against the 0.9999 required).
Output: 01b_body/private/{gv,htdref,matched}/<clip_id>.npz (acc, gyr, quat, pos), htd_jerk_depth.csv
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import vimu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '01b_body'))
META = HERE / 'private/htd_meta'


def one(record):
    import compare
    out = META / f"{record['clip_id']}.pkl"
    if out.exists():
        return 'kept'
    try:
        data, meta = compare.one(SimpleNamespace(**record))
    except Exception as error:
        return f"{record['clip_id']} {type(error).__name__}: {str(error)[:200]}"
    with open(out, 'wb') as f:
        pickle.dump((data, meta), f)
    return 'done'


if __name__ == '__main__':
    import compare
    META.mkdir(parents=True, exist_ok=True)
    rows = [r for r in vimu.catalog().to_dict('records') if (compare.P / 'htd' / r['clip_id'] / 'receipt').exists()]
    with ProcessPoolExecutor(8) as pool:
        status = pd.Series(list(pool.map(one, rows, chunksize=2)))
    print(len(rows), status.value_counts().head(8).to_string())
    metas = [pickle.load(open(p, 'rb'))[1] for p in sorted(META.glob('*.pkl'))]
    meta = pd.DataFrame(metas)
    meta.to_csv(HERE / 'private/htd_jitter.csv', index=False)
    cohort = vimu.catalog().set_index('clip_id').cohort
    meta['cohort'] = meta.clip_id.map(cohort)
    cols = ['body', 'htd', 'smooth', 'cutoff', 'depth_gv', 'depth_htdref', 'depth_matched']
    summary = meta.groupby(['cohort', 'subject'])[cols].median().groupby('cohort').mean()
    summary['clips'] = meta.groupby('cohort').size()
    summary['matched_ok'] = meta.groupby('cohort').matched_ok.mean()
    summary.to_csv(HERE / 'htd_jerk_depth.csv')
    print(summary.round(3).to_string())
