"""HTD-Refine on every clip that still has its raw GVHMR files (the 'orig' clips).

Same code path, weights and settings as 01b_body/refine.py (imported, not copied), so the
receipts of the 40 development clips stay valid. Usage: htd_all.py SHARD NSHARDS
"""
import sys, time, hashlib
from pathlib import Path
import torch
import vimu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '01b_body'))
import refine  # noqa: E402


def jobs():
    rows = vimu.catalog()
    keep = [(Path(c) / 'gvhmr/hmr4d_results.pt').exists() and (Path(c) / 'gvhmr/preprocess/bbx.pt').exists()
            and (Path(c) / 'input.mp4').exists() for c in rows['clip']]
    return rows[keep].reset_index(drop=True)


if __name__ == '__main__':
    table = jobs()
    if sys.argv[1] == 'list':
        print(table.groupby(['cohort', 'task']).size().unstack(fill_value=0), len(table), table.subject.nunique())
        sys.exit()
    weights = refine.P / 'weights/pvanet.pt'
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert digest == 'a6e5f95a287a45dc1e4944fe7381e7d0c5fe02d4009c5794b09717077a4e1a26'
    torch.manual_seed(2026)
    model = refine.pva.load_full_model(weights, device='cuda')
    todo = list(table.itertuples())[int(sys.argv[1])::int(sys.argv[2])]
    for k, r in enumerate(todo):
        start = time.monotonic()
        try:
            refine.one(r, model)
            print('done', k, len(todo), r.clip_id, round(time.monotonic() - start, 2), flush=True)
        except Exception as error:  # keep going; failures are listed and counted afterwards
            print('FAILED', r.clip_id, type(error).__name__, str(error)[:300], flush=True)
