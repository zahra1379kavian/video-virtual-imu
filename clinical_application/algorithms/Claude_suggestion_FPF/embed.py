"""One frozen UniMTS embedding per participant and task, from the real worn sensors. Reads no fall label."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from . import signals
from .encoder import EMBEDDING, embed, load_encoder, sha256
from .paths import CHECKPOINT, DATA_ROOT, LOCAL, PREPROCESSED


SITE_SETS = {'core4': signals.CORE, 'lumbar': signals.LUMBAR_ONLY}
COLUMNS = [f'e{index:03d}' for index in range(EMBEDDING)]


def worn_recordings(subject, root=PREPROCESSED):
    """Recordings of each task; an 'invalid' one is used only if the task has no other."""
    log = pd.read_csv(root / subject / 'imu/cleanData/trial_log.csv')
    chosen = {}
    for task, (name, condition) in signals.TASKS.items():
        rows = log.loc[log.task.eq(name) & log.condition.eq(condition)]
        good = rows.loc[rows.status.ne('invalid')]
        use = good if len(good) else rows
        chosen[task] = [dict(path=str(root / row.clean_file), status=row.status, fallback=not len(good)) for row in use.itertuples()]
    return chosen


def embed_subject(model, subject, source, sites, recordings):
    rows, receipts = [], []
    for task, items in recordings.items():
        parts, seconds = [], 0.
        for item in items:
            target = item['path']
            times, acceleration, valid, identity = signals.read_worn(target, sites)
            expected = signals.TASKS[task]
            if identity['subject'] != subject or (identity['task'], identity['condition']) != expected:
                raise ValueError(f'{target} does not belong to {subject} {task}.')
            windows, used = signals.recording_windows(times, acceleration, valid, sites, identity['native_hz'])
            vectors = embed(model, windows)
            parts.append(vectors)
            seconds += used
            receipts.append(dict(subject=subject, task=task, source=source, path=target, status=item['status'], fallback_invalid=item['fallback'], windows=len(vectors), seconds=used))
        vectors = np.concatenate(parts) if parts else np.empty((0, EMBEDDING))
        if len(vectors):
            rows.append(dict(subject=subject, task=task, source=source, recordings=len(items), windows=len(vectors), seconds=seconds) | dict(zip(COLUMNS, vectors.mean(0).astype(float))))
    return rows, receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=LOCAL)
    parser.add_argument('--subjects', nargs='*')
    parser.add_argument('--sites', nargs='+', default=['core4', 'lumbar'], choices=list(SITE_SETS))
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    started = time.monotonic()
    torch.manual_seed(0)
    torch.set_num_threads(8)
    subjects = args.subjects or pd.read_csv(DATA_ROOT / 'labels.csv', usecols=['subject']).subject.tolist()
    model = load_encoder(device=args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    receipts, written = [], {}
    for source in ['imu']:
        for name in args.sites:
            rows = []
            for subject in subjects:
                found, notes = embed_subject(model, subject, source, SITE_SETS[name], worn_recordings(subject))
                rows.extend(found)
                receipts.extend(note | dict(sites=name) for note in notes)
                print(source, name, subject, {row['task']: row['windows'] for row in found}, flush=True)
            table = pd.DataFrame(rows, columns=['subject', 'task', 'source', 'recordings', 'windows', 'seconds'] + COLUMNS)
            assert not table.duplicated(['subject', 'task']).any() and np.isfinite(table[COLUMNS].to_numpy()).all()
            path = args.output / f'embeddings_{source}_{name}.csv'
            table.to_csv(path, index=False)
            written[path.name] = dict(sha256=sha256(path), rows=len(table), participants=int(table.subject.nunique()), by_task=table.groupby('task').subject.nunique().to_dict())
    pd.DataFrame(receipts).to_csv(args.output / 'recordings.csv', index=False)
    package = Path(__file__).parent
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=time.monotonic() - started, subjects=subjects, checkpoint=str(CHECKPOINT), checkpoint_sha256=sha256(CHECKPOINT), code_sha256={name: sha256(package / name) for name in ['embed.py', 'signals.py', 'encoder.py', 'third_party/unimts_model.py']}, fall_labels_read=False, encoder_weights_changed=False, model_hz=signals.MODEL_HZ, window_samples=signals.WINDOW, site_to_joint=signals.SITE_TO_JOINT, files=written, torch=torch.__version__, device=args.device)
    (args.output / 'embedding_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(written, indent=1), flush=True)


if __name__ == '__main__':
    main()
