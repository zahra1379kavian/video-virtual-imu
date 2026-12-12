"""Phase 1, step 1: the manifest of clips, A pieces and B windows (PLAN.md section 3).

All intervals are in the recorded IMU's video clock (`Native/timestamps` of the aligned file),
and they lie inside the paired interval that R0 compared (`paired_start_s`..`paired_end_s`).

    A pieces          equal pieces of at most 12 s                     (VSMP-IMU / HY-Motion)
    B upstream        5 s windows every 2.5 s + one ending at the end  (POSE2IMU defaults)
    B joined          consecutive non-overlapping 5 s windows          (our adaptation, labelled)

Output: results/manifest/{clips,a_pieces,b_windows,b_joined,summary}.csv
"""
import argparse
import math

import numpy as np
import pandas as pd

from . import paths


def a_pieces(start, end, maximum=paths.A_MAX_PIECE_S):
    n = max(1, math.ceil((end - start) / maximum - 1e-9))
    edges = np.linspace(start, end, n + 1)
    return list(zip(edges[:-1], edges[1:]))


def b_upstream(start, end, window=paths.B_WINDOW_S, hop=paths.B_HOP_S):
    duration = end - start
    if duration <= window:
        return [(start, end)]
    offsets, offset = [], 0.0
    while offset + window <= duration + 1e-9:
        offsets.append(offset)
        offset += hop
    windows = [(start + o, start + o + window) for o in offsets]
    if abs(windows[-1][1] - end) > 1e-6:          # one extra window ending exactly at the clip end
        windows.append((end - window, end))
    return windows


def b_joined(start, end, window=paths.B_WINDOW_S):
    duration = end - start
    if duration <= window:
        return [(start, end)]
    n = int(math.floor(duration / window + 1e-9))
    windows = [(start + i * window, start + (i + 1) * window) for i in range(n)]
    if duration - n * window > 1e-6:              # the remaining partial window keeps the clip complete
        windows.append((start + n * window, end))
    return windows


def frame_range(model_times, start, end):
    """Indices of the 30 Hz input.mp4 frames whose (reference-clock) time lies inside [start, end]."""
    index = np.flatnonzero((model_times >= start - 1e-9) & (model_times <= end + 1e-9))
    return int(index[0]), int(index[-1])


def build():
    clips, tables = [], dict(a_pieces=[], b_windows=[], b_joined=[])
    for scope in ['dev', 'eval']:
        root = paths.scope_root(scope)
        catalog = pd.read_csv(root / 'dataset_catalog.csv')
        for row in catalog.itertuples():
            folder = paths.Path(row.clip)
            clip = paths.read_json(folder / 'clip.json')
            timing = np.load(folder / 'timing.npz')
            model_times = timing['model_timestamps']
            start, end = float(row.paired_start_s), float(row.paired_end_s)
            if scope == 'dev' and row.subject not in paths.DEV_SUBJECTS or scope == 'eval' and row.subject in paths.DEV_SUBJECTS:
                raise ValueError('Development and evaluation participants are mixed in ' + str(root))
            if model_times[0] > start or model_times[-1] < end:
                raise ValueError('Paired interval is outside the video frames of ' + folder.name)
            clip_id = folder.name
            first, last = frame_range(model_times, start, end)
            clips.append(dict(scope=scope, clip_id=clip_id, subject=row.subject, task=row.task, condition=row.condition,
                              camera=row.camera, reference_camera=row.reference_camera, r0_folder=str(folder),
                              input_video=str((folder / 'input.mp4').resolve()), aligned=row.real_aligned_imu,
                              paired_start_s=start, paired_end_s=end, duration_s=end - start,
                              model_start_s=float(model_times[0]), model_end_s=float(model_times[-1]),
                              model_frames=len(model_times), first_frame=first, last_frame=last,
                              camera_offset_s=float(row.camera_offset_s), source_video=clip['source_video'],
                              a_pieces=len(a_pieces(start, end)), b_windows=len(b_upstream(start, end)),
                              b_joined=len(b_joined(start, end))))
            for name, rule in [('a_pieces', a_pieces), ('b_windows', b_upstream), ('b_joined', b_joined)]:
                parts = rule(start, end)
                for index, (a, b) in enumerate(parts):
                    f0, f1 = frame_range(model_times, a, b)
                    tables[name].append(dict(scope=scope, clip_id=clip_id, subject=row.subject, task=row.task,
                                             condition=row.condition, part=index, parts=len(parts),
                                             part_id=f'{clip_id}__{name[0]}{index:02d}', start_s=a, end_s=b,
                                             duration_s=b - a, first_frame=f0, last_frame=f1))
    return pd.DataFrame(clips), {name: pd.DataFrame(rows) for name, rows in tables.items()}


def summary(clips):
    rows = []
    for scope in ['dev', 'eval']:
        selected = clips[clips.scope == scope]
        for task, condition in paths.TASKS:
            part = selected[(selected.task == task) & (selected.condition == condition)]
            rows.append(dict(scope=scope, task=paths.TASK_LABEL[task, condition], clips=len(part), participants=part.subject.nunique(),
                             a_pieces=int(part.a_pieces.sum()), clips_split_for_a=int((part.a_pieces > 1).sum()),
                             b_upstream_windows=int(part.b_windows.sum()), b_joined_windows=int(part.b_joined.sum()),
                             median_duration_s=round(float(part.duration_s.median()), 2), max_duration_s=round(float(part.duration_s.max()), 2)))
        rows.append(dict(scope=scope, task='Total', clips=len(selected), participants=selected.subject.nunique(),
                         a_pieces=int(selected.a_pieces.sum()), clips_split_for_a=int((selected.a_pieces > 1).sum()),
                         b_upstream_windows=int(selected.b_windows.sum()), b_joined_windows=int(selected.b_joined.sum()),
                         median_duration_s=round(float(selected.duration_s.median()), 2), max_duration_s=round(float(selected.duration_s.max()), 2)))
    return pd.DataFrame(rows)


def load(name='clips', scope=None):
    table = pd.read_csv(paths.RESULTS / 'manifest' / f'{name}.csv')
    return table if scope is None else table[table.scope == scope].reset_index(drop=True)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    output = paths.RESULTS / 'manifest'
    output.mkdir(parents=True, exist_ok=True)
    clips, tables = build()
    clips.to_csv(output / 'clips.csv', index=False)
    for name, table in tables.items():
        table.to_csv(output / f'{name}.csv', index=False)
    table = summary(clips)
    table.to_csv(output / 'summary.csv', index=False)
    print(table.to_string(index=False))
    expected = dict(eval=(237, 401, 1248, 798), dev=(40, 72, 232, 148))   # PLAN.md section 3
    for scope, numbers in expected.items():
        total = table[(table.scope == scope) & (table.task == 'Total')].iloc[0]
        found = (total.clips, total.a_pieces, total.b_upstream_windows, total.b_joined_windows)
        if tuple(int(v) for v in found) != numbers:
            raise SystemExit(f'Manifest for {scope} is {found}, but the plan states {numbers}')
    print('Manifest matches the counts in PLAN.md section 3.')


if __name__ == '__main__':
    main()
