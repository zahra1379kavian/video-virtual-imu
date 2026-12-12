"""A7 job: text prompt -> HY-Motion 1.0 motion, five fixed seeds per piece (environment: envs/vsmp).

Length: the piece length plus the few frames IMUSim's splines need at each end (4 before, 3 after),
at most 360 frames (12 s, HY-Motion's training length). The saved `frame_times` put the motion on
the piece's own interval of the clip clock; there is no frame-by-frame link to the video.

Run:  $PY -m method_a.run_motion --scope dev --device cuda:0 --shard 0/2
      $PY -m method_a.run_motion --scope dev --route A-text
"""
import argparse
import math
import time

import numpy as np

from sensor_reconstruction.evaluation.route_comparison import manifest, paths

from . import hymotion_backend as hy

LEAD_FRAMES, TAIL_FRAMES = 4, 3          # measured: IMUSim's valid range starts 4 frames in and ends 3 frames early


def frame_plan(start, end):
    """Number of frames and their times so that IMUSim's valid range covers [start, end] whenever 12 s allow it."""
    duration = end - start
    frames = min(hy.MAX_FRAMES, math.ceil(duration * hy.FPS - 1e-9) + 1 + LEAD_FRAMES + TAIL_FRAMES)
    usable = (frames - 1 - LEAD_FRAMES - TAIL_FRAMES) / hy.FPS
    first = start - LEAD_FRAMES / hy.FPS - (usable - duration) / 2
    return frames, first + np.arange(frames) / hy.FPS


def motion_folder(scope, route='A'):
    return paths.ROUTES / route / scope / 'motion'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--route', choices=['A', 'A-text'], default='A')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split('/'))
    pieces = manifest.load('a_pieces', args.scope)
    source = paths.ROUTES / args.route / args.scope / 'smp_final'
    folder = motion_folder(args.scope, args.route)
    folder.mkdir(parents=True, exist_ok=True)
    cache = paths.ROUTES / 'A' / 'hymotion_text_cache'
    jobs = []
    for index, row in enumerate(pieces.itertuples()):
        if index % shards != shard or not (source / f'{row.part_id}.json').is_file() or (folder / f'{row.part_id}.npz').is_file():
            continue
        jobs.append((row, paths.read_json(source / f'{row.part_id}.json')['prompt']))
    jobs = jobs[:args.limit]
    print(f'{len(jobs)} pieces to generate on {args.device}', flush=True)
    if not jobs:
        return
    hy.encode_prompts([prompt for _, prompt in jobs], cache, args.device)
    pipeline, settings = hy.build_pipeline(args.device)
    paths.write_json(folder.parent / f'motion_settings_{shard}.json', settings | dict(seeds=paths.SEEDS, lead_frames=LEAD_FRAMES, tail_frames=TAIL_FRAMES,
                     prompt_rewrite=False, duration_prediction=False, upstream_commit='4e426f5a1021cbcf7f375458c37b840ee7225229', revisions=hy.REVISIONS))
    for count, (row, prompt) in enumerate(jobs, 1):
        started = time.time()
        frames, times = frame_plan(row.start_s, row.end_s)
        out = hy.generate(pipeline, prompt, paths.SEEDS, frames, cache)
        np.savez_compressed(folder / f'{row.part_id}.npz', local_rotations=out['local_rotations'].astype(np.float32),
                            translation=out['translation'].astype(np.float32), rest=out['rest'], parents=out['parents'],
                            frame_times=times, seeds=np.array(paths.SEEDS), prompt=prompt, fps=hy.FPS,
                            piece_start_s=row.start_s, piece_end_s=row.end_s)
        print(f'[{count}/{len(jobs)}] {row.part_id} {frames} frames {time.time() - started:.0f} s', flush=True)
    print('MOTION DONE', flush=True)


if __name__ == '__main__':
    main()
