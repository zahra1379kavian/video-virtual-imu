"""A1-A2 job: ask the vision-language model for the Semantic Motion Program of every piece.

Per piece: 32 frames (512 x 512) -> the paper's prompt -> 5 sampled answers (temperature 0.7).
Raw answers are saved; parsing and aggregation are a separate CPU step (`build_smp.py`).
The job can be stopped and restarted: finished pieces are skipped.

Run (envs/kimodo, both GPUs):
    $PY -m method_a.run_describe --scope dev
"""
import argparse
import hashlib
import time

from sensor_reconstruction.evaluation.route_comparison import inputs, manifest, paths

from . import smp, vlm

BASE_SEED = 20261110


def piece_seed(part_id):
    return BASE_SEED + int(hashlib.sha1(part_id.encode()).hexdigest()[:6], 16)


def output_folder(scope):
    return paths.ROUTES / 'A' / scope / 'smp'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--tasks', nargs='*')
    args = parser.parse_args()
    pieces = manifest.load('a_pieces', args.scope)
    if args.tasks:
        pieces = pieces[pieces.task.isin(args.tasks)]
    folder = output_folder(args.scope)
    folder.mkdir(parents=True, exist_ok=True)
    todo = [row for row in pieces.itertuples() if not (folder / f'{row.part_id}.json').is_file()][:args.limit]
    print(f'{len(pieces)} pieces, {len(todo)} to do', flush=True)
    if not todo:
        return
    model = vlm.QwenVL()
    for count, row in enumerate(todo, 1):
        started = time.time()
        meta = inputs.load_meta(args.scope, row.clip_id)
        offset = meta['source_frames'][0]
        video = inputs.input_folder(args.scope, row.clip_id) / 'person.mp4'
        frames, indices = vlm.sample_frames(video, row.first_frame - offset, row.last_frame - offset)
        span = (indices[-1] - indices[0]) / meta['fps']
        rate = (len(indices) - 1) / span if span > 0 else meta['fps']
        seed = piece_seed(row.part_id)
        answers, prompt_tokens = model.ask(frames, smp.FULL_PROMPT, rate, seed=seed)
        paths.write_json(folder / f'{row.part_id}.json', dict(
            part_id=row.part_id, clip_id=row.clip_id, subject=row.subject, task=row.task, condition=row.condition,
            start_s=row.start_s, end_s=row.end_s, frames_sampled=indices, frame_side_px=vlm.SIDE, frame_rate_given=rate,
            model=str(vlm.MODEL), dtype=model.dtype, queries=vlm.QUERIES, temperature=vlm.TEMPERATURE, max_new_tokens=vlm.MAX_NEW_TOKENS,
            seed=seed, prompt_tokens=prompt_tokens, seconds=round(time.time() - started, 1), answers=answers))
        print(f'[{count}/{len(todo)}] {row.part_id} {time.time() - started:.0f} s', flush=True)
    print('DESCRIBE DONE', flush=True)


if __name__ == '__main__':
    main()
