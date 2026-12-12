"""B4, joined version (OUR ADAPTATION, not part of upstream): one continuous Kimodo motion per clip.

Upstream stops at independent 5 s windows. Features that need the whole task (five-rise time, turn time) need one
motion per clip, so the clip is cut into consecutive, non-overlapping 5 s segments and generated with Kimodo's own
chaining (`multi_prompt=True`): every segment starts from the last frames of the previous one (Kimodo's default
5 transition frames). Everything else is reused from the published pipeline:
  * the sentence of a segment is the Qwen sentence of the upstream window that overlaps it most
    (segments start at the same times as every second upstream window);
  * the anchors of a segment come from upstream's own rule function (`_build_window_constraints_payload`,
    floor path + 5 hand/foot keyframes), shifted so that consecutive floor paths connect.
A remainder shorter than 1.5 s is added to the last segment. A clip of one upstream window is not joined: its
published window motion is copied. Joined clips are flagged in `generation_config.json`.

Run (envs/kimodo, one process per GPU):
    CUDA_VISIBLE_DEVICES=0 $PY -m POSE2IMU.b4_joined --scope dev --shard 0/2
"""
import argparse
import json
import shutil
import time
import traceback

import numpy as np

from . import b34_generate, common
from sensor_reconstruction.evaluation.route_comparison import paths

SEGMENT_S, MIN_REMAINDER_S = 5.0, 1.5


def joined_folder(scope, seed, clip):
    return common.route_root(scope) / 'kimodo_joined' / f'seed_{seed}' / clip


def segments(total):
    """Consecutive 5 s segments over [0, total]; a short remainder is merged into the last segment."""
    if total <= SEGMENT_S + MIN_REMAINDER_S:
        return [(0.0, total)]
    count = int(np.floor(total / SEGMENT_S + 1e-9))
    edges = [i * SEGMENT_S for i in range(count)] + [total]
    if total - count * SEGMENT_S >= MIN_REMAINDER_S:
        edges = [i * SEGMENT_S for i in range(count + 1)] + [total]
    return list(zip(edges[:-1], edges[1:]))


def clip_plan(scope, clip, pose_entry, entries, target_fps, model_name, skeleton_name):
    """Segments, sentences and clip-level constraints for one clip."""
    from robot_emotions_vlm.anchor_catalog import _build_window_constraints_payload, _CachedPoseClip, _require_root_translation
    from robot_emotions_vlm.windowing import WindowSpec, _resolve_total_duration, load_pose_sequence3d, resolve_source_times
    sequence = load_pose_sequence3d(pose_entry['artifacts']['pose3d_npz_path'])
    times = resolve_source_times(sequence)
    cached = _CachedPoseClip(sequence=sequence, source_times=times, root_translation_m=_require_root_translation(sequence, paths.Path(pose_entry['artifacts']['pose3d_npz_path'])),
                             root_alignment_max_error_m=0.0)
    total = _resolve_total_duration(times)
    plan, constraints, frame_offset, xz_offset = [], [], 0, np.zeros(2)
    for index, (start, end) in enumerate(segments(total)):
        first, last = int(np.searchsorted(times, start, side='left')), int(np.searchsorted(times, end, side='left'))
        window = WindowSpec(window_index=index, prompt_id=f'{clip}__j{index:03d}', start_sec=round(start, 6), end_sec=round(end, 6),
                            duration_sec=round(end - start, 6), source_start_index=first, source_end_index=max(last, first + 1))
        payload, trace = _build_window_constraints_payload(cached=cached, pose3d_npz_path=paths.Path(pose_entry['artifacts']['pose3d_npz_path']), window=window,
                                                           target_fps=target_fps, target_model=model_name, target_skeleton=skeleton_name, effector_keyframes=5)
        frames = int(trace['num_target_frames'])
        end_of_path = np.zeros(2)
        for constraint in payload:
            constraint = dict(constraint)
            constraint['frame_indices'] = [int(f) + frame_offset for f in constraint['frame_indices']]
            root = np.asarray(constraint['smooth_root_2d'], float)
            if constraint['type'] == 'root2d':
                end_of_path = root[-1].copy()
            constraint['smooth_root_2d'] = (root + xz_offset).tolist()
            if 'global_joints_positions' in constraint:
                joints = np.asarray(constraint['global_joints_positions'], float)
                joints[..., [0, 2]] += xz_offset
                constraint['global_joints_positions'] = joints.tolist()
            constraints.append(constraint)
        overlap = lambda e: min(end, e['window']['end_sec']) - max(start, e['window']['start_sec'])
        source = max(entries, key=overlap)
        plan.append(dict(segment=index, start_sec=start, end_sec=end, frames=frames, sentence=source['prompt_text'], sentence_from=source['prompt_id'],
                         root2d_mode=trace['root2d_motion_mode'], heading=bool(trace['heading_enabled'])))
        frame_offset += frames
        xz_offset = xz_offset + end_of_path
    return plan, constraints, total


def keep_cropped_constraints_on_device():
    """Kimodo's chaining crops every constraint per segment (`crop_move`). For hand/foot constraints the cropped copy
    gets its joint-index tensors on the CPU while the frames stay on the GPU, and generation stops with a device
    error. The copy is moved to the device of the original; nothing else changes."""
    from kimodo import constraints as kimodo_constraints
    base = kimodo_constraints.EndEffectorConstraintSet
    if getattr(base.crop_move, '_device_safe', False):
        return
    original = base.crop_move

    def crop_move(self, start, end):
        cropped = original(self, start, end)
        cropped.to(device=self.frame_indices.device)
        return cropped
    crop_move._device_safe = True
    base.crop_move = crop_move


def generate_clip(runtime, scope, clip, seed, pose_entry, entries):
    folder = joined_folder(scope, seed, clip)
    if (folder / 'generation_config.json').is_file():
        return 'reused'
    folder.mkdir(parents=True, exist_ok=True)
    if len(entries) == 1:                                                     # one upstream window: as published, nothing to join
        source = b34_generate.kimodo_folder(scope, seed) / clip / entries[0]['prompt_id']
        if not (source / 'motion.npz').is_file():
            return 'window motion missing'
        shutil.copyfile(source / 'motion.npz', folder / 'motion.npz')
        config = paths.read_json(source / 'generation_config.json') | dict(joined=False, copied_from=str(source))
        paths.write_json(folder / 'generation_config.json', config)
        return 'copied single window'
    device = runtime.resolve_device()
    model, resolved = runtime.load_model(b34_generate.MODEL, device=device, default_family='Kimodo', return_resolved_name=True)
    info = runtime.get_model_info(resolved)
    plan, constraints, total = clip_plan(scope, clip, pose_entry, entries, float(model.fps), info.display_name, info.skeleton)
    (folder / 'constraints.json').write_text(json.dumps(constraints))
    loaded = runtime.load_constraints(str(folder / 'constraints.json'), skeleton=model.skeleton, device=device)
    runtime.seed_everything(int(seed))
    output = model([p['sentence'] for p in plan], [p['frames'] for p in plan], num_denoising_steps=b34_generate.STEPS, constraint_lst=loaded,
                   num_samples=1, multi_prompt=True, post_processing=True, return_numpy=True)
    runtime.save_outputs(output=output, output_stem=folder / 'motion', resolved_model=resolved, skeleton=model.skeleton, fps=float(model.fps),
                         export_bvh=False, device=device)
    paths.write_json(folder / 'generation_config.json', dict(
        prompt_id=clip, reference_clip_id=clip, joined=True, method='Kimodo multi_prompt chaining (5 transition frames); upstream anchor rules per 5 s segment',
        resolved_model=resolved, effective_seed=int(seed), fps=float(model.fps), effective_num_frames=int(sum(p['frames'] for p in plan)),
        effective_duration_sec=float(total), diffusion_steps=b34_generate.STEPS, effective_post_processing=True, segments=plan))
    return f'joined {len(plan)} segments'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--seeds', type=int, nargs='*', default=paths.SEEDS)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    shard, shards = map(int, args.shard.split('/'))
    b34_generate.kimodo_environment()
    pose = {row['clip_id']: row for row in common.read_jsonl(common.route_root(args.scope) / 'pose3d_manifest.jsonl')}
    catalog = common.read_jsonl(b34_generate.anchors_folder(args.scope) / 'kimodo_anchor_catalog.jsonl')
    by_clip = {}
    for entry in catalog:
        by_clip.setdefault(entry['reference_clip_id'], []).append(entry)
    clips = [clip for index, clip in enumerate(sorted(by_clip)) if index % shards == shard]
    jobs = [(seed, clip) for seed in args.seeds for clip in clips if not (joined_folder(args.scope, seed, clip) / 'generation_config.json').is_file()][:args.limit]
    print(f'{len(jobs)} (seed, clip) jobs on shard {shard}/{shards}', flush=True)
    runtime = b34_generate.cached_runtime() if jobs else None
    if jobs:
        keep_cropped_constraints_on_device()
    for count, (seed, clip) in enumerate(jobs, 1):
        started = time.time()
        try:
            status = generate_clip(runtime, args.scope, clip, seed, pose[clip], by_clip[clip])
        except Exception:
            status = 'FAILED'
            folder = joined_folder(args.scope, seed, clip)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'error_trace.txt').write_text(traceback.format_exc())
        print(f'[{count}/{len(jobs)}] seed {seed} {clip}: {status} {time.time() - started:.0f} s', flush=True)
    print('JOINED DONE', flush=True)


if __name__ == '__main__':
    main()
