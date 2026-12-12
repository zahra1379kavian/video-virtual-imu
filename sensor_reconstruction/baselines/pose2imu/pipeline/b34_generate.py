"""B3 + B4: anchors and Kimodo generation with upstream's functions, unchanged.

B3  `build_anchor_catalog` (the function behind `build-anchor-catalog`): dense pelvis floor path per window
    (straight line when the window moves less than 5 cm, heading only from 10 cm), plus 5 hand/foot keyframes,
    as in upstream's main README command. `--effectors 0` gives the B-path diagnostic.
B4  `generate_kimodo_from_catalog` (the function behind `generate-kimodo`): Kimodo-SMPLX-RP-v1, 100 steps,
    default guidance, post-processing on. Upstream uses one seed (123) for every window; here the same call
    is made once per fixed seed, each into its own folder (upstream overwrites samples that share a folder).

Run (envs/kimodo; one process per GPU):
    $PY -m POSE2IMU.b34_generate --scope dev --anchors                          B3, no GPU needed
    CUDA_VISIBLE_DEVICES=0 $PY -m POSE2IMU.b34_generate --scope dev --shard 0/2  B4
"""
import argparse
import os
import time

import pandas as pd

from . import common
from sensor_reconstruction.evaluation.route_comparison import paths

MODEL = 'Kimodo-SMPLX-RP-v1'
KIMODO_SNAPSHOT = paths.HF_HOME / 'hub/models--nvidia--Kimodo-SMPLX-RP-v1/snapshots/1419ba56b734c48bbafb41fefa84088ca94583b5'
STEPS = 100


def anchors_folder(scope, effectors=5):
    return common.route_root(scope) / ('anchors' if effectors == 5 else f'anchors_effectors_{effectors}')


def kimodo_folder(scope, seed, effectors=5):
    return common.route_root(scope) / ('kimodo' if effectors == 5 else f'kimodo_effectors_{effectors}') / f'seed_{seed}'


def kimodo_environment():
    common.use_upstream()
    os.environ.setdefault('LOCAL_CACHE', 'true')            # use the pinned local snapshots, no online check
    os.environ.setdefault('TEXT_ENCODER_MODE', 'local')     # LLM2Vec (Llama-3-8B) in this process, as upstream's default


class MetadataRuntime:
    """What `build_anchor_catalog` needs from Kimodo (frame rate, names) without loading the 17 GB of weights."""

    default_model = MODEL

    def __init__(self):
        import yaml
        from kimodo.model.registry import get_model_info, resolve_model_name
        self.get_model_info, self._resolve = get_model_info, resolve_model_name
        config = yaml.safe_load((KIMODO_SNAPSHOT / 'config.yaml').read_text())
        self.fps = float(self._find(config, 'fps'))

    def _find(self, node, key):
        if isinstance(node, dict):
            if key in node:
                return node[key]
            for value in node.values():
                found = self._find(value, key)
                if found is not None:
                    return found
        return None

    def resolve_device(self):
        return 'cpu'

    def load_model(self, name, device=None, default_family='Kimodo', return_resolved_name=False):
        resolved = self._resolve(name, default_family)
        model = type('KimodoMetadata', (), dict(fps=self.fps))()
        return (model, resolved) if return_resolved_name else model


def cached_runtime():
    """Upstream's Kimodo bridge; the loaded model is kept between calls (upstream reloads it on every call)."""
    from robot_emotions_vlm.kimodo_generation import _KimodoRuntime
    runtime = _KimodoRuntime()
    loader, cache = runtime.load_model, {}

    def load_model(name, **keywords):
        key = (name, tuple(sorted(keywords.items())))
        if key not in cache:
            cache[key] = loader(name, **keywords)
        return cache[key]
    runtime.load_model = load_model
    return runtime


def build_anchors(scope, effectors):
    kimodo_environment()
    from robot_emotions_vlm.anchor_catalog import build_anchor_catalog
    folder = anchors_folder(scope, effectors)
    summary = build_anchor_catalog(pose3d_manifest_path=common.route_root(scope) / 'pose3d_manifest.jsonl',
                                   qwen_window_catalog_path=common.route_root(scope) / 'qwen/kimodo_window_prompt_catalog.jsonl',
                                   output_dir=folder, model_name=MODEL, effector_keyframes=effectors, runtime=MetadataRuntime())
    rows = []
    lookup = common.lookup(scope)
    for entry in common.read_jsonl(folder / 'kimodo_anchor_catalog.jsonl'):
        trace = paths.read_json(folder / entry['prompt_id'] / 'traceability.json')
        clip = lookup.loc[entry['reference_clip_id']]
        rows.append(dict(prompt_id=entry['prompt_id'], clip_id=clip.clip_id, subject=clip.subject, task=clip.task, condition=clip.condition,
                         start_sec=entry['window']['start_sec'], end_sec=entry['window']['end_sec'], prompt_text=entry['prompt_text'],
                         root2d_mode=trace.get('root2d_motion_mode'), root_net_displacement_m=trace.get('root2d_net_displacement_m'),
                         heading_enabled=bool(trace.get('heading_enabled')), effector_keyframes=bool(trace.get('effector_keyframes_enabled')),
                         constraint_types=';'.join(trace.get('constraint_types', []))))
    table = pd.DataFrame(rows)
    suffix = '' if effectors == 5 else f'_effectors_{effectors}'
    table.to_csv(paths.RESULTS / 'POSE2IMU' / f'{scope}_b3_anchors{suffix}.csv', index=False)
    by_task = table.groupby('task').agg(windows=('prompt_id', 'count'), path_replaced_by_straight_line=('root2d_mode', lambda s: float((s == 'stabilized_linear').mean())),
                                        heading_given=('heading_enabled', 'mean'))
    print(f'anchors: {summary["num_ok"]} windows from {summary["num_input_clips"]} clips, target fps {summary["target_fps"]}')
    print(table.root2d_mode.value_counts(dropna=False).to_string())
    print(by_task.round(3).to_string())
    return table


def generate(scope, shard, shards, effectors, seeds, limit=None):
    kimodo_environment()
    from robot_emotions_vlm.kimodo_generation import generate_kimodo_from_catalog
    catalog = anchors_folder(scope, effectors) / 'kimodo_anchor_catalog.jsonl'
    entries = common.read_jsonl(catalog)
    clips = sorted({entry['reference_clip_id'] for entry in entries})
    clips = [clip for index, clip in enumerate(clips) if index % shards == shard]
    def finished(seed, clip):
        summary = kimodo_folder(scope, seed, effectors) / clip / 'kimodo_generation_summary.json'
        return summary.is_file() and paths.read_json(summary).get('num_fail', 1) == 0          # a clip with failed windows is generated again
    jobs = [(seed, clip) for seed in seeds for clip in clips if not finished(seed, clip)][:limit]
    print(f'{len(jobs)} (seed, clip) jobs on shard {shard}/{shards}', flush=True)
    if not jobs:
        return
    runtime = cached_runtime()
    for count, (seed, clip) in enumerate(jobs, 1):
        started = time.time()
        prompts = [entry['prompt_id'] for entry in entries if entry['reference_clip_id'] == clip]
        summary = generate_kimodo_from_catalog(catalog_path=catalog, output_dir=kimodo_folder(scope, seed, effectors) / clip, prompt_ids=prompts,
                                               model_name=MODEL, duration_sec=5.0, diffusion_steps=STEPS, seed=seed, num_samples=1, runtime=runtime)
        counts = {k: summary.get(k) for k in ['num_ok', 'num_warning', 'num_fail'] if k in summary}
        print(f'[{count}/{len(jobs)}] seed {seed} {clip} windows {len(prompts)} {counts} {time.time() - started:.0f} s', flush=True)
    print('KIMODO DONE', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--anchors', action='store_true')
    parser.add_argument('--effectors', type=int, default=5)
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--seeds', type=int, nargs='*', default=paths.SEEDS)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.anchors:
        build_anchors(args.scope, args.effectors)
        return
    shard, shards = map(int, args.shard.split('/'))
    generate(args.scope, shard, shards, args.effectors, args.seeds, args.limit)


if __name__ == '__main__':
    main()
