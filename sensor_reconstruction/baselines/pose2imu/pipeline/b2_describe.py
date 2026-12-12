"""B2: one sentence per 5 s window with upstream's `describe-windows` (Qwen3-VL-8B, upstream prompt templates).

Upstream's function `robot_emotions_vlm.window_descriptions.describe_windows` is called unchanged, one clip at
a time so that the job can be resumed: 5 s windows every 2.5 s, 48 frames per window, temperature 0.2,
top-p 0.9, at most 384 new tokens (all upstream defaults). Only the way the model is placed on the cards
differs: float16, weights spread over both 24 GB cards from the pinned local snapshot.

Run:  $PY -m POSE2IMU.b2_describe --scope dev            (envs/kimodo, both GPUs)
"""
import argparse
import time

from . import common
from sensor_reconstruction.evaluation.route_comparison import paths

QWEN = paths.HF_HOME / 'hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'
SETTINGS = dict(window_sec=5.0, window_hop_sec=2.5, num_video_frames=48, max_new_tokens=384, temperature=0.2, top_p=0.9)


def backend():
    """Upstream's Qwen backend; `load` repeats upstream's code with a memory limit per card added."""
    from robot_emotions_vlm.qwen_backend import QwenGenerationConfig, QwenVideoBackend

    class TwoCardBackend(QwenVideoBackend):
        def load(self):
            if self._model is not None and self._processor is not None:
                return
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            self._processor = AutoProcessor.from_pretrained(self.config.model_id, local_files_only=True)
            if getattr(self._processor, 'video_processor', None) is not None:
                setattr(self._processor.video_processor, 'fps', None)          # as upstream
            self._model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.config.model_id, local_files_only=True, device_map='auto', torch_dtype=torch.float16,
                attn_implementation=self.config.attn_implementation, max_memory={i: '10GiB' for i in range(torch.cuda.device_count())})

    config = QwenGenerationConfig(model_id=str(QWEN), local_files_only=True, device_map='auto', torch_dtype='float16',
                                  num_video_frames=SETTINGS['num_video_frames'], max_new_tokens=SETTINGS['max_new_tokens'],
                                  temperature=SETTINGS['temperature'], top_p=SETTINGS['top_p'])
    return TwoCardBackend(config)


def output_folder(scope):
    return common.route_root(scope) / 'qwen'


def merge(scope):
    """One catalog and one description manifest for all finished clips (the files upstream's next commands read)."""
    folder = output_folder(scope)
    catalog, descriptions = [], []
    for clip in sorted(p for p in folder.iterdir() if p.is_dir()):
        if (clip / 'kimodo_window_prompt_catalog.jsonl').is_file():
            catalog += common.read_jsonl(clip / 'kimodo_window_prompt_catalog.jsonl')
            descriptions += common.read_jsonl(clip / 'window_description_manifest.jsonl')
    common.write_jsonl(folder / 'kimodo_window_prompt_catalog.jsonl', catalog)
    common.write_jsonl(folder / 'window_description_manifest.jsonl', descriptions)
    return catalog, descriptions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    common.use_upstream()
    import torch
    from robot_emotions_vlm.window_descriptions import describe_windows

    manifest = common.route_root(args.scope) / 'pose3d_manifest.jsonl'
    clips = [row['clip_id'] for row in common.read_jsonl(manifest)]
    folder = output_folder(args.scope)
    todo = [clip for clip in clips if not (folder / clip / 'kimodo_window_prompt_catalog.jsonl').is_file()][:args.limit]
    print(f'{len(clips)} clips with pose, {len(todo)} to describe', flush=True)
    model = backend() if todo else None
    for count, clip in enumerate(todo, 1):
        started = time.time()
        torch.manual_seed(20261110 + count)
        torch.cuda.manual_seed_all(20261110 + count)
        summary = describe_windows(pose3d_manifest_path=manifest, output_dir=folder / clip, clip_ids=[clip], backend=model, model_id=str(QWEN),
                                   local_files_only=True, torch_dtype='float16', window_sec=SETTINGS['window_sec'],
                                   window_hop_sec=SETTINGS['window_hop_sec'], num_video_frames=SETTINGS['num_video_frames'],
                                   max_new_tokens=SETTINGS['max_new_tokens'], temperature=SETTINGS['temperature'], top_p=SETTINGS['top_p'])
        counts = {k: summary.get(k) for k in ['num_windows', 'num_ok', 'num_warning', 'num_fail'] if k in summary}
        print(f'[{count}/{len(todo)}] {clip} {counts} {time.time() - started:.0f} s', flush=True)
    catalog, descriptions = merge(args.scope)
    status = {}
    for row in descriptions:
        status[row.get('status', '?')] = status.get(row.get('status', '?'), 0) + 1
    paths.write_json(paths.RESULTS / 'POSE2IMU' / f'{args.scope}_b2_describe.json', dict(clips=len(clips), windows=len(descriptions), catalog_entries=len(catalog),
                     window_status=status, settings=SETTINGS, model=str(QWEN), dtype='float16', upstream_commit=common.UPSTREAM_COMMIT))
    print(f'DESCRIBE DONE: {len(descriptions)} windows, status {status}, {len(catalog)} catalog entries', flush=True)


if __name__ == '__main__':
    main()
