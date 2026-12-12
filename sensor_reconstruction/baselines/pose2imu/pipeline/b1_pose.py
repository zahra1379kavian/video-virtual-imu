"""B1: 3D pose per clip with upstream's `export-pose3d` chain (ViTPose-B -> MotionBERT -> metric scaling -> root).

Upstream's own scanner only reads the RobotEmotions folder layout, so this driver calls the function behind
the command, `pose_module.pipeline.run_pose3d_pipeline`, with upstream defaults (20 frames/s, ViTPose-B,
MotionBERT), once per clip, and writes the `pose3d_manifest.jsonl` that the next upstream commands read.

Input video: the shared participant-centred clip (768 px). A check compares the person that upstream
tracked with R0's participant box, because upstream keeps "the best track" and other people are in the room.

Run:  $PY -m POSE2IMU.b1_pose --scope dev           (envs/kimodo; starts envs/openmmlab itself)
"""
import argparse
import time
import traceback

import numpy as np

from . import common
from sensor_reconstruction.evaluation.route_comparison import inputs, paths


def clip_folder(scope, row):
    return common.route_root(scope) / 'pose' / row.domain / f'user_{row.user_id:02d}' / row.b_clip_id


def qwen_video(scope, clip_id):
    """A 448 px copy of the clip video for the window descriptions (memory limit of the two 24 GB cards)."""
    import av
    source = inputs.input_folder(scope, clip_id) / 'person.mp4'
    target = inputs.input_folder(scope, clip_id) / f'person_{common.QWEN_SIDE}.mp4'
    if target.is_file():
        return target
    temporary = target.with_suffix('.tmp.mp4')
    with av.open(str(source)) as reader, av.open(str(temporary), 'w') as writer:
        stream = writer.add_stream('libx264', rate=30)
        stream.width = stream.height = common.QWEN_SIDE
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf': '18', 'preset': 'veryfast', 'threads': '2'}
        for frame in reader.decode(video=0):
            small = frame.reformat(common.QWEN_SIDE, common.QWEN_SIDE, format='rgb24', interpolation='AREA')
            for packet in stream.encode(av.VideoFrame.from_ndarray(small.to_ndarray(), format='rgb24')):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    temporary.replace(target)
    return target


def track_check(scope, row, pose2d_path):
    """Share of frames in which upstream's tracked person overlaps R0's participant box (IoU > 0.3)."""
    meta = inputs.load_meta(scope, row.clip_id)
    timing = np.load(paths.Path(row.r0_folder) / 'timing.npz')
    boxes = timing['bbx_xyxy'][meta['source_frames'][0]:meta['source_frames'][1] + 1].astype(float)
    boxes = (boxes - [meta['crop_left_px'], meta['crop_top_px']] * 2) * meta['scale']
    data = np.load(pose2d_path, allow_pickle=False)
    keypoints, frames = np.load(paths.Path(pose2d_path).parent / '2d_keypoints_raw.npy')[..., :2], data['frame_indices']      # pixels
    overlaps = []
    for points, index in zip(keypoints, frames):
        points = points[np.isfinite(points).all(1)]
        if len(points) < 5 or index >= len(boxes):
            continue
        a = np.r_[points.min(0), points.max(0)]
        b = boxes[int(index)]
        inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        overlaps.append(inter / union if union > 0 else 0)
    overlaps = np.array(overlaps)
    return dict(frames_checked=int(len(overlaps)), median_iou=float(np.median(overlaps)) if len(overlaps) else None,
                share_on_participant=float((overlaps > .3).mean()) if len(overlaps) else None)


def participant_only_video(scope, row):
    """The same clip with everything outside R0's participant box (enlarged 1.2x, per frame) blacked out.

    Used only when upstream tracked another person: R0 was told which person is the participant, so the
    published pose step gets the same information. The participant's pixels are unchanged.
    """
    import av
    meta = inputs.load_meta(scope, row.clip_id)
    timing = np.load(paths.Path(row.r0_folder) / 'timing.npz')
    boxes = timing['bbx_xyxy'][meta['source_frames'][0]:meta['source_frames'][1] + 1].astype(float)
    boxes = (boxes - [meta['crop_left_px'], meta['crop_top_px']] * 2) * meta['scale']
    source = inputs.input_folder(scope, row.clip_id) / 'person.mp4'
    target = inputs.input_folder(scope, row.clip_id) / 'person_only.mp4'
    if target.is_file():
        return target
    temporary = target.with_suffix('.tmp.mp4')
    with av.open(str(source)) as reader, av.open(str(temporary), 'w') as writer:
        stream = writer.add_stream('libx264', rate=30)
        stream.width = stream.height = meta['side_px']
        stream.pix_fmt = 'yuv420p'
        stream.options = {'crf': '18', 'preset': 'veryfast', 'threads': '2'}
        for index, frame in enumerate(reader.decode(video=0)):
            image = frame.to_ndarray(format='rgb24')
            x0, y0, x1, y1 = boxes[min(index, len(boxes) - 1)]
            cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, 1.2 * (x1 - x0), 1.2 * (y1 - y0)
            a, b, c, d = (int(max(0, v)) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
            kept = np.zeros_like(image)
            kept[b:d, a:c] = image[b:d, a:c]
            for packet in stream.encode(av.VideoFrame.from_ndarray(kept, format='rgb24')):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    temporary.replace(target)
    return target


def fix_wrong_person(scope, minimum=0.9):
    """Second pass for clips in which upstream's best track is not the participant."""
    common.use_upstream()
    from pose_module.io.video_loader import read_video_metadata
    from pose_module.pipeline import run_pose3d_pipeline
    clips = common.clip_table(scope)
    for row in clips.itertuples():
        folder = clip_folder(scope, row)
        receipt = folder / 'b1_receipt.json'
        if not receipt.is_file():
            continue
        record = paths.read_json(receipt)
        share = (record.get('track_check') or {}).get('share_on_participant')
        if record['status'] != 'ok' or record.get('input') == 'participant_only' or share is None or share >= minimum:
            continue
        started = time.time()
        video = participant_only_video(scope, row)
        result = run_pose3d_pipeline(clip_id=row.b_clip_id, video_path=str(video), output_dir=folder / 'pose_participant_only', fps_target=20,
                                     save_debug=False, env_name='openmmlab', video_metadata=read_video_metadata(video), model_alias='vitpose-b')
        pose3d = folder / 'pose_participant_only/pose3d/pose3d.npz'
        check = track_check(scope, row, folder / 'pose_participant_only/pose2d/pose2d.npz')
        data = np.load(pose3d, allow_pickle=False)
        root = data['root_translation_m']
        record.update(first_pass=dict(pose3d_npz_path=record['pose3d_npz_path'], track_check=record['track_check']), input='participant_only',
                      pose3d_npz_path=str(pose3d), frames=int(data['num_frames']), duration_s=float(data['timestamps_sec'][-1] - data['timestamps_sec'][0]),
                      root_horizontal_path_m=float(np.linalg.norm(np.diff(root[:, [0, 2]], axis=0), axis=1).sum()),
                      root_net_displacement_m=float(np.linalg.norm(root[-1, [0, 2]] - root[0, [0, 2]])), track_check=check,
                      seconds_second_pass=round(time.time() - started, 1))
        paths.write_json(receipt, record)
        print(f'{row.b_clip_id} second pass with participant-only video: {check}', flush=True)
    write_manifest(scope, clips)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--fix-wrong-person', action='store_true', help='second pass for clips whose tracked person is not the participant')
    args = parser.parse_args()
    if args.fix_wrong_person:
        fix_wrong_person(args.scope)
        return
    shard, shards = map(int, args.shard.split('/'))
    common.use_upstream()
    from pose_module.io.video_loader import read_video_metadata
    from pose_module.pipeline import run_pose3d_pipeline

    clips = common.clip_table(args.scope)
    done = 0
    for index, row in enumerate(clips.itertuples()):
        if index % shards != shard:
            continue
        folder = clip_folder(args.scope, row)
        receipt = folder / 'b1_receipt.json'
        if receipt.is_file():
            continue
        if args.limit is not None and done >= args.limit:
            break
        done += 1
        started = time.time()
        video = inputs.input_folder(args.scope, row.clip_id) / 'person.mp4'
        try:
            result = run_pose3d_pipeline(clip_id=row.b_clip_id, video_path=str(video), output_dir=folder / 'pose', fps_target=20,
                                         save_debug=False, env_name='openmmlab', video_metadata=read_video_metadata(video), model_alias='vitpose-b')
            pose3d = folder / 'pose/pose3d/pose3d.npz'
            if not pose3d.is_file():
                raise FileNotFoundError(pose3d)
            data = np.load(pose3d, allow_pickle=False)
            root = data['root_translation_m']
            pose2d = folder / 'pose/pose2d/pose2d.npz'
            check = track_check(args.scope, row, pose2d) if pose2d.is_file() else {}
            record = dict(status='ok', b_clip_id=row.b_clip_id, clip_id=row.clip_id, pose3d_npz_path=str(pose3d), frames=int(data['num_frames']),
                          fps=float(data['fps']), duration_s=float(data['timestamps_sec'][-1] - data['timestamps_sec'][0]),
                          root_horizontal_path_m=float(np.linalg.norm(np.diff(root[:, [0, 2]], axis=0), axis=1).sum()),
                          root_net_displacement_m=float(np.linalg.norm(root[-1, [0, 2]] - root[0, [0, 2]])),
                          quality_status=str(result.get('quality_report', {}).get('status', '')), track_check=check,
                          qwen_video=str(qwen_video(args.scope, row.clip_id)), seconds=round(time.time() - started, 1))
        except Exception as error:
            record = dict(status='fail', b_clip_id=row.b_clip_id, clip_id=row.clip_id, error=repr(error), traceback=traceback.format_exc()[-1500:],
                          seconds=round(time.time() - started, 1))
        folder.mkdir(parents=True, exist_ok=True)
        paths.write_json(receipt, record)
        print(f'{row.b_clip_id} {record["status"]} {record["seconds"]} s {record.get("track_check", "")} {record.get("error", "")}', flush=True)
    write_manifest(args.scope, clips)


def write_manifest(scope, clips=None):
    """`pose3d_manifest.jsonl` in upstream's format for all clips whose pose is done."""
    clips = common.clip_table(scope) if clips is None else clips
    rows, summary = [], []
    for row in clips.itertuples():
        receipt = clip_folder(scope, row) / 'b1_receipt.json'
        if not receipt.is_file():
            continue
        record = paths.read_json(receipt)
        summary.append(record | dict(subject=row.subject, task=row.task, condition=row.condition))
        if record['status'] != 'ok':
            continue
        rows.append(dict(clip_id=row.b_clip_id, status='ok', domain=row.domain, user_id=int(row.user_id), tag_number=int(row.tag_number), take_id=None,
                         labels=dict(activity=common.TASK_LABEL[row.task]),
                         source=dict(video_path=str(qwen_video(scope, row.clip_id)), source_rel_dir=f'{row.domain}/user_{row.user_id:02d}/tag_{row.tag_number:02d}'),
                         video=dict(fps=30.0), artifacts=dict(pose3d_npz_path=record['pose3d_npz_path'])))
    common.write_jsonl(common.route_root(scope) / 'pose3d_manifest.jsonl', rows)
    import pandas as pd
    table = pd.json_normalize(summary)
    table.drop(columns=[c for c in ['traceback'] if c in table.columns]).to_csv(paths.RESULTS / 'POSE2IMU' / f'{scope}_b1_pose.csv', index=False)
    print(f'pose3d manifest: {len(rows)} ok of {len(summary)} processed ({len(clips)} clips)', flush=True)


if __name__ == '__main__':
    main()
