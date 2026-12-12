"""Count recorded and processed IMU/video availability without confusing missing stages with missing recordings."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import av
import pandas as pd


def audit_availability(data_root, output):
    rows = []
    tasks = {'walking', 'tug', 'sway_open', 'sway_close', '360_turn', 'sit_to_stand'}
    for number in range(1, 27):
        subject = f'Sub{number:03d}'
        folder = data_root / subject
        original = data_root.parent / 'N882A6' / subject / 'Video'
        source_videos = sorted(path for path in original.glob('*') if path.suffix.lower() in ['.avi', '.mp4', '.dav'])
        raw = sorted((folder / 'imu/rawData').glob('*.h5'))
        clean = sorted((folder / 'imu/cleanData').glob('*.h5'))
        clips = sorted(folder.glob('ch*/*.mp4'))
        poses = sorted(path for path in (folder / 'video_pose').glob('ch*/*/pose_clean.h5') if not (path.parent / '.pose_publish.json').exists())
        aligned = sorted((folder / 'imu/alignedData').glob('**/imu_aligned*.h5'))
        available_tasks = {path.stem.lower() for path in clips}
        missing = sorted(tasks - available_tasks)
        camera_tasks = {(path.parent.name, path.stem.lower()) for path in clips}
        missing_camera_tasks = [f'ch{camera}/{task}' for camera in range(1, 6) for task in sorted(tasks) if (f'ch{camera}', task) not in camera_tasks]
        notes = []
        if not clips and source_videos:
            notes.append('Original video present; converted task clips unavailable')
        if clips and not poses:
            notes.append('Task videos present; pose extraction unavailable')
        if raw and not aligned:
            notes.append('IMU recordings present; video alignment unavailable')
        if missing:
            notes.append('Missing task clips: ' + ';'.join(missing))
        decoded = False
        if source_videos:
            with av.open(str(source_videos[0])) as container:
                decoded = next(container.decode(video=0), None) is not None
        feature_path = output / subject / 'features.csv'
        features = pd.read_csv(feature_path, dtype=str, keep_default_na=False) if feature_path.is_file() else pd.DataFrame(columns=['modality', 'analysis_scope'])
        native_rows = features['analysis_scope'].eq('native_imu_only').sum() if 'analysis_scope' in features else 0
        rows.append(dict(subject=subject,imu_recordings=len(raw),clean_imu_trials=len(clean),original_video_files=len(source_videos),original_video_first_file_decodes=decoded,original_video_formats=';'.join(sorted({path.suffix.lower() for path in source_videos})),task_video_clips=len(clips),pose_clips=len(poses),aligned_imu_exports=len(aligned),imu_recording_missing=not raw,original_video_missing=not source_videos,task_video_missing=not clips,pose_missing=not poses,alignment_missing=not aligned,missing_video_tasks=';'.join(missing),partial_video_task_coverage=bool(clips and missing),missing_camera_task_clips=len(missing_camera_tasks),missing_camera_tasks=';'.join(missing_camera_tasks),exported_video_feature_rows=int(features['modality'].eq('video_pose').sum()),native_imu_feature_rows=int(native_rows),notes='; '.join(notes)))
        print(f'{subject}: raw IMU={len(raw)}, original video={len(source_videos)}, task clips={len(clips)}, pose={len(poses)}, aligned IMU={len(aligned)}', flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'subjects_001_026_availability.csv', index=False)
    summary = dict(created_utc=datetime.now(timezone.utc).isoformat(),subjects=26,missing_imu_recording=frame.loc[frame['imu_recording_missing'],'subject'].tolist(),missing_original_video=frame.loc[frame['original_video_missing'],'subject'].tolist(),missing_task_video=frame.loc[frame['task_video_missing'],'subject'].tolist(),missing_pose=frame.loc[frame['pose_missing'],'subject'].tolist(),missing_alignment=frame.loc[frame['alignment_missing'],'subject'].tolist(),partial_video_task_coverage=frame.loc[frame['partial_video_task_coverage'],'subject'].tolist())
    (output / 'subjects_001_026_availability.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)
    return frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit_availability(args.data_root, args.output)
