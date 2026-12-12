"""Retry only proven floating-point endpoint failures using the unchanged frozen procedure."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from queue import Empty, Queue
import sys

import av
import h5py
import numpy as np


def inspect_boundary(selected, trial, root):
    from sensor_reconstruction.preprocessed import dataset_path

    with h5py.File(trial['aligned']) as handle:
        config = json.loads(handle.attrs['alignment_metadata'])['configuration']['cameras'][selected['camera']]
    with h5py.File(dataset_path(config['pose_file'], root)) as handle:
        pose_times, tracks = handle['timestamps'][:], handle['track_id'][:]
    times = []
    with av.open(str(dataset_path(config['source_video'], root))) as container:
        container.streams.video[0].thread_count = 2
        container.seek(int(max(0, selected['start_s'] - 1) * av.time_base))
        for frame in container.decode(video=0):
            time = float(frame.pts * frame.time_base)
            if time >= selected['end_s']:
                break
            if time >= selected['start_s']:
                times.append(time)
    times = np.asarray(times)
    indices = np.searchsorted(pose_times, times - 1e-6)
    if len(times) < 33 or np.any(indices >= len(pose_times)) or np.max(abs(pose_times[indices] - times)) > .002:
        return None
    observed = tracks[indices]
    unwanted = np.flatnonzero(observed != selected['participant_track'])
    if len(unwanted) != 1 or unwanted[0] != len(times) - 1 or not 0 < selected['end_s'] - times[-1] < 1e-9:
        return None
    return dict(reason='Half-open clip endpoint rounded above the next decoded frame; only that final frame belongs to another/invalid track', original_end_s=selected['end_s'], corrected_end_s=float(times[-1]), endpoint_difference_s=float(times[-1] - selected['end_s']), excluded_source_pose_index=int(indices[-1]), excluded_frame_track=int(observed[-1]), retained_track=int(selected['participant_track']), retained_source_frames=len(times) - 1, retained_last_timestamp_s=float(times[-2]), genuine_tracking_gaps_bridged=False, reconstruction_settings_changed=False, real_imu_agreement_used=False)


def retry(output, gpus):
    from sensor_reconstruction.common import read_csv, sha256, write_json
    from sensor_reconstruction.pilot import AUDIT, prepare_clip
    from sensor_reconstruction.run_pilot import run_worker
    from sensor_reconstruction.study import validate_procedure

    validate_procedure(output)
    root = Path(json.loads((AUDIT / 'snapshot/snapshot.json').read_text())['data_root'])
    trials = read_csv(output / 'task_inventory.csv')
    candidates, unresolved = [], []
    for path in sorted(output.glob('*_failure.json')):
        failure = json.loads(path.read_text())
        if 'Clip crosses an existing participant track break' not in failure.get('error', ''):
            continue
        folder = Path(failure['clip'])
        if (folder / 'boundary_retry.json').exists():
            candidates.append((folder, None, json.loads((folder / 'boundary_retry.json').read_text())))
            continue
        if (folder / 'clip.json').exists():
            unresolved.append(failure | dict(retry='Not a failed preparation; left unchanged'))
            continue
        key = failure['subject'] + '_' + failure['task'] + '_' + failure['condition']
        selected = None
        for candidate in json.loads((output / (key + '_selection.json')).read_text()):
            suffix = '_' + candidate['condition'] if candidate['task'] == 'sway' else ''
            name = f'{candidate["subject"]}_{candidate["camera"]}_{candidate["task"]}{suffix}_{candidate["start_s"]:g}_{candidate["end_s"]:g}'
            if name == folder.name:
                selected = candidate
                break
        if selected is None:
            unresolved.append(failure | dict(retry='No exact selected candidate; left unchanged'))
            continue
        trial = next(r for r in trials if (r['subject'], r['task'], r['condition']) == (selected['subject'], selected['task'], selected['condition']))
        evidence = inspect_boundary(selected, trial, root)
        if evidence is None:
            unresolved.append(failure | dict(retry='Not proven to be a single rounded endpoint frame; no gap bridged'))
            continue
        candidates.append((folder, selected, evidence))
    assigned = Queue()
    for candidate in candidates:
        assigned.put(candidate)

    def worker(gpu):
        results = []
        while True:
            try:
                folder, selected, evidence = assigned.get_nowait()
            except Empty:
                break
            try:
                if selected is not None:
                    if folder.exists():
                        folder.rename(folder.with_name(folder.name + '_failed_endpoint_' + datetime.now(timezone.utc).strftime('%H%M%S%f')))
                    prepare_clip(output, selected['subject'], selected['start_s'], evidence['corrected_end_s'], AUDIT, selected['camera'], selected['task'], selected['condition'])
                    clip = json.loads((folder / 'clip.json').read_text())
                    clip.update(visual_review='automated_track_QC', review_basis='Unchanged frozen selection rules; documented exclusion of a single floating-point endpoint frame', selection=selected, procedure_sha256=sha256(output / 'procedure_lock.json'), visibility_limitations=['Automated participant track; inspect saved overlays for identity and occlusion errors'] + (['Partial recorded task coverage'] if selected['coverage'] < .95 else []))
                    write_json(folder / 'clip.json', clip)
                    write_json(folder / 'boundary_retry.json', evidence)
                results.extend(run_worker([folder], gpu, True, scope='main'))
            except Exception as error:
                results.append(dict(clip=str(folder), status='boundary_retry_failed', error=repr(error)))
        return results

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(worker, gpu) for gpu in gpus]
        results = [row for future in futures for row in future.result()]
    write_json(output / 'boundary_retry_results.json', dict(procedure_sha256=sha256(output / 'procedure_lock.json'), retry_script_sha256=sha256(Path(__file__)), rule='Only one final decoded frame on a different track, within 1e-9 s below the requested exclusive end; exclude that exact frame, without changing the selected view or model parameters', results=results, not_retried=unresolved))
    original = output / 'main_clips_initial.json'
    if not original.exists():
        original.write_bytes((output / 'main_clips.json').read_bytes())
    clips = sorted(str(path.parent) for path in output.glob('Sub*/clip.json'))
    write_json(output / 'main_clips.json', clips)
    print('Boundary retries completed:', len(results), 'attempts;', len(unresolved), 'not eligible for correction')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1')
    args = parser.parse_args()
    output = args.output.resolve()
    sys.path.insert(0, str(output / 'frozen_project'))
    gpus = [int(value) for value in args.gpus.split(',')]
    if len(gpus) != len(set(gpus)):
        parser.error('Use one worker per GPU')
    retry(output, gpus)


if __name__ == '__main__':
    main()
