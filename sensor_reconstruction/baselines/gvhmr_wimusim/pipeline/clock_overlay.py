"""Read recorder-clock ticks to map camera PTS without using any IMU signal."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

import av
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR


cv2.setNumThreads(1)
ENGINE = None
SETTINGS = dict(windows=3, window_seconds=3, minimum_ticks=4, maximum_origin_range_s=.08, minimum_read_fraction=.8, minimum_clock_consistency=.95, minimum_ocr_confidence=.90, maximum_tick_bracket_s=.08)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def parse_clock(text, session):
    digits = re.sub(r'\D', '', text)
    if len(digits) != 14:
        return None
    try:
        value = datetime.strptime(digits, '%m%d%Y%H%M%S').replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return float(value.timestamp()) if value.strftime('%Y%m%d') == session else None


def clock_region(frame):
    image = frame.to_ndarray(format='bgr24')
    height, width = image.shape[:2]
    return image[int(.01 * height):int(.12 * height), int(.57 * width):int(.99 * width)]


def read_window(video, start, session, folder, window):
    global ENGINE
    if ENGINE is None:
        ENGINE = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, det_limit_type='max', det_limit_side_len=960)
    observations, rectangle, cache = [], None, {}
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        container.seek(int(max(0, start - 1) * av.time_base))
        for frame in container.decode(stream):
            time = float(frame.pts * frame.time_base)
            if time < start:
                continue
            if time >= start + SETTINGS['window_seconds']:
                break
            region = clock_region(frame)
            text, confidence, epoch = '', 0., None
            if rectangle is None:
                detected, _ = ENGINE(region, use_cls=False)
                for box, candidate, score in detected or []:
                    parsed = parse_clock(candidate, session)
                    if parsed is not None and score >= SETTINGS['minimum_ocr_confidence']:
                        box = np.asarray(box)
                        left, top = np.floor(box.min(0)).astype(int) - [6, 4]
                        right, bottom = np.ceil(box.max(0)).astype(int) + [6, 4]
                        rectangle = [max(0, left), max(0, top), min(region.shape[1], right), min(region.shape[0], bottom)]
                        text, confidence, epoch = candidate, float(score), parsed
                        cv2.imwrite(str(folder / f'clock_window_{window}.png'), region[rectangle[1]:rectangle[3], rectangle[0]:rectangle[2]])
                        break
            else:
                left, top, right, bottom = rectangle
                recognized, _ = ENGINE(region[top:bottom, left:right], use_det=False, use_cls=False)
                if recognized:
                    text, confidence = recognized[0][:2]
                    if text not in cache:
                        cache[text] = parse_clock(text, session)
                    epoch = cache[text] if confidence >= SETTINGS['minimum_ocr_confidence'] else None
            observations.append(dict(window=window, video_pts_s=time, displayed_epoch_s=epoch, text=text, confidence=float(confidence)))
    return observations


def measure(job, output):
    folder = output / job['key']
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / 'clock.json'
    code = digest(Path(__file__))
    if destination.exists():
        old = json.loads(destination.read_text())
        if old.get('status') == 'accepted' and old.get('video_sha256') == job['video_sha256'] and old.get('code_sha256') == code:
            return old
    video = Path(job['video'])
    if digest(video) != job['video_sha256']:
        raise ValueError('Video identity changed: ' + str(video))
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        duration = float(stream.duration * stream.time_base)
    if duration < 5:
        raise ValueError('Clock calibration requires at least five seconds of source video')
    starts = np.linspace(.1 * duration, .9 * duration, SETTINGS['windows'])
    starts = np.clip(starts, 0, duration - SETTINGS['window_seconds'] - .1)
    observations = [row for window, start in enumerate(starts) for row in read_window(video, float(start), job['session'], folder, window)]
    with (folder / 'observations.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['window', 'video_pts_s', 'displayed_epoch_s', 'text', 'confidence'])
        writer.writeheader()
        writer.writerows(observations)
    ticks = []
    for window in range(SETTINGS['windows']):
        valid = [r for r in observations if r['window'] == window and r['displayed_epoch_s'] is not None]
        for previous, current in zip(valid[:-1], valid[1:]):
            gap = current['video_pts_s'] - previous['video_pts_s']
            if current['displayed_epoch_s'] - previous['displayed_epoch_s'] != 1 or not 0 < gap <= SETTINGS['maximum_tick_bracket_s']:
                continue
            midpoint = (previous['video_pts_s'] + current['video_pts_s']) / 2
            ticks.append(dict(window=window, displayed_epoch_s=current['displayed_epoch_s'], before_pts_s=previous['video_pts_s'], after_pts_s=current['video_pts_s'], origin_epoch_s=current['displayed_epoch_s'] - midpoint, bracket_width_s=gap))
    origins = np.array([r['origin_epoch_s'] for r in ticks])
    origin = float(np.median(origins)) if len(origins) else None
    spread = float(np.ptp(origins)) if len(origins) else None
    valid = [r for r in observations if r['displayed_epoch_s'] is not None]
    consistency = float(np.mean([np.floor(r['video_pts_s'] + origin) == r['displayed_epoch_s'] for r in valid])) if valid and origin is not None else 0
    read_fraction = len(valid) / len(observations) if observations else 0
    accepted = len(ticks) >= SETTINGS['minimum_ticks'] and len({r['window'] for r in ticks}) >= 2 and spread <= SETTINGS['maximum_origin_range_s'] and read_fraction >= SETTINGS['minimum_read_fraction'] and consistency >= SETTINGS['minimum_clock_consistency']
    result = job | dict(status='accepted' if accepted else 'requires_review', code_sha256=code, settings=SETTINGS, clock_origin_epoch_s=origin, origin_range_s=spread, read_fraction=read_fraction, displayed_clock_consistency=consistency, ticks=ticks, video_window_starts_s=starts.tolist(), uncertainty_bound_s=None if not ticks else float(max(abs(origins - origin)) + max(r['bracket_width_s'] for r in ticks) / 2), clock_domain='Shared recorder display interpreted as a common wall-clock domain; absolute timezone cancels in camera differences', imu_signals_used=False, model_or_feature_outcomes_used=False)
    write_json(destination, result)
    return result


def worker(arguments):
    job, output = arguments
    try:
        result = measure(job, output)
    except Exception as error:
        result = job | dict(status='failed', error=repr(error))
        folder = output / job['key']
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / 'clock_failure.json', result)
    print(job['key'], result['status'], result.get('origin_range_s'), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(args.jobs.read_text())
    if len({job['key'] for job in jobs}) != len(jobs):
        raise ValueError('A camera source must have exactly one writer')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(worker, [(job, args.output.resolve()) for job in jobs]))
    write_json(args.output / 'run.json', dict(code_sha256=digest(Path(__file__)), jobs_sha256=digest(args.jobs), results=results))


if __name__ == '__main__':
    main()
