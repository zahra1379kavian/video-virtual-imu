"""Read recorder clocks and preserve decoded presentation timestamps in new clips."""

from datetime import datetime, timezone
from fractions import Fraction
import io
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo

import av
import numpy as np
from PIL import Image, ImageOps

from .common import write_csv, write_json


def pts_us(frame):
    if frame.pts is None:
        raise ValueError('Decoded frame has no presentation timestamp.')
    return round(frame.pts * frame.time_base * 1_000_000)


def frame_at(path, elapsed_s):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        first = next(container.decode(video=0))
        origin = pts_us(first)
        if elapsed_s == 0:
            return first, origin, container.format.name
        target = origin + round(elapsed_s * 1e6)
        container.seek(max(0, int(Fraction(target - 1_000_000, 1_000_000) / stream.time_base)), stream=stream)
        for frame in container.decode(video=0):
            if pts_us(frame) >= target:
                return frame, origin, container.format.name
    raise ValueError(f'Source does not cover {elapsed_s:g} seconds: {path}')


def clock_text(image, tesseract):
    local = Path(sys.executable).parent / 'tesseract'
    if tesseract == 'tesseract' and not shutil.which(tesseract) and local.is_file():
        tesseract = str(local)
    width, height = image.size
    crop = image.crop((int(.72 * width), int(.025 * height), int(.99 * width), int(.10 * height))).convert('L')
    variants = [ImageOps.invert(crop.point(lambda value: 255 if value > threshold else 0)) for threshold in (230, 245, 210, 190)] + [crop]
    for variant in variants:
        buffer = io.BytesIO()
        variant.save(buffer, format='PNG')
        command = [tesseract, 'stdin', 'stdout', '--psm', '7', '-c', 'tessedit_char_whitelist=0123456789-: ']
        result = subprocess.run(command, input=buffer.getvalue(), capture_output=True, check=True)
        text = result.stdout.decode().strip()
        match = re.search(r'(\d{2}-\d{2}-\d{4})(\d{2}:\d{2}:\d{2})', re.sub(r'\s+', '', text))
        if match:
            try:
                stamp = datetime.strptime(' '.join(match.groups()), '%m-%d-%Y %H:%M:%S')
            except ValueError:
                continue
            return stamp, text, crop
    raise ValueError('Burned-in clock could not be read; provide a reviewed clock observation.')


def wall_us(value, zone):
    if value.replace(tzinfo=zone, fold=0).utcoffset() != value.replace(tzinfo=zone, fold=1).utcoffset():
        raise ValueError('Ambiguous recorder wall time needs an explicit UTC clock observation.')
    return round(value.replace(tzinfo=zone).timestamp() * 1e6)


def recorder_clock(path, evidence, zone='America/Vancouver', tesseract='tesseract', observation=None):
    evidence = Path(evidence)
    evidence.mkdir(parents=True, exist_ok=False)
    first, first_pts, format_name = frame_at(path, 0)
    timezone_info = ZoneInfo(zone)
    samples = []
    if format_name == 'dhav':
        # FFmpeg's DHAV demuxer encodes recorder calendar fields as a UTC-like PTS.
        wall = datetime.fromtimestamp(first_pts / 1e6, timezone.utc).replace(tzinfo=None)
        if not 2000 <= wall.year <= 2099:
            raise ValueError('DAV PTS does not contain a plausible recorder calendar date.')
        origin = wall_us(wall, timezone_info)
        method, uncertainty = 'dav_calendar_pts', 1.0
        samples.append(dict(pts_us=first_pts, wall=wall.isoformat()))
    elif observation is not None:
        stamp = datetime.fromisoformat(observation['recorder_time'])
        if stamp.tzinfo is None or not observation.get('reviewer') or not observation.get('evidence'):
            raise ValueError('A reviewed clock observation needs timezone, reviewer and frozen evidence.')
        origin = round(stamp.timestamp() * 1e6) - (int(observation['frame_pts_us']) - first_pts)
        method, uncertainty = 'reviewed_burned_clock', float(observation.get('uncertainty_s', 1))
        samples.append(observation)
    else:
        origins = []
        for elapsed in (0, 5, 10):
            frame, _, _ = frame_at(path, elapsed)
            wall, text, crop = clock_text(frame.to_image(), tesseract)
            crop.save(evidence / f'clock_{elapsed}.png')
            stamp = pts_us(frame)
            origins.append(wall_us(wall, timezone_info) - (stamp - first_pts))
            samples.append(dict(pts_us=stamp, wall=wall.isoformat(), ocr=text, evidence=f'clock_{elapsed}.png'))
        if max(origins) - min(origins) > 1_100_000:
            raise ValueError('Burned-in clock readings disagree with decoded elapsed timestamps.')
        origin = round(float(np.median(origins)))
        method, uncertainty = 'burned_clock_ocr_three_frames', 1.0
    result = dict(source=str(path), first_pts_us=first_pts, recorder_origin_us=origin, timezone=zone, method=method, clock_reading_uncertainty_s=uncertainty, observations=samples)
    write_json(evidence / 'clock.json', result)
    return result


def cut_video(source, output, start_s, end_s, clock, session_clock, max_width=None):
    """Cut [start,end) on the original decoded source clock, without CFR conversion."""
    if not np.isfinite([start_s, end_s]).all() or start_s < 0 or end_s <= start_s:
        raise ValueError('Clip bounds must be finite, increasing source-relative seconds.')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    first_pts = clock['first_pts_us']
    start, end = first_pts + round(start_s * 1e6), first_pts + round(end_s * 1e6)
    rows, previous = [], None
    with av.open(str(source)) as container, av.open(str(output / 'video.mp4'), 'w') as destination:
        source_stream = container.streams.video[0]
        source_stream.codec_context.thread_count = 2
        container.seek(max(0, int(Fraction(start - 1_000_000, 1_000_000) / source_stream.time_base)), stream=source_stream)
        stream = None
        for frame in container.decode(video=0):
            stamp = pts_us(frame)
            if stamp < start:
                continue
            if stamp >= end:
                break
            if previous is not None and stamp <= previous:
                raise ValueError('Source PTS is nonmonotonic; split the recording at its clock discontinuity.')
            if stream is None:
                stream = destination.add_stream('libx264', rate=source_stream.average_rate or 30)
                width = min(frame.width, max_width) if max_width else frame.width
                stream.width, stream.height = width // 2 * 2, round(frame.height * width / frame.width) // 2 * 2
                stream.pix_fmt, stream.time_base = 'yuv420p', Fraction(1, 1_000_000)
                stream.codec_context.time_base = stream.time_base
                stream.codec_context.thread_count = 2
                stream.options = dict(crf='18', preset='fast', bf='0')
                origin = stamp
            recorder = clock['recorder_origin_us'] + stamp - first_pts
            imu = session_clock['epoch_us'] + (recorder - session_clock['epoch_us'] - session_clock['offset_s'] * 1e6) / session_clock['rate']
            rows.append(dict(frame=len(rows), source_pts_us=stamp, source_elapsed_s=(stamp - first_pts) / 1e6, clip_pts_us=stamp - origin, recorder_us=recorder, imu_us=round(imu)))
            picture = frame.reformat(width=stream.width, height=stream.height, format='yuv420p')
            picture.pts, picture.time_base = stamp - origin, Fraction(1, 1_000_000)
            for packet in stream.encode(picture):
                destination.mux(packet)
            previous = stamp
        if stream is not None:
            for packet in stream.encode():
                destination.mux(packet)
    if len(rows) < 3:
        raise ValueError('The requested interval has fewer than three decoded frames.')
    step = float(np.median(np.diff([row['source_pts_us'] for row in rows])))
    max_gap_s = float(np.max(np.diff([row['source_pts_us'] for row in rows]))) / 1e6
    if rows[0]['source_pts_us'] - start > max(100_000, 2 * step):
        raise ValueError('Seeking skipped the requested start; the clip is incomplete.')
    with av.open(str(output / 'video.mp4')) as check:
        actual = [pts_us(frame) for frame in check.decode(video=0)]
    expected = [row['clip_pts_us'] for row in rows]
    if len(actual) != len(expected) or not np.allclose(actual, expected, atol=2, rtol=0):
        raise ValueError('Encoded clip did not preserve decoded frame timestamps.')
    write_csv(output / 'frames.csv', rows)
    metadata = dict(source=str(source), requested_source_start_s=start_s, requested_source_end_s=end_s, source_ended_before_requested_end=rows[-1]['source_pts_us'] + max(100_000, 2 * step) < end, max_frame_gap_s=max_gap_s, frames=len(rows), first_imu_us=rows[0]['imu_us'], last_imu_us=rows[-1]['imu_us'], timestamp_validation='All encoded PTS checked against decoded source PTS within 2 microseconds', session_clock=session_clock, recorder_clock=clock)
    write_json(output / 'clip.json', metadata)
    return metadata
