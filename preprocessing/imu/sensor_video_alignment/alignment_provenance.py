"""Recover clip origins by checking existing trimming records against video pixels.

Matching source files establish a shared video timeline within one camera. They
do not establish synchronization between cameras or with the IMU clock.
"""

import csv
import glob
import re
from pathlib import Path

import av
import numpy as np

DEFAULT_TIMING_FILE = Path(__file__).resolve().parents[3] / "video_segmentation_tool/video_prepdro_timing.txt"


def time_seconds(value):
    parts = [float(part) for part in value.strip().split(":")]
    return sum(part * 60 ** index for index, part in enumerate(reversed(parts)))


def nearest_frame(container, target):
    stream = container.streams.video[0]
    container.seek(max(0, int((target - 1) / stream.time_base)), stream=stream)
    previous = None
    for frame in container.decode(video=0):
        if frame.time is None:
            continue
        if frame.time >= target - 1e-8:
            return min([previous, frame], key=lambda item: abs(item.time - target)) if previous is not None else frame
        previous = frame
    return previous


def frame_pixels(frame):
    width = min(frame.width, 640)
    height = max(1, round(frame.height * width / frame.width))
    return frame.reformat(width=width, height=height, format="gray").to_ndarray().astype(float)


def read_clip_provenance(video_path, data_root, timing_file=None):
    """Return an automatically checked source origin, or an unresolved reason."""
    video_path = Path(video_path).resolve()
    data_root = Path(data_root).resolve()
    timing_file = Path(timing_file) if timing_file else DEFAULT_TIMING_FILE
    report = dict(status="unresolved", video_file=str(video_path), timing_file=str(timing_file), reasons=[])
    if not timing_file.is_file() or not video_path.is_file():
        report["reasons"].append("clip video or existing trimming record is unavailable")
        return report
    subject, channel = video_path.parent.parent.name, video_path.parent.name
    matches = []
    with timing_file.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.reader(handle):
            if len(row) != 6 or not re.fullmatch(r"(?:Sub)?\d+", row[0].strip(), re.IGNORECASE):
                continue
            number = int(re.search(r"\d+", row[0])[0])
            row_channel = row[1].strip().lower()
            row_channel = f"ch{row_channel}" if row_channel.isdigit() else row_channel
            if f"Sub{number:03d}" == subject and row_channel in {"all", channel} and row[2].strip().casefold() == video_path.stem.casefold():
                matches.append(row)
    if len(matches) != 1:
        report["reasons"].append("clip needs exactly one source segment; missing, ambiguous or concatenated trimming records cannot establish a continuous source map")
        return report
    row = matches[0]
    start, end = time_seconds(row[3]), time_seconds(row[4])
    if not np.isfinite([start, end]).all() or start < 0 or end <= start:
        report["reasons"].append("trimming record has invalid boundaries")
        return report
    source_pattern = Path(row[5].strip())
    source_pattern = source_pattern if source_pattern.is_absolute() else data_root.parent / source_pattern
    sources = [Path(path).resolve() for path in glob.glob(str(source_pattern)) if re.search(rf"(?:^|_)({re.escape(channel)})(?:_|\.)", Path(path).name, re.IGNORECASE)]
    if len(sources) != 1:
        report["reasons"].append("trimming record does not identify one available source for this camera")
        return report
    source_path = sources[0]
    try:
        with av.open(str(video_path)) as clip:
            clip_stream = clip.streams.video[0]
            clip_first = next(clip.decode(video=0))
            rate = float(clip_stream.average_rate) if clip_stream.average_rate else 0
            duration = float(clip_stream.duration * clip_stream.time_base) if clip_stream.duration is not None else clip.duration / 1e6
            if not rate or abs(duration - (end - start)) > 2 / rate or clip_first.time is None:
                report["reasons"].append("decoded clip timing does not agree with trimming boundaries")
                return report
            samples, images = [], []
            for position in [0.1, 0.5, 0.9]:
                frame = nearest_frame(clip, clip_first.time + position * max(0, duration - 1 / rate))
                # DAV demuxers can overshoot later seeks when their reader is reused.
                with av.open(str(source_path)) as source:
                    source_time_base = str(source.streams.video[0].time_base)
                    source_first = next(source.decode(video=0))
                    if source_first.time is None:
                        report["reasons"].append("decoded source timing is unavailable")
                        return report
                    source_time = source_first.time + start + frame.time - clip_first.time
                    original = nearest_frame(source, source_time)
                if original is None or abs(original.time - source_time) > 1 / rate + 1e-8 or (frame.width, frame.height) != (original.width, original.height):
                    report["reasons"].append("source does not cover the expected clip frames at the original dimensions")
                    return report
                pixels, original_pixels = frame_pixels(frame), frame_pixels(original)
                errors = np.abs(pixels - original_pixels)
                samples.append(dict(clip_s=frame.time - clip_first.time, source_s=original.time - source_first.time, mean_pixel_error=float(errors.mean()), percentile_99_pixel_error=float(np.percentile(errors, 99))))
                images.append(pixels)
            report["verification_samples"] = samples
            if any(sample["mean_pixel_error"] > 1.5 or sample["percentile_99_pixel_error"] > 12 for sample in samples):
                report["reasons"].append("sampled clip pixels do not match their claimed source positions")
                return report
            change = max(float(np.mean(np.abs(image - images[0]))) for image in images[1:])
            if change < 0.1:
                report["reasons"].append("sampled video is too static to establish its temporal origin")
                return report
            source_stat = source_path.stat()
            clip_stat = video_path.stat()
            report.update(status="auto_verified_clip_source", source_file=str(source_path), source_start_s=start, source_end_s=end, duration_s=duration, source_first_pts_s=source_first.time, source_time_base=source_time_base, source_stat=dict(size=source_stat.st_size, mtime_ns=source_stat.st_mtime_ns), clip_stat=dict(size=clip_stat.st_size, mtime_ns=clip_stat.st_mtime_ns), channel=channel)
    except (av.error.FFmpegError, OSError, StopIteration, ZeroDivisionError, TypeError) as error:
        report["reasons"].append(f"video source verification unavailable: {error}")
    return report


def read_split_clip_provenance(video_path, data_root, timing_file=None):
    """Verify each of two concatenated pieces without asserting source continuity."""
    video_path = Path(video_path).resolve()
    timing_file = Path(timing_file) if timing_file else DEFAULT_TIMING_FILE
    report = dict(status="unresolved", video_file=str(video_path), timing_file=str(timing_file), reasons=[], segments=[], continuity_verified=False)
    subject, channel = video_path.parent.parent.name, video_path.parent.name
    with timing_file.open(newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.reader(handle) if len(row) == 6 and re.fullmatch(r"(?:Sub)?\d+", row[0].strip(), re.IGNORECASE)]
    rows = [row for row in rows if int(re.search(r"\d+", row[0])[0]) == int(subject[3:]) and row[1].strip().lower() in {"all", channel, channel[2:]} and row[2].strip().casefold() == video_path.stem.casefold()]
    if len(rows) != 2:
        report["reasons"].append("split estimation requires exactly two ordered trimming records")
        return report
    durations = [time_seconds(row[4]) - time_seconds(row[3]) for row in rows]
    if not np.isfinite(durations).all() or min(durations) <= 0:
        report["reasons"].append("split trimming records have invalid boundaries")
        return report
    with av.open(str(video_path)) as clip:
        stream = clip.streams.video[0]
        first = next(clip.decode(video=0))
        rate = float(stream.average_rate)
        duration = float(stream.duration * stream.time_base)
        if abs(duration - sum(durations)) > 2 / rate:
            report["reasons"].append("split clip duration differs from the summed trimming durations")
            return report
        cursor = 0.0
        for row, length in zip(rows, durations):
            pattern = Path(row[5].strip())
            pattern = pattern if pattern.is_absolute() else Path(data_root).parent / pattern
            sources = [Path(path).resolve() for path in glob.glob(str(pattern)) if re.search(rf"(?:^|_)({re.escape(channel)})(?:_|\.)", Path(path).name, re.IGNORECASE)]
            if len(sources) != 1:
                report["reasons"].append("split trimming record does not identify one available camera source")
                return report
            start = time_seconds(row[3])
            samples, images = [], []
            for fraction in [0.1, 0.5, 0.9]:
                frame = nearest_frame(clip, first.time + cursor + fraction * (length - 1 / rate))
                local_time = frame.time - first.time - cursor
                with av.open(str(sources[0])) as source:
                    source_first = next(source.decode(video=0))
                    target = source_first.time + start + local_time
                    original = nearest_frame(source, target)
                if original is None or abs(original.time - target) > 1 / rate + 1e-8 or (original.width, original.height) != (frame.width, frame.height):
                    report["reasons"].append("split source timing or dimensions do not match the clip")
                    return report
                pixels = frame_pixels(frame)
                error = np.abs(pixels - frame_pixels(original))
                samples.append(dict(clip_s=float(frame.time - first.time), source_s=float(original.time - source_first.time), mean_pixel_error=float(error.mean()), percentile_99_pixel_error=float(np.percentile(error, 99))))
                images.append(pixels)
            if any(sample["mean_pixel_error"] > 1.5 or sample["percentile_99_pixel_error"] > 12 for sample in samples):
                report["reasons"].append("split clip pixels do not match the recorded source positions")
                return report
            if max(float(np.mean(np.abs(pixels - images[0]))) for pixels in images[1:]) < 0.1:
                report["reasons"].append("split source samples are too static to identify timing")
                return report
            stat = sources[0].stat()
            report["segments"].append(dict(source_file=str(sources[0]), source_start_s=start, duration_s=length, clip_start_s=cursor, source_stat=dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns), verification_samples=samples))
            cursor += length
    stat = video_path.stat()
    report.update(status="auto_verified_clip_segments", duration_s=duration, clip_stat=dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    return report
