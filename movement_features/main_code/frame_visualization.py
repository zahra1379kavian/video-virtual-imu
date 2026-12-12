"""Reproducible metric illustrations on real source frames and review plots."""

from functools import lru_cache
from pathlib import Path
import textwrap

import av
import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from feature_math import angle, segments, trunk_angle


LEFT, RIGHT, CENTER = (220, 125, 35), (25, 180, 245), (175, 40, 195)


@lru_cache(maxsize=3)
def source_frame(path, timestamp, tolerance):
    with av.open(path) as container:
        stream = container.streams.video[0]
        container.seek(int(timestamp / float(stream.time_base)), stream=stream, backward=True)
        for frame in container.decode(stream):
            actual = float(frame.pts * frame.time_base)
            if abs(actual - timestamp) <= tolerance:
                return frame.to_ndarray(format='bgr24')
            if actual > timestamp + tolerance:
                break
    raise RuntimeError(f'No source frame matching pose presentation timestamp {timestamp:.6f}s in {path}')


def draw_text(image, text, position, color=(37, 47, 60), scale=.55, thickness=1):
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def annotate_frame(path, card):
    clip, frame_index = card['clip'], card['frame']
    timestamp = float(clip['times'][frame_index])
    tolerance = min(.003, .15 * float(np.median(np.diff(clip['times']))))
    original = source_frame(clip['metadata']['source_video'], timestamp, tolerance).copy()
    points = {name: clip['points'][frame_index, clip['lookup'][name]] for name in card['landmarks'] if name in clip['lookup']}
    points = {name: value for name, value in points.items() if np.isfinite(value).all()}
    values = np.asarray(list(points.values()))
    low, high = np.min(values, axis=0), np.max(values, axis=0)
    margin = max(35, .30 * np.max(high - low))
    x0, y0 = np.maximum(0, np.floor(low - margin)).astype(int)
    x1, y1 = np.minimum([original.shape[1], original.shape[0]], np.ceil(high + margin)).astype(int)
    links = []
    instantaneous = []
    if all(name in points for name in ['left_hip', 'right_hip']):
        pelvis = (points['left_hip'] + points['right_hip']) / 2
        cv2.circle(original, tuple(pelvis.astype(int)), 11, CENTER, -1, cv2.LINE_AA)
        links += [('left_hip', 'right_hip')]
        if all(name in points for name in ['left_shoulder', 'right_shoulder']):
            shoulders = (points['left_shoulder'] + points['right_shoulder']) / 2
            cv2.line(original, tuple(pelvis.astype(int)), tuple(shoulders.astype(int)), CENTER, 7, cv2.LINE_AA)
            vertical = np.asarray(clip.get('image_vertical', [0, -1]), dtype=float)
            vertical /= np.linalg.norm(vertical)
            cv2.line(original, tuple(pelvis.astype(int)), tuple((pelvis + vertical * np.linalg.norm(shoulders - pelvis)).astype(int)),
                     (165, 165, 165), 4, cv2.LINE_AA)
            instantaneous.append(f'Image torso inclination: {trunk_angle(pelvis[None], shoulders[None], vertical)[0]:.2f} deg')
        if card['overlays'].get('arms'):
            for side in ('left', 'right'):
                if f'{side}_wrist' in points:
                    cv2.line(original, tuple(pelvis.astype(int)), tuple(points[f'{side}_wrist'].astype(int)), LEFT if side == 'left' else RIGHT, 6, cv2.LINE_AA)
    for side in ('left', 'right'):
        color = LEFT if side == 'left' else RIGHT
        for first, second in [('hip', 'knee'), ('knee', 'ankle'), ('ankle', 'big_toe'), ('heel', 'big_toe')]:
            if f'{side}_{first}' in points and f'{side}_{second}' in points:
                links.append((f'{side}_{first}', f'{side}_{second}'))
        needed = [f'{side}_{joint}' for joint in ('hip', 'knee', 'ankle')]
        if all(name in points for name in needed):
            hip, knee, ankle = [points[name] for name in needed]
            flexion = float(180 - angle(hip, knee, ankle))
            instantaneous.append(f'{side.capitalize()} image knee flexion: {flexion:.2f} deg')
            label = knee.astype(int) + [15, -15]
            draw_text(original, f'{side[0].upper()} knee {flexion:.1f} deg', tuple(label), color, scale=1.15, thickness=3)
    for first, second in links:
        color = LEFT if first.startswith('left') else RIGHT if first.startswith('right') else CENTER
        cv2.line(original, tuple(points[first].astype(int)), tuple(points[second].astype(int)), color, 6, cv2.LINE_AA)
    for name, value in points.items():
        color = LEFT if name.startswith('left') else RIGHT if name.startswith('right') else CENTER
        cv2.circle(original, tuple(value.astype(int)), 9, color, -1, cv2.LINE_AA)
        short = name.replace('left_', 'L ').replace('right_', 'R ').replace('big_toe', 'toe')
        draw_text(original, short, tuple(value.astype(int) + [12, 8]), color, scale=.9, thickness=2)
    trajectory = card['overlays'].get('pelvis_path')
    if trajectory is not None:
        for a, b in segments(np.isfinite(trajectory).all(axis=1), clip['times'], clip['ids']):
            cv2.polylines(original, [trajectory[a:b].astype(int)], False, CENTER, 3, cv2.LINE_AA)
    if card['overlays'].get('feet') and 'left_heel' in points and 'right_heel' in points:
        cv2.line(original, tuple(points['left_heel'].astype(int)), tuple(points['right_heel'].astype(int)), CENTER, 5, cv2.LINE_AA)
    zoom = original[y0:y1, x0:x1].copy()
    cv2.rectangle(original, (x0, y0), (x1, y1), CENTER, 7)
    canvas = np.full((980, 1570, 3), 248, dtype=np.uint8)
    draw_text(canvas, f'{clip["metadata"].get("subject", "Subject")} | {clip["channel"]} | {clip["task"]}', (24, 31), scale=.80, thickness=2)
    draw_text(canvas, f'Frame {frame_index} | source presentation time {timestamp:.3f} s | colored box = calculation region', (24, 58), scale=.58)
    scene = cv2.resize(original, (940, round(original.shape[0] * 940 / original.shape[1])))
    canvas[80:80 + scene.shape[0], 20:960] = scene
    draw_text(canvas, 'Source frame with calculation region', (24, 80 + scene.shape[0] + 26), scale=.55)
    max_width, max_height = 940, 280
    ratio = min(max_width / zoom.shape[1], max_height / zoom.shape[0])
    zoom = cv2.resize(zoom, (round(zoom.shape[1] * ratio), round(zoom.shape[0] * ratio)))
    top = 80 + scene.shape[0] + 45
    canvas[top:top + zoom.shape[0], 20:20 + zoom.shape[1]] = zoom
    draw_text(canvas, 'Zoom of landmarks used', (24, top + zoom.shape[0] + 26), scale=.55)
    panel_x, y = 990, 103
    for line in textwrap.wrap(card['title'], 43):
        draw_text(canvas, line, (panel_x, y), scale=.66, thickness=2)
        y += 27
    y += 14
    draw_text(canvas, 'L = anatomical left    R = anatomical right', (panel_x, y), scale=.52)
    y += 28
    draw_text(canvas, 'Instantaneous values in this frame:', (panel_x, y), scale=.57, thickness=2)
    y += 26
    for line in instantaneous or ['Event/position illustration; see summaries below.']:
        draw_text(canvas, line, (panel_x, y), scale=.52)
        y += 25
    y += 14
    draw_text(canvas, 'Clip / bout / event summaries:', (panel_x, y), scale=.57, thickness=2)
    y += 26
    for row in card['rows'][:7]:
        for line in textwrap.wrap(row['measure'], 52):
            draw_text(canvas, line, (panel_x, y), scale=.48)
            y += 21
        value = row['value']
        formatted = f'{float(value):.4g}' if isinstance(value, (int, float, np.integer, np.floating)) else str(value)
        side = f' ({row["side"]})' if row.get('side') else ''
        draw_text(canvas, f'{formatted} {row["unit"]}{side} | n={row.get("n", "")}', (panel_x, y), scale=.56, thickness=2)
        y += 30
    warning = 'Pixels and image angles are projections. Automatic events need video review. This frame illustrates inputs; temporal metrics use multiple frames.'
    y = max(y + 12, 850)
    for line in textwrap.wrap(warning, 57):
        draw_text(canvas, line, (panel_x, y), color=(65, 88, 165), scale=.46)
        y += 21
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f'Could not write annotated frame {path}')


def plot_signals(path, clip, events, rises, turns):
    times, points = clip['times'], clip['points']
    lookup = clip['lookup']
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True, constrained_layout=True)
    if clip['task'] == 'walking':
        pelvis = (points[:, lookup['left_hip']] + points[:, lookup['right_hip']]) / 2
        for side, color in [('left', '#237ddd'), ('right', '#b78300')]:
            displacement = points[:, lookup[f'{side}_heel']] - pelvis
            axes[0].plot(times, displacement[:, 0], color=color, lw=.65, label=f'{side} heel-minus-pelvis image u')
            axes[1].plot(times, displacement[:, 1], color=color, lw=.65, label=f'{side} heel-minus-pelvis image v')
        for side, color in [('left', '#237ddd'), ('right', '#b78300')]:
            for name, linestyle in [('IC', '-'), ('TO', ':')]:
                for event in [event for event in events if event['side'] == side and event['event'] == name]:
                    for axis in axes:
                        axis.axvline(event['time_s'], color=color, alpha=.18, lw=.6, ls=linestyle)
        axes[0].set_ylabel('Image u (px)')
        axes[1].set_ylabel('Image v (px)')
    elif clip['task'] == 'sit_to_stand':
        axes[0].plot(times, -points[:, lookup['nose'], 1], label='nose image elevation', color='#7652af')
        pelvis = (points[:, lookup['left_hip']] + points[:, lookup['right_hip']]) / 2
        axes[1].plot(times, -pelvis[:, 1], label='hip midpoint image elevation', color='#258b78')
        for rise in rises:
            for axis in axes:
                axis.axvspan(rise['start_s'], rise['end_s'], color='#f0bb53', alpha=.28)
        for axis in axes:
            axis.set_ylabel('Elevation = -image v (px)')
    else:
        shoulder_width = points[:, lookup['right_shoulder'], 0] - points[:, lookup['left_shoulder'], 0]
        axes[0].plot(times, shoulder_width, label='signed right-minus-left shoulder image u', color='#7652af')
        for side, color in [('left', '#237ddd'), ('right', '#b78300')]:
            axes[1].plot(times, points[:, lookup[f'{side}_heel'], 1], label=f'{side} heel image v', color=color)
        for turn in turns:
            for axis in axes:
                axis.axvspan(turn['start_s'], turn['end_s'], color='#f0bb53', alpha=.28)
        axes[0].set_ylabel('Signed separation (px)')
        axes[1].set_ylabel('Image v (px)')
    for axis in axes:
        axis.grid(alpha=.2)
        axis.legend(loc='upper right', fontsize=8)
    axes[1].set_xlabel('Source video presentation time (s)')
    fig.suptitle(f'{clip["channel"]} / {clip["task"]}: candidate events for review; colored intervals are estimated, not clinical scores')
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)
