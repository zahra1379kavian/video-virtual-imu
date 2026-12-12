"""Shared input for Methods A and B: one participant-centred video per clip (PLAN.md section 2, "Inputs").

R0 gave GVHMR the participant's box in every frame. The published methods take a plain video, and
our rooms contain other people, so both methods receive the same clip and the same time interval
cropped to one fixed square around the participant (the union of R0's participant boxes over the
paired interval, enlarged 1.2x as in R0). The crop does not follow the person inside a clip, so
movement across the image is preserved.

Output per clip:  outputs/inputs/<scope>/<clip_id>/person.mp4   square, 768 x 768, 30 frames/s
                  outputs/inputs/<scope>/<clip_id>/meta.json    crop box, frame times (recorded-IMU video clock)

Run:  $PY -m route_comparison.inputs --scope dev --workers 12
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import manifest, paths

SIDE = 768
EXPAND = 1.2


def input_folder(scope, clip_id):
    return paths.ROUTES / 'inputs' / scope / clip_id


def crop_box(boxes, width, height):
    """One fixed square that contains the participant in every frame; may extend past the image (padded black)."""
    x0, y0, x1, y1 = boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()
    side = EXPAND * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = int(round(cx - side / 2)), int(round(cy - side / 2))
    return left, top, int(round(side))


def prepare(row):
    import av
    folder = input_folder(row['scope'], row['clip_id'])
    if (folder / 'meta.json').is_file():
        return row['clip_id'], 'reused'
    folder.mkdir(parents=True, exist_ok=True)
    timing = np.load(paths.Path(row['r0_folder']) / 'timing.npz')
    first, last = int(row['first_frame']), int(row['last_frame'])
    times = timing['model_timestamps'][first:last + 1]
    boxes = timing['bbx_xyxy'][first:last + 1]
    frames = []
    with av.open(row['input_video']) as container:
        stream = container.streams.video[0]
        stream.thread_count = 2
        width, height = stream.width, stream.height
        left, top, side = crop_box(boxes, width, height)
        for index, frame in enumerate(container.decode(stream)):
            if index > last:
                break
            if index < first:
                continue
            image = frame.to_ndarray(format='rgb24')
            canvas = np.zeros((side, side, 3), np.uint8)
            sx0, sy0, sx1, sy1 = max(left, 0), max(top, 0), min(left + side, width), min(top + side, height)
            canvas[sy0 - top:sy1 - top, sx0 - left:sx1 - left] = image[sy0:sy1, sx0:sx1]
            frames.append(av.VideoFrame.from_ndarray(canvas, format='rgb24').reformat(SIDE, SIDE, format='rgb24', interpolation='AREA' if side > SIDE else 'BICUBIC').to_ndarray())
    if len(frames) != last - first + 1:
        raise ValueError(f'{row["clip_id"]}: decoded {len(frames)} frames, expected {last - first + 1}')
    with av.open(str(folder / 'person.mp4'), 'w') as container:
        stream = container.add_stream('libx264', rate=30)
        stream.width, stream.height, stream.pix_fmt = SIDE, SIDE, 'yuv420p'
        stream.options = {'crf': '18', 'preset': 'veryfast', 'threads': '2'}
        for image in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format='rgb24')):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    paths.write_json(folder / 'meta.json', dict(
        clip_id=row['clip_id'], subject=row['subject'], task=row['task'], condition=row['condition'], source=row['input_video'],
        source_frames=[first, last], frames=len(frames), fps=30, side_px=SIDE, crop_left_px=left, crop_top_px=top, crop_side_px=side,
        scale=SIDE / side, source_size=[width, height], frame_times_s=times, start_s=float(times[0]), end_s=float(times[-1]),
        rule='union of R0 participant boxes over the paired interval, x1.2, fixed square, black padding outside the image'))
    return row['clip_id'], 'written'


def load_meta(scope, clip_id):
    return paths.read_json(input_folder(scope, clip_id) / 'meta.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], required=True)
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    rows = manifest.load('clips', args.scope).to_dict('records')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(prepare, rows))
    print(f'{len(results)} clips; written {sum(r[1] == "written" for r in results)}, reused {sum(r[1] == "reused" for r in results)}')


if __name__ == '__main__':
    main()
