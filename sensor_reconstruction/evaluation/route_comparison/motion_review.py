"""Development review: what the generated motions look like next to R0 (PLAN.md section 10, step 1).

For one clip per task: stick figures of R0 (GVHMR), A (HY-Motion from the video description), A-text (HY-Motion
from the fixed protocol sentence) and B (Kimodo, joined version), first seed, seen from the side and pelvis-centred.

Output: figures/motion_review/<scope>_<task>.png   contact sheet, 8 moments per route
        Results/VSMP_IMU_and_POSE2IMU/motion_review/<scope>_<task>.mp4   the same motions as a video (15 frames/s)

Run:  $PY -m route_comparison.motion_review --scope dev            (extractor environment)
"""
import argparse
import sys

import numpy as np

from . import manifest, paths, sensor_layout

EDGES = [(child, parent) for child, parent in enumerate(sensor_layout.PARENTS) if parent >= 0]
LEFT = {1, 4, 7, 10, 13, 16, 18, 20}
TASKS = [('walk', '6min'), ('turn_360', '1x'), ('sit_to_stand', '5x'), ('tug', '3m_walkway'), ('sway', 'eyes_open')]


def zup(joints_yup):
    """(T, 22, 3) with X left, Y up, Z forward -> X forward, Y left, Z up."""
    return joints_yup[..., [2, 0, 1]]


def load_r0(clip):
    data = np.load(paths.Path(clip.r0_folder) / 'simulation/kinematics.npz')
    return data['times'], data['joints']


def load_a(scope, clip, route):
    sys.path.insert(0, str(paths.ROOT))
    from method_a import hymotion_backend as hy
    pieces = manifest.load('a_pieces', scope)
    pieces = pieces[pieces.clip_id == clip.clip_id].sort_values('part')
    times, joints = [], []
    for part in pieces.itertuples():
        path = paths.ROUTES / route / scope / 'motion' / f'{part.part_id}.npz'
        if not path.is_file():
            return None
        data = np.load(path)
        positions, _ = hy.forward_kinematics(data['local_rotations'][0].astype(float), data['translation'][0].astype(float), data['rest'], data['parents'])
        keep = (data['frame_times'] >= part.start_s) & (data['frame_times'] <= part.end_s)
        times.append(data['frame_times'][keep])
        joints.append(zup(positions[keep]))
    return np.concatenate(times), np.concatenate(joints)


def load_b(scope, clip):
    import pandas as pd
    table = pd.read_csv(paths.RESULTS / 'POSE2IMU' / f'{scope}_clips.csv').set_index('clip_id')
    path = paths.ROUTES / 'B' / scope / 'kimodo_joined' / f'seed_{paths.SEEDS[0]}' / table.loc[clip.clip_id, 'b_clip_id'] / 'motion.npz'
    if not path.is_file():
        return None
    joints = np.load(path)['posed_joints']
    return clip.paired_start_s + np.arange(len(joints)) / 30, zup(joints)


def draw(axis, joints, color_left, color_right, ink):
    # true side view in every frame: horizontal coordinate = distance in front of the pelvis along the body's facing direction
    left = joints[1] - joints[2]
    forward = np.array([left[1], -left[0], 0.0])
    forward /= max(np.linalg.norm(forward), 1e-9)
    centred = np.column_stack([(joints - joints[0]) @ forward, np.zeros(len(joints)), joints[:, 2]])
    floor = 0.0
    for child, parent in EDGES:
        color = color_left if child in LEFT else color_right if child in {2, 5, 8, 11, 14, 17, 19, 21} else ink
        axis.plot(centred[[child, parent], 0], centred[[child, parent], 2], color=color, linewidth=1.6, solid_capstyle='round')
    axis.plot([-.9, .9], [floor, floor], color='#c3c2b7', linewidth=.8)
    axis.set(xlim=(-.95, .95), ylim=(-.08, 1.95), aspect='equal')
    axis.axis('off')


def review(scope):
    sys.path.insert(0, str(paths.PROJECT / 'reconstruct_sensors_by_camera/Evaluation/supplement_results'))
    import common_supp as style
    plt = style.style()
    import av
    output = paths.FIGURES / 'motion_review'
    videos = paths.RESULTS.resolve().parent / 'motion_review'
    output.mkdir(parents=True, exist_ok=True)
    videos.mkdir(parents=True, exist_ok=True)
    clips = manifest.load('clips', scope)
    names = {'R0': 'R0 (GVHMR)', 'A': 'A (HY-Motion, video text)', 'A-text': 'A-text (HY-Motion, protocol text)', 'B': 'B (Kimodo, joined)'}
    for task, condition in TASKS:
        clip = clips[(clips.task == task) & (clips.condition == condition)].iloc[0]
        sources = {'R0': load_r0(clip), 'A': load_a(scope, clip, 'A'), 'A-text': load_a(scope, clip, 'A-text'), 'B': load_b(scope, clip)}
        sources = {name: value for name, value in sources.items() if value is not None}
        for name, (times, joints) in sources.items():                    # put the lowest foot on the floor
            joints = joints.copy()
            joints[..., 2] -= np.percentile(joints[:, [10, 11], 2], 2)
            sources[name] = (times, joints)
        moments = np.linspace(clip.paired_start_s + .2, clip.paired_end_s - .2, 8)
        fig, axes = plt.subplots(len(sources), len(moments), figsize=(12.5, 2.05 * len(sources)), squeeze=False)
        for i, (name, (times, joints)) in enumerate(sources.items()):
            for j, moment in enumerate(moments):
                frame = int(np.argmin(np.abs(times - moment)))
                draw(axes[i, j], joints[frame], style.BLUE, style.ACCENT, style.INK2)
                if i == 0:
                    axes[i, j].set_title(f'{moment - clip.paired_start_s:.1f} s', fontsize=10, fontweight='normal')
            axes[i, 0].text(-.02, .5, names[name], transform=axes[i, 0].transAxes, rotation=90, va='center', ha='right', fontsize=10)
        fig.suptitle(f'{paths.TASK_LABEL[task, condition]}: {clip.subject}, seen from the side of the body (blue = left, orange = right)', fontsize=12, fontweight='bold', y=1.0)
        fig.tight_layout(pad=.3)
        style.save(fig, output / f'{scope}_{task}')
        plt.close(fig)
        # video
        frames = np.arange(clip.paired_start_s, clip.paired_end_s, 1 / 15)
        fig, axes = plt.subplots(1, len(sources), figsize=(3.0 * len(sources), 3.6), squeeze=False)
        with av.open(str(videos / f'{scope}_{task}.mp4'), 'w') as container:
            stream = None
            for moment in frames:
                for axis, (name, (times, joints)) in zip(axes[0], sources.items()):
                    axis.clear()
                    draw(axis, joints[int(np.argmin(np.abs(times - moment)))], style.BLUE, style.ACCENT, style.INK2)
                    axis.set_title(names[name], fontsize=9)
                fig.canvas.draw()
                image = np.asarray(fig.canvas.buffer_rgba())[..., :3]
                image = image[:image.shape[0] // 2 * 2, :image.shape[1] // 2 * 2]
                if stream is None:
                    stream = container.add_stream('libx264', rate=15)
                    stream.height, stream.width, stream.pix_fmt = image.shape[0], image.shape[1], 'yuv420p'
                    stream.options = {'crf': '23', 'preset': 'veryfast'}
                for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format='rgb24')):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        plt.close(fig)
        print(f'{task}: {clip.clip_id} routes {list(sources)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scope', choices=['dev', 'eval'], default='dev')
    review(parser.parse_args().scope)


if __name__ == '__main__':
    main()
