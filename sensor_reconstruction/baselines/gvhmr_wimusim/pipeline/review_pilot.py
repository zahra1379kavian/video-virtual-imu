"""Render motion and compact participant/feet and signal review figures."""

import argparse
import json
import os
from pathlib import Path
import sys

import av
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from .common import HERE, write_json
from .compare_pilot import crop_video
from extract_imu_features import load_trial


def contact_sheet(folder, filename='input.mp4', boxes=True):
    timing = np.load(folder / 'timing.npz')
    indices = np.linspace(0, len(timing['model_timestamps']) - 1, 6, dtype=int)
    frames = {}
    with av.open(str(folder / filename)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in indices:
                frames[i] = frame.to_ndarray(format='rgb24')
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 14}):
        fig, axes = plt.subplots(2, 3, figsize=(15, 6))
        for axis, i in zip(axes.flat, indices):
            axis.imshow(frames[i])
            if boxes:
                x, y, right, bottom = timing['bbx_xyxy'][i]
                axis.add_patch(Rectangle((x, y), right - x, bottom - y, fill=False, color='#00bb44', linewidth=1.5))
            axis.set_title(f'{timing["model_timestamps"][i]:.2f} s')
            axis.axis('off')
        fig.tight_layout(pad=.3)
        fig.savefig(folder / f'{Path(filename).stem}_review.png', dpi=140)
        plt.close(fig)


def render(folder):
    from omegaconf import OmegaConf
    sys.path.insert(0, str(HERE / 'Code/GVHMR_WIMUSim/dependencies/vendor/GVHMR'))
    from tools.demo.demo import render_incam, render_global

    previous = Path.cwd()
    try:
        os.chdir(HERE / 'Code/GVHMR_WIMUSim/dependencies/vendor/GVHMR')
        paths = dict(hmr4d_results=str(folder / 'gvhmr/hmr4d_results.pt'), bbx=str(folder / 'gvhmr/preprocess/bbx.pt'), incam_video=str(folder / 'gvhmr/overlay.mp4'), global_video=str(folder / 'gvhmr/world.mp4'))
        config = OmegaConf.create(dict(video_path=str(folder / 'input.mp4'), paths=paths))
        render_incam(config)
        render_global(config)
    finally:
        os.chdir(previous)
    contact_sheet(folder, 'gvhmr/overlay.mp4', boxes=False)
    contact_sheet(folder, 'gvhmr/world.mp4', boxes=False)


def render_snapshots(folder):
    import torch
    from hmr4d.utils.smplx_utils import make_smplx
    from hmr4d.utils.vis.renderer import Renderer

    timing = np.load(folder / 'timing.npz')
    indices = np.linspace(0, len(timing['model_timestamps']) - 1, 6, dtype=int)
    images = []
    with av.open(str(folder / 'input.mp4')) as video:
        for i, frame in enumerate(video.decode(video=0)):
            if i in indices:
                images.append(frame.reformat(width=1280, height=720).to_ndarray(format='rgb24'))
        original_width, original_height = video.streams.video[0].width, video.streams.video[0].height
    previous = Path.cwd()
    try:
        os.chdir(HERE / 'Code/GVHMR_WIMUSim/dependencies/vendor/GVHMR')
        prediction = torch.load(folder / 'gvhmr/hmr4d_results.pt', map_location='cpu')
        body = make_smplx('supermotion').cuda()
        mapping = torch.load('hmr4d/utils/body_model/smplx2smpl_sparse.pt').cuda()
        faces = make_smplx('smpl').faces
        params = {key: value[indices].cuda() for key, value in prediction['smpl_params_incam'].items()}
        with torch.no_grad():
            vertices = torch.stack([mapping @ value for value in body(**params).vertices])
            intrinsics = prediction['K_fullimg'][0].clone()
            intrinsics[0] *= 1280 / original_width
            intrinsics[1] *= 720 / original_height
            renderer = Renderer(1280, 720, device='cuda', faces=faces, K=intrinsics)
            overlays = [renderer.render_mesh(vertex, image, [.8, .8, .8]) for vertex, image in zip(vertices, images)]
    finally:
        os.chdir(previous)
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 13}):
        fig, axes = plt.subplots(2, 3, figsize=(15, 6))
        for axis, i, overlay in zip(axes.flat, indices, overlays):
            axis.imshow(overlay)
            axis.set_title(f'{timing["model_timestamps"][i]:.2f} s')
            axis.axis('off')
        fig.tight_layout(pad=.3)
        fig.savefig(folder / 'overlay_review.png', dpi=120)
        plt.close(fig)
        motion = np.load(folder / 'simulation/motion.npz')
        data = np.load(folder / 'simulation/kinematics.npz')
        joints, times = data['joints'], data['times']
        indices = np.linspace(0, len(times) - 1, 6, dtype=int)
        low, high = joints.min(axis=(0, 1)), joints.max(axis=(0, 1))
        center, span = (low + high) / 2, max(float((high - low).max()), 1)
        fig = plt.figure(figsize=(14, 9))
        for panel, i in enumerate(indices, 1):
            axis = fig.add_subplot(2, 3, panel, projection='3d')
            axis.plot(*joints[:, 0].T, color='#aaaaaa', linewidth=.6)
            for child, parent in enumerate(motion['parents'][1:], 1):
                axis.plot(*joints[i, [parent, child]].T, color='#333333', linewidth=1.6)
            axis.scatter(*joints[i, [10, 11]].T, c=['#2866a2', '#ab4141'], s=20)
            axis.set(xlim=(center[0] - span / 2, center[0] + span / 2), ylim=(center[1] - span / 2, center[1] + span / 2), zlim=(center[2] - span / 2, center[2] + span / 2), xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)', title=f'{times[i]:.2f} s')
            axis.set_box_aspect([1, 1, 1])
        fig.subplots_adjust(left=.03, right=.97, bottom=.06, top=.96, hspace=.25, wspace=.12)
        fig.savefig(folder / 'world_review.png', dpi=120, bbox_inches='tight')
        plt.close(fig)
    write_json(folder / 'review_manifest.json', dict(method='six evenly spaced mesh overlays and world skeletons; entire pelvis path shown', full_video_rendered=False, metric_distance_independently_validated=False))


def plot_signals(folder):
    clip = json.loads((folder / 'clip.json').read_text())
    report = json.loads((folder / 'comparison/report.json').read_text())
    trials = [load_trial(clip['aligned']), load_trial(folder / 'simulation/simulated_imu.h5')]
    trials = [crop_video(trial, *report['video_interval_s']) for trial in trials]
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 12, 'axes.labelsize': 14}):
        fig, axes = plt.subplots(3, 2, figsize=(10, 7.5), sharex=True)
        for row, (sid, label) in enumerate([('6360', 'Lumbar'), ('7469', 'Left foot'), ('7452', 'Right foot')]):
            for col, (signal, axis, unit) in enumerate([('Accelerometer', 2, 'm/s²'), ('Gyroscope', 1, 'rad/s')]):
                for trial, color, name in zip(trials, ['#222222', '#2866a2'], ['Real', 'Simulated']):
                    times = trial['video_t'] - report['video_interval_s'][0]
                    values = trial['sensors'][sid]['values'][signal][:, axis]
                    axes[row, col].plot(times, values, color=color, linewidth=1, label=name)
                axes[row, col].set_title(label + (' · acceleration Z' if col == 0 else ' · gyroscope Y'))
                axes[row, col].set_ylabel(unit)
                axes[row, col].spines[['top', 'right']].set_visible(False)
        axes[0, 0].legend(frameon=False)
        for axis in axes[-1]:
            axis.set_xlabel('Time from paired interval start (s)')
        fig.tight_layout(pad=.6)
        fig.savefig(folder / 'comparison/signals.png', dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--input-only', action='store_true')
    parser.add_argument('--full-video', action='store_true')
    args = parser.parse_args()
    folder = args.clip.resolve()
    contact_sheet(folder)
    if not args.input_only:
        (render if args.full_video else render_snapshots)(folder)
        plot_signals(folder)


if __name__ == '__main__':
    main()
