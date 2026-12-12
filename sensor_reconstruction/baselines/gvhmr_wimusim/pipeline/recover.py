"""Run upstream GVHMR with the reviewed participant boxes and a recorded time mapping."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import av
import numpy as np

from .common import HERE, sha256, write_json
from .setup_pilot import REVISIONS


def recover(clip):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'dependencies/vendor/GVHMR'))
    import hydra
    from hydra import compose, initialize_config_module
    import torch
    from hmr4d.configs import register_store_gvhmr
    from hmr4d.model.gvhmr.gvhmr_pl_demo import DemoPL
    from hmr4d.utils.geo.hmr_cam import estimate_K, get_bbx_xys_from_xyxy
    from hmr4d.utils.geo_transform import compute_cam_angvel
    from hmr4d.utils.net_utils import detach_to_cpu
    from hmr4d.utils.preproc import Extractor, VitPoseExtractor

    folder = clip.resolve()
    video_path = str(folder / 'input.mp4')
    manifest = json.loads((folder / 'clip.json').read_text())
    if sha256(folder / 'input.mp4') != manifest['clip_sha256'] or sha256(folder / 'timing.npz') != manifest['timing_sha256']:
        raise ValueError('Prepared clip or timestamp mapping changed')
    accepted = manifest.get('visual_review') in ['participant_and_feet_visible', 'participant_identified_occlusion_flagged']
    if manifest.get('scope') == 'main_evaluation' and manifest.get('visual_review') == 'automated_track_QC':
        from .study import validate_procedure
        validate_procedure(folder.parent)
        accepted = True
    if not accepted:
        raise ValueError('Review the prepared clip before running recovery')
    timing = np.load(folder / 'timing.npz')
    output = folder / 'gvhmr'
    output.mkdir(exist_ok=True)
    preprocessing = output / 'preprocess'
    preprocessing.mkdir(exist_ok=True)
    os.chdir(HERE / 'Code/GVHMR_WIMUSim/dependencies/vendor/GVHMR')
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        width, height = stream.width, stream.height
        length = sum(1 for _ in container.decode(stream))
    if length != len(timing['model_timestamps']):
        raise ValueError('Model-frame count differs from the saved timestamp mapping')
    boxes = torch.from_numpy(timing['bbx_xyxy']).float()
    bbx = get_bbx_xys_from_xyxy(boxes)
    torch.save({'bbx_xyxy': boxes, 'bbx_xys': bbx}, preprocessing / 'bbx.pt')
    started = time.monotonic()
    with torch.no_grad():
        if not (preprocessing / 'vitpose.pt').exists():
            print('ViTPose on the reviewed participant boxes', flush=True)
            pose = VitPoseExtractor()
            torch.save(pose.extract(video_path, bbx), preprocessing / 'vitpose.pt')
            del pose
            torch.cuda.empty_cache()
        if not (preprocessing / 'vit_features.pt').exists():
            print('HMR2 appearance features', flush=True)
            extractor = Extractor()
            torch.save(extractor.extract_video_features(video_path, bbx), preprocessing / 'vit_features.pt')
            del extractor
            torch.cuda.empty_cache()
        body_model = Path('inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz')
        report = dict(gvhmr_revision=REVISIONS['GVHMR'], device=torch.cuda.get_device_name(), frames=length, preprocessing_completed=True, preprocessing_elapsed_s=time.monotonic() - started, camera_intrinsics='upstream_estimate_K; metric_scale_not_validated', source_timing_sha256=manifest['timing_sha256'])
        if not body_model.exists():
            report.update(recovery_completed=False, status='blocked_missing_licensed_SMPLX_NEUTRAL.npz', next_action='Register at https://smpl-x.is.tue.mpg.de/ and provide the licensed neutral NPZ model')
            write_json(output / 'status.json', report)
            print(json.dumps(report, indent=2))
            return 2
        register_store_gvhmr()
        with initialize_config_module(version_base='1.3', config_module='hmr4d.configs'):
            config = compose(config_name='demo', overrides=['static_cam=True', 'video_name=pilot'])
        intrinsics = estimate_K(width, height).repeat(length, 1, 1)
        data = dict(length=torch.tensor(length), bbx_xys=bbx, kp2d=torch.load(preprocessing / 'vitpose.pt'), K_fullimg=intrinsics, cam_angvel=compute_cam_angvel(torch.eye(3).repeat(length, 1, 1)), f_imgseq=torch.load(preprocessing / 'vit_features.pt'))
        model = hydra.utils.instantiate(config.model, _recursive_=False)
        model.load_pretrained_model(config.ckpt_path)
        prediction = detach_to_cpu(model.eval().cuda().predict(data, static_cam=True))
        torch.save(prediction, output / 'hmr4d_results.pt')
        report.update(recovery_completed=True, status='motion_recovered_pending_quality_review', elapsed_s=time.monotonic() - started, body_model_sha256=sha256(body_model), result_sha256=sha256(output / 'hmr4d_results.pt'))
        write_json(output / 'status.json', report)
    print(json.dumps(report, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    args = parser.parse_args()
    raise SystemExit(recover(args.clip))


if __name__ == '__main__':
    main()
