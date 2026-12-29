"""Identify the checkpoints, source implementations and Python environments used for inference."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
from paths import HERE, ROOT, HTD, P, VENDOR

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda:stream.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

def version(folder):
    return subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip()

def setup():
    model=Path.home()/'.cache/fall_pose_models'
    checkpoints=VENDOR/'GVHMR/inputs/checkpoints'
    weights=[model/'rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth',
             model/'rtmw-dw-x-l_simcc-cocktail14_270e-384x288-20231122.pth',
             checkpoints/'gvhmr/gvhmr_siga24_release.ckpt',checkpoints/'hmr2/epoch=10-step=25000.ckpt',
             checkpoints/'body_models/smplx/SMPLX_NEUTRAL.npz',HTD/'weights/pvanet.pt']
    files=[ROOT/'preprocessing'/f for f in ['run_pose_pipeline.py','pose_quality.py','imu/movement_phase/algorithms.py']]
    files+=[P/'12_followup'/f for f in ['stride_peaks.py','quiet.py','paper_figures/layout.py','paper_figures/labels.py']]
    files+=[P/'11_evaluation/clinical.py',ROOT/'Claude_try/lib/vimu.py',ROOT/'movement_features/main_code/extract_imu_features.py',
            ROOT/'sensor_reconstruction/baselines/gvhmr_wimusim/pipeline/virtual_imu.py',
            ROOT/'sensor_reconstruction/track_fusion/tracking/shared/tracking.py',
            HTD/'HTD/scripts/demo_pvanet.py',HTD/'HTD/scripts/demo_optimization.py']
    cmd='import importlib.metadata as m, json, sys; print(json.dumps(dict(python=sys.version,packages={d.name:d.version for d in m.distributions() if d.name.lower() in '+repr([
        'torch','scipy','numpy','pandas','matplotlib','h5py','mmcv','mmengine','mmdet','mmpose','av',
        'opencv-python','opencv-python-headless','pytorch-lightning','hydra-core','smplx','pytorch3d'])+'})))'
    env={key:json.loads(subprocess.check_output([os.environ[key],'-c',cmd],text=True)) for key in ['AP','PP','GP']}
    return dict(target='htd_quiet_dn',model_training=False,vidimu_fine_tuning=False,
                simulation_hz=50,simulation_lowpass_hz=6,video_hz=30,
                environments=env,vendor_commits={n:version(VENDOR/n) for n in ['GVHMR','WIMUSim']},
                checkpoint_sha256={f.name:digest(f) for f in weights},
                study_source_sha256={str(f.relative_to(ROOT)):digest(f) for f in files})

if __name__=='__main__':
    manifest=HERE/'models.json'
    observed=setup()
    if manifest.is_file():
        if observed!=json.loads(manifest.read_text()):
            raise SystemExit('Environment, checkpoint or upstream code changed. Compare to models.json before rerunning.')
    else:
        manifest.write_text(json.dumps(observed,indent=2,sort_keys=True)+'\n')
    print('Verified six checkpoint files')
