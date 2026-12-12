"""Audit full TUG phase visibility separately from matched-clip model scoring."""

import numpy as np
import pandas as pd

from shared.evaluation import load_trial
from shared.inputs import RUN, catalog, pose
from walking_reconstruction.walking import on_clock
from turns_and_chair_rises.tracking import OUT
from preprocessing.imu.movement_phase.algorithms import extract


def check():
    cameras = pd.read_csv(RUN/'manifest.csv').query("task=='tug' and status in ['ready','insufficient_torso_visibility']")
    phases = ['chair_rise','outward_walk','180_turn','return_walk','chair_turn_and_sit']
    rows = []
    for r in catalog().query("task=='tug'").itertuples():
        trial = load_trial(r.real_aligned_imu)
        t = trial['video_t']
        labels = np.asarray(extract(trial)['lanes']['task'])
        matched = (t>=r.paired_start_s)&(t<=r.paired_end_s)
        visible = np.zeros(len(t),bool)
        for view in cameras[cameras.clip_id.eq(r.clip_id)].itertuples():
            vt,xy = pose(view.pose)
            vt += view.camera_offset_s
            ok = np.isfinite(xy[:,[5,6,11,12]]).all(2).sum(1)>=3
            fs = 1/np.median(np.diff(vt))
            support = np.where(ok,1.,np.nan)
            visible |= np.isfinite(on_clock(vt,support,t,fs,3))
        for phase in [*phases,'all_samples']:
            which = trial['valid'] & ((labels==phase) if phase!='all_samples' else True)
            rows.append(dict(clip_id=r.clip_id,subject=r.subject,cohort=r.cohort,phase=phase,recorded_s=which.sum()/trial['fs'],paired_s=(which&matched).sum()/trial['fs'],visible_s=(which&visible).sum()/trial['fs'],visible_outside_pair_s=(which&visible&~matched).sum()/trial['fs']))
    pd.DataFrame(rows).to_csv(OUT/'full_tug_camera_coverage.csv',index=False)


if __name__=='__main__':
    check()
