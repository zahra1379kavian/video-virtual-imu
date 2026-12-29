"""Use the study's detector and movement extractor where the required channels exist."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from preprocessing.imu.movement_phase import algorithms as alg
from preprocessing.imu.movement_phase.extract_phases import boundary_time
from preprocessing.imu.preprocess_imu import MOUNTING,body_frame,forward_candidates
from sensor_reconstruction import compare_pilot as ext
from motion import kinematics_values
from feature_status import MAIN
import vimu
from paths import WORK, HERE, ids

GAIT={'cadence':'Cadence (steps/min)','step_time':'Step time (s)','stride_time':'Stride time (s)',
      'step_time_sd':'Step SD (s)','step_time_cv':'Step CV (%)','stride_time_sd':'Stride SD (s)',
      'stride_time_cv':'Stride CV (%)','double_support_percent':'Double support (%)'}
CHAIR={'five_rise_duration':'Five rises (s)','rising_duration':'Rising time (s)',
       'lowering_duration':'Lowering time (s)','rising_peak_trunk_angular_speed':'Peak trunk rate (°/s)'}

def attrs(sid):
    mat,_,_=body_frame(np.asarray(MOUNTING[sid]['up']),forward_candidates(sid,False))
    return dict(R_body_from_sensor=mat,flipped=False,frame_source='Nominal body frame',
                standing_ref_file='upright',quiet_pitch_vs_standing_deg=0.,quiet_roll_vs_standing_deg=0.)

def trial(c,t,sensors,source):
    task='walk' if c[4:7]<'A04' else 'sit_to_stand'
    path=WORK/('reference' if source=='worn' else 'signals/'+source)/(c+'.npz')
    return dict(t=t,video_t=t,source_index=np.arange(len(t)),fs=50.,sensors=sensors,task=task,condition='',subject=c[:3],
                valid=np.ones(len(t),bool),path=path,clean_path=path,alignment=dict(id=c),quality=[],
                attrs=dict(stage='orientation' if source=='worn' else 'simulated'),stage='aligned',
                status='derived_orientation' if source=='worn' else 'simulated')

def paired(c,t,motion,source):
    """Shank-only contacts for everyone. Only the orientation and rate inputs are used."""
    sensors={}
    for i,d in motion.items():
        sid=vimu.SITES[i]
        r=d[source]['r']
        yaw,pitch,roll=r.as_euler('ZYX',degrees=True).T
        angles=np.column_stack([pitch,-roll,np.rad2deg(np.unwrap(np.deg2rad(yaw-yaw[0]))),d[source]['tilt']])
        values=dict(Gyroscope=d[source]['anatomical'],Angles=angles,Orientation=r.as_quat()[:,[3,0,1,2]])
        sensors[sid]=dict(values=values,valid=np.ones(len(t),bool),attrs=attrs(sid))
    block=trial(c,t,sensors,source)
    # extract()'s generic eligibility layer requires acceleration even when not used by detect_block.
    phase=alg.detect_block(block,alg.PARAMETERS,'shank')
    if block['task']=='walk':
        phase.update(method=alg.GAIT_METHODS['shank'],gait_sensors=alg.GAIT_SENSORS['shank'])
        results=ext.Features(block,phase)
        ext.analyze_temporal(results)
        for row in results.rows:
            if row['feature'] in GAIT:
                yield dict(site=row.get('side','both'),feature=GAIT[row['feature']],value=row['value'],events=row['n'])
    else:
        # Same timing and peak statistics as analyze_transitions. Its additional acceleration
        # outputs have no measured counterpart here. The project aggregates repeated windows by mean.
        rises=[x for x in phase['transitions'] if x['phase']=='rising' and x['complete'] and 'boundary_truncated' not in x['flags']]
        lowers=[x for x in phase['transitions'] if x['phase']=='lowering' and x['complete'] and 'boundary_truncated' not in x['flags']]
        def duration(x):
            return boundary_time(t,x['end'],.02,endpoint=True)-t[x['start']]
        def peak(x):
            return np.max(np.abs(np.rad2deg(sensors['6360']['values']['Gyroscope'][x['start']:x['end'],1])))
        vals=[boundary_time(t,rises[4]['end'],.02,endpoint=True)-t[rises[0]['start']]
              if len(rises)>=5 and np.all(phase['lanes']['task'][rises[0]['start']:rises[4]['end']]!='unclassified') else np.nan,
              np.mean(list(map(duration,rises))) if rises else np.nan,
              np.mean(list(map(duration,lowers))) if lowers else np.nan,
              np.mean(list(map(peak,rises))) if rises else np.nan]
        for feature,value in zip(CHAIR.values(),vals):
            yield dict(site='bilateral',feature=feature,value=value,events=len(rises),lowerings=len(lowers))

def virtual_only(job):
    """The original 15-site own-orientation branch, including virtual feet and accelerometers."""
    c,method=job
    with np.load(WORK/'signals'/method/(c+'.npz')) as f:
        data=dict(f)
    valid=(data['t']>=.25)&(data['t']<=data['t'][-1]-.25)
    t=data['t'][valid]
    sensors={}
    for i,sid in enumerate(vimu.SITES):
        r=Rotation.from_quat(data['quat'][i,valid][:,[1,2,3,0]])
        vals=kinematics_values(r,data['acc'][i,valid].astype(float),np.diff(t))
        vals['Gyroscope']=data['gyr'][i,valid].astype(float)
        sensors[sid]=dict(values=vals,attrs=attrs(sid),valid=np.ones(len(t),bool),acceleration_unfiltered=False)
    tr=trial(c,t,sensors,method)
    values,_=ext.extract_features(tr,None)
    wanted={k for k,_ in MAIN['walking' if tr['task']=='walk' else tr['task']]}
    return [dict(clip=c,method_id=method,activity=c[4:7],**(row | {'source':str(tr['path'].relative_to(WORK))})) for row in values if row['feature'] in wanted]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--ready',action='store_true')
    args=parser.parse_args()
    todo=[(c,m) for c in ids() if c[4:7]<='A04' for m in ['gv','htd_quiet_dn']
          if (WORK/'signals'/m/(c+'.npz')).exists()]
    assert args.ready or len(todo)==128
    with ProcessPoolExecutor(6) as pool:
        rows=pd.DataFrame([row for part in pool.map(virtual_only,todo) for row in part])
    dest=HERE/('private/pilot' if args.ready else 'private')
    dest.mkdir(parents=True,exist_ok=True)
    rows.to_pickle(dest/'virtual_only.pkl')
    print(rows.groupby('feature').value.count())
