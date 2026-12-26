"""Join study alignments to original source provenance. Never use a recoded file as a fallback."""
from pathlib import Path
import json,h5py
import pandas as pd
import numpy as np
import vimu,tracks
from clocks import accepted
P=Path(__file__).resolve().parent/'private'
def build():
    cat=vimu.catalog()
    inv=pd.read_csv(vimu.PRIVATE/'checks/inventory.csv')
    cams=accepted(loose=True) # user requested relaxed screen, diagnostic in 06_clocks
    # All offsets below ADD to local camera seconds to give reference video seconds (experiment 23).
    views=tracks.views()
    result=[]
    for path,g in cat.groupby('real_aligned_imu'):
        with h5py.File(path) as f: info=json.loads(f.attrs['alignment_metadata'])
        if 'imu_camera_maps' not in info and (Path(path).parent/'alignment.json').exists(): info=json.loads((Path(path).parent/'alignment.json').read_text())
        if 'imu_camera_maps' not in info: print(list(info)[:12],str(path)[:70])
        for r in g.itertuples():
            offsets={}
            for v in views[views.clip_id.eq(r.clip_id)].itertuples():
                if v.is_main or v.clock_uncertainty_s<=.15:
                    offsets[v.camera]=(v.camera_offset_s,v.pose,'study')
            for v in inv[inv.clip_id.eq(r.clip_id)].itertuples():
                grp=cams[(cams.subject==r.subject)&(cams.task==r.task)&(cams.camera==v.camera)&(cams.body_camera==r.camera)]
                assert len(grp)<=1
                if len(grp)==1 and r.camera!=v.camera:
                    offsets[v.camera]=(grp.offset_s.iloc[0],v.pose,grp.source.iloc[0])
            for cam,(off,pose,clock) in offsets.items():
                meta=info.get('imu_camera_maps',{}).get(cam,{})
                prov=meta.get('provenance') or {}
                source=Path(prov.get('source_file') or '')
                result.append(dict(clip_id=r.clip_id,camera=cam,main=cam==r.camera,offset=off,pose=pose,
                    start=r.paired_start_s,end=r.paired_end_s,clock=clock,task=r.task,
                    file=str(source) if source.is_file() else None,origin=prov.get('source_start_s'),status=prov.get('status','missing'),
                    exists=source.is_file(),timebase=prov.get('source_time_base'),first=prov.get('source_first_pts_s')))
    df=pd.DataFrame(result)
    assert not df.duplicated(['clip_id','camera']).any()
    assert np.isfinite(df.offset).all()
    df.to_csv(P/'inventory.csv',index=False)
    print(df.groupby(['main','exists','status','timebase'],dropna=False).size(),df['first'].describe())
if __name__=='__main__': build()
