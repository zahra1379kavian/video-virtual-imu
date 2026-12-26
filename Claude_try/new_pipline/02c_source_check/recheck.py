"""Ancillary source audit after the locked single-source analysis.
Use the original timing record and the project's own pixel verification thresholds.
No extension to clips spanning files or lacking a timing record."""
from pathlib import Path
import sys,json,csv,re
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import pandas as pd,numpy as np
from common import ROOT,save,plt,colors
import vimu
from preprocessing.imu.sensor_video_alignment.alignment_provenance import read_clip_provenance
H=Path(__file__).resolve().parent
P=H/'private'
def verify(job):
    path,cam=job
    meta=json.loads((Path(path).parent/'alignment.json').read_text())['imu_camera_maps'][cam]['provenance']
    clip=Path(meta['video_file'])
    subject=clip.parents[1].name
    if meta['status']=='auto_verified_clip_segments':return path,cam,{'status':'segmented'}
    folder=clip.parents[3]/'N882A6'/subject/'Video'
    sources=[x for x in folder.glob('*') if x.suffix.lower() in ('.avi','.dav') and re.search('(^|_)'+cam+'(_|[.])',x.name,re.I)]
    if len(sources)!=1:return path,cam,{'status':'ambiguous file'}
    with open(meta['timing_file'],encoding='utf-8-sig') as f:
        matches=[r for r in csv.reader(f) if len(r)==6 and r[0].strip()==subject[3:] and r[1].strip() in ('all',cam) and r[2].casefold()==clip.stem.casefold()]
    if len(matches)!=1:return path,cam,{'status':'no unique trim'}
    record=matches[0]
    # Substitute only the unique filename in a temporary record, never the timing.
    with TemporaryDirectory() as tmp:
        table=Path(tmp)/'check.csv'
        with table.open('w') as f:csv.writer(f).writerow(record[:5]+[str(sources[0])])
        result=read_clip_provenance(clip,clip.parents[2],table)
    return path,cam,result
if __name__=='__main__':
    df=pd.read_csv(ROOT/'02b_recorder/private/inventory.csv')
    df['body_offset']=df.clip_id.map(df[df.main].set_index('clip_id').offset)
    df=df[~df.exists].merge(vimu.catalog()[['clip_id','real_aligned_imu']],on='clip_id')
    jobs=set(zip(df.real_aligned_imu,df.camera))
    with ProcessPoolExecutor(4) as pool: results={(p,c):x for p,c,x in pool.map(verify,sorted(jobs))}
    out=[]
    for r in df.itertuples(index=False):
        data=results[r.real_aligned_imu,r.camera]
        fields=r._asdict()
        fields['status']=data['status']
        if data['status']=='auto_verified_clip_source':
            fields.update(file=data['source_file'],origin=data['source_start_s'],first=data['source_first_pts_s'],timebase=data['source_time_base'],exists=True)
        out.append(fields)
    pd.to_pickle(results,P/'checks.pkl')
    t=pd.DataFrame(out)
    t.to_csv(P/'checked.csv',index=False)
    g=t.groupby(['main','status']).size()
    g.to_csv(H/'source_counts.csv')
    print(g)
