"""CRC-check and stage the selected unsynced original video, pose and IMU inputs."""
from zipfile import ZipFile
import hashlib
import json
import os
import re
import shutil
from paths import DATA, WORK

def copy(z, name, dest, offset=0):
    info = z.getinfo(name)
    info.header_offset -= offset
    temp = dest.with_suffix('.part')
    if not dest.exists() or dest.stat().st_size != info.file_size:
        with z.open(info) as f, temp.open('wb') as g:
            shutil.copyfileobj(f, g, 2**20)
        temp.replace(dest)
    return {'path':name, 'bytes':info.file_size, 'crc':f'{info.CRC:08x}'}

def main():
    os.umask(0o077)
    WORK.mkdir(exist_ok=True, parents=True)
    with ZipFile(DATA / 'dataset.zip') as z, ZipFile(next(DATA.glob('videosfullsize.zip*'))) as video:
        offset=z.infolist()[0].header_offset
        if offset not in (0,95975699): raise ValueError('Unrecognized archive offsets')
        clips=sorted(n.split('/')[-1][3:-4] for n in z.namelist()
                     if re.fullmatch(r'dataset/videoandimus/(S\d+)/ik_\1_A\d+_T\d+.mot',n))
        assert len(clips)==len({c[:7] for c in clips})==208 and len({c[:3] for c in clips})==16
        (WORK/'clips.txt').write_text('\n'.join(clips)+'\n')
        for i,c in enumerate(clips):
            s=c[:3]
            dest=WORK/'inputs'/c
            dest.mkdir(exist_ok=True,parents=True)
            src=f'dataset/videoandimus/{s}/'
            manifest={}
            for name in [c+'.csv',c+'.sto',c+'.raw','ik_'+c+'.mot']:
                manifest[name]=copy(z,src+name,dest/name,offset)
            manifest['input.mp4']=copy(video,f'videosfullsize/videosoriginal/{s}/{c}.mp4',dest/'input.mp4')
            path=f'videosfullsize/videosbodytrack/{s}/{c}.mp4.out'
            if path in video.namelist():
                manifest['pose.out']=copy(video,path,dest/'pose.out')
            (dest/'source.json').write_text(json.dumps(manifest,indent=2))
            print(i+1,c,flush=True)
if __name__=='__main__':main()
