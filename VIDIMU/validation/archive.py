"""Stage a new TeamShare archive, compare all SHA-256 digests, then optionally remove scratch copies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time
from paths import HERE,WORK,ARCHIVE,DATA,ids
from provenance import digest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--remove-staging',action='store_true')
    p.add_argument('--destination',type=Path,default=ARCHIVE)
    args=p.parse_args()
    final=args.destination
    assert final.parent.resolve()==DATA.resolve() and final.name.startswith('frozen_validation')
    partial=final.with_name('.'+final.name+'.incoming')
    if final.exists():raise FileExistsError(f'{final} is already published. Use a new --destination.')
    if not (HERE/'private/checks.json').is_file():raise RuntimeError('Run finish.sh first')
    clips=ids()
    assert len(clips)==208
    assert all((WORK/'htd'/c/'done').is_file() and (WORK/'signals/htd_quiet_dn'/(c+'.npz')).is_file() for c in clips)
    assert len(list((HERE/'figures/revised/paper').glob('*.png')))==7
    source={c:json.loads((WORK/'inputs'/c/'source.json').read_text()) for c in clips}
    (WORK/'input_manifest.json').write_text(json.dumps(source,indent=1)+'\n')
    manifest={}
    for folder in ['pose','gvhmr','htd','signals','reference','cache']:
        for f in (WORK/folder).rglob('*'):
            if f.is_file():
                assert not f.is_symlink() and '.tmp' not in f.name
                manifest[f.relative_to(WORK)]=f
    for title in ['clips.txt','input_manifest.json']:
        manifest[Path(title)]=WORK/title
    for f in (HERE/'private').glob('*'):
        if f.suffix in {'.pkl','.json'}:manifest[Path('analysis')/f.name]=f
    for f in (HERE/'figures').rglob('*.png'):
        manifest[f.relative_to(HERE)]=f
    for f in [*HERE.glob('*.py'),*HERE.glob('*.sh'),HERE/'models.json',HERE/'README.md']:
        manifest[Path('code')/f.name]=f
    partial.mkdir(exist_ok=True)
    def publish(item):
        rel,f=item
        target=partial/rel
        hashval=digest(f)
        # The incoming directory is unpublished. Avoid per-file rename on the SMB share.
        for attempt in range(4):
            try:
                target.parent.mkdir(parents=True,exist_ok=True)
                if not target.is_file() or digest(target)!=hashval:
                    shutil.copyfile(f,target)
                if digest(target)!=hashval:raise IOError(f'Copy mismatch for {rel}')
                return f'{hashval}  {rel}\n',f.stat().st_size
            except OSError:
                if attempt==3:raise
                time.sleep(2**attempt)
    with ThreadPoolExecutor(6) as pool:
        checks=list(pool.map(publish,sorted(manifest.items())))
    assert {f.relative_to(partial) for f in partial.rglob('*') if f.is_file()}-{Path('SHA256SUMS')}==set(manifest)
    (partial/'SHA256SUMS').write_text(''.join(h for h,_ in checks))
    assert (partial/'SHA256SUMS').read_text()==''.join(h for h,_ in checks)
    for attempt in range(4):
        try:
            partial.rename(final)
            break
        except OSError:
            if final.exists() or attempt==3:raise
            time.sleep(2**attempt)
    print('Verified and published',len(checks),'files',sum(n for _,n in checks),'bytes in',final,flush=True)
    link=HERE/'archive'
    if link.is_symlink():link.unlink()
    link.symlink_to(final,target_is_directory=True)
    if args.remove_staging:
        # Remove only explicitly inventoried scratch files and input copies with recorded CRCs.
        from zlib import crc32
        assert WORK.resolve()==Path('/Data/zkavian/VIDIMU') and not WORK.is_symlink()
        for f in manifest.values():
            if f.is_relative_to(WORK):f.unlink()
        for c,files in source.items():
            folder=WORK/'inputs'/c
            for name,record in files.items():
                file=folder/name
                assert file.parent==folder and not file.is_symlink()
                value=0
                with file.open('rb') as stream:
                    for block in iter(lambda:stream.read(2**20),b''):value=crc32(block,value)
                if f'{value:08x}'!=record['crc']:raise IOError(file)
                file.unlink()
            (folder/'source.json').unlink()
        for f in sorted(WORK.rglob('*'),reverse=True):
            if f.is_dir() and not f.is_symlink() and not any(f.iterdir()):f.rmdir()

if __name__=='__main__':main()
