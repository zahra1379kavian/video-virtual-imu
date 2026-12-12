"""Fetch pinned research dependencies and check the separately licensed body models."""

from study_paths import STUDY_STORE

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import shutil
from urllib.parse import quote
from urllib.request import urlopen

from .common import HERE, sha256, write_json


STORAGE = STUDY_STORE
REVISIONS = {'GVHMR': 'ee960bb6e2ea2d381aa97f08e9b71ef320b624b1', 'WIMUSim': '770d65a819b7988356834e3d51b00a201a3b9f5b'}
CHECKPOINTS = {'gvhmr/gvhmr_siga24_release.ckpt': ('1c9iCeKFN4Kr6cMPJ9Ss6Jdc3SZFnO5NP', 163508011), 'hmr2/epoch=10-step=25000.ckpt': ('1X5hvVqvqI9tvjUCb2oAlZxtgIKD9kvsc', 2709494041), 'vitpose/vitpose-h-multi-coco.pth': ('1sR8xZD9wrZczdDVo6zKscNLwvarIRhP5', 2549075546)}
CHECKSUMS = {'gvhmr/gvhmr_siga24_release.ckpt': '4fae7da2de388d5da3514cb27a2d003f364dacb280e9cf88972b710e589c6b91', 'hmr2/epoch=10-step=25000.ckpt': '2dcf79638109781d1ae5f5c44fee5f55bc83291c210653feead9b7f04fa6f20e', 'vitpose/vitpose-h-multi-coco.pth': '50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc'}


def download_checkpoint(item, root, mirror=False):
    import gdown

    name, (identity, size) = item
    source = f'https://huggingface.co/camenduru/GVHMR/resolve/main/{quote(name)}' if mirror else f'https://drive.google.com/file/d/{identity}/view'
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.stat().st_size != size:
        temporary = path.with_suffix(path.suffix + '.part')
        if mirror:
            with urlopen(source, timeout=60) as response, temporary.open('wb') as stream:
                shutil.copyfileobj(response, stream, length=8 * 1024 * 1024)
        else:
            gdown.download(id=identity, output=str(temporary), quiet=True, use_cookies=False)
        if not temporary.is_file() or temporary.stat().st_size != size:
            raise RuntimeError(f'Incomplete checkpoint download: {name}')
        temporary.replace(path)
    print(f'Checkpoint ready: {name}', flush=True)
    digest = sha256(path)
    if digest != CHECKSUMS[name]:
        raise ValueError(f'Checkpoint differs from the recorded public-mirror LFS hash: {name}')
    return dict(path=str(path), bytes=size, sha256=digest, source=source, official_drive_id=identity, acquired_from_public_mirror=mirror)


def inspect_assets(root):
    files = list(CHECKPOINTS) + ['body_models/smplx/SMPLX_NEUTRAL.npz', 'body_models/smpl/SMPL_NEUTRAL.pkl']
    return {name: (root / name).is_file() for name in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage', type=Path, default=STORAGE)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--mirror', action='store_true', help='Public checkpoint mirror when official Drive downloads are quota-limited; never downloads body models')
    args = parser.parse_args()
    root = args.storage / 'checkpoints'
    root.mkdir(parents=True, exist_ok=True)
    for repo, revision in REVISIONS.items():
        actual = subprocess.check_output(['git', '-C', str(HERE / 'Code/GVHMR_WIMUSim/dependencies/vendor' / repo), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != revision:
            raise ValueError(f'{repo} differs from the pinned pilot revision')
    target = HERE / 'Code/GVHMR_WIMUSim/dependencies/vendor/GVHMR/inputs/checkpoints'
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.symlink_to(root, target_is_directory=True)
    if target.resolve() != root.resolve():
        raise ValueError('Existing checkpoint directory points to a different installation')
    if args.download:
        with ThreadPoolExecutor(max_workers=2) as pool:
            records = list(pool.map(lambda item: download_checkpoint(item, root, args.mirror), CHECKPOINTS.items()))
        write_json(root / 'downloads.json', records)
    report = dict(revisions=REVISIONS, storage=str(args.storage), assets=inspect_assets(root))
    report['recovery_ready'] = all(ok for name, ok in report['assets'].items() if not name.endswith('SMPL_NEUTRAL.pkl'))
    write_json(root / 'status.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
