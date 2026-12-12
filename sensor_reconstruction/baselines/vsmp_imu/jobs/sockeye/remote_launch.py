#!/usr/bin/env python3
"""Run one of the project's job modules, unchanged, on a machine where the storage folder has another location.

The modules hold the storage folder of this server as a constant (/Data/zkavian/reconstruct_sensors_by_camera).
On another machine (UBC ARC Sockeye) the same sub-folders (upstream/, hf_home/, outputs/routes_20261110/) live
under $VSMP_REMOTE_STORAGE. This launcher points the constants there BEFORE the job module is imported and then
calls the module's own `main()`. Nothing else is changed: same code, same settings, same seeds.

    cd <copy of VSMP_IMU> && VSMP_REMOTE_STORAGE=/scratch/.../vsmp python jobs/sockeye/remote_launch.py \
        method_a.run_motion --scope eval --route A --shard 0/4

Only steps that need no participant video are meant to run this way: method_a.run_motion (text prompt -> motion),
POSE2IMU.b34_generate and POSE2IMU.b4_joined (sentence + keyframes -> motion).
"""
import importlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]            # .../VSMP_IMU
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

storage = Path(os.environ['VSMP_REMOTE_STORAGE']).resolve()
from sensor_reconstruction.evaluation.route_comparison import paths                     # noqa: E402

LOCAL = paths.STORAGE
paths.STORAGE = storage
for name in ['MAIN', 'PILOT', 'FROZEN', 'ROUTES', 'UPSTREAM', 'HF_HOME', 'ENVS', 'PY_EXTRACT']:
    setattr(paths, name, storage / Path(getattr(paths, name)).relative_to(LOCAL))

module_name, sys.argv = sys.argv[1], [sys.argv[1]] + sys.argv[2:]
if module_name == 'method_a.run_motion':
    from method_a import hymotion_backend as hy
    hy.STORAGE, hy.REPO, hy.HUB = storage, storage / 'upstream/HY-Motion-1.0', storage / 'hf_home/hub'
if module_name == 'method_a.run_describe':
    from method_a import vlm                              # holds its own copy of the storage folder, like hymotion_backend
    vlm.MODEL = storage / Path(vlm.MODEL).relative_to(vlm.STORAGE)
    vlm.STORAGE = storage
only = os.environ.get('VSMP_ONLY_PARTS')
if only:
    # Sharding of Method A's describe job without touching its code: the table of pieces is cut down to the
    # part ids listed in this file. Each piece has its own fixed seed (from its id), so the order does not matter.
    from sensor_reconstruction.evaluation.route_comparison import manifest as _manifest
    _wanted, _load = set(Path(only).read_text().split()), _manifest.load

    def _load_only(name, *args, **kwargs):
        table = _load(name, *args, **kwargs)
        return table[table.part_id.isin(_wanted)] if name == 'a_pieces' else table
    _manifest.load = _load_only
os.environ.setdefault('HF_HOME', str(paths.HF_HOME))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
print(f'remote launch: {module_name} with storage {storage}', flush=True)
importlib.import_module(module_name).main()
