"""Method B adapter: shared paths, the dataset view that upstream expects, and upstream imports.

Upstream (H-IAAC/POSE2IMU-Framework, commit 5866a7a, Kimodo submodule 1f05cd6) is used unchanged.
It is written for the RobotEmotions dataset and recognises clips by the id pattern
`robot_emotions_<domain>_u<NN>_tag<NN>`, so each of our clips gets such an id:
    domain = task (walk, turn360, sittostand, tug, swayopen, swayclosed)
    user   = participant number
    tag    = running number of the clip within participant and task
The table results/POSE2IMU/<scope>_clips.csv maps these ids back to our clip ids.

Environment: envs/kimodo for every step; ViTPose/MotionBERT run in envs/openmmlab as the subprocess
that upstream starts itself.
"""
import os
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / 'vsmp_imu'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sensor_reconstruction.evaluation.route_comparison import manifest, paths  # noqa: E402

UPSTREAM = paths.UPSTREAM / 'POSE2IMU-Framework'
UPSTREAM_COMMIT = '5866a7a9d541feaa58e1716a3744efd03a90c047'
KIMODO_COMMIT = '1f05cd68e6d562a45be99ac5d7216652bb147d4e'
DOMAIN = {('walk', '6min'): 'walk', ('turn_360', '1x'): 'turn360', ('sit_to_stand', '5x'): 'sittostand', ('tug', '3m_walkway'): 'tug',
          ('sway', 'eyes_open'): 'swayopen', ('sway', 'eyes_closed'): 'swayclosed'}
TASK_LABEL = {'walk': 'walking test', 'turn_360': '360 degree turn test', 'sit_to_stand': 'five times sit to stand test',
              'tug': 'timed up and go test', 'sway': 'quiet standing balance test'}
QWEN_SIDE = 384                    # window videos for Qwen3-VL: 48 frames at 384 px = 3,456 visual tokens (448 px ran out of memory on the two 24 GB cards)


def route_root(scope):
    return paths.ROUTES / 'B' / scope


def use_upstream():
    """Make `pose_module` and `robot_emotions_vlm` importable and let upstream find conda and the openmmlab env."""
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    # The submodule folder `kimodo/` would otherwise be imported as an empty namespace package and hide the
    # real `kimodo` package inside it (upstream works around this in `_import_kimodo_package`).
    if str(UPSTREAM / 'kimodo') not in sys.path:
        sys.path.insert(0, str(UPSTREAM / 'kimodo'))
    os.environ['PATH'] = '/opt/miniconda3/bin:' + os.environ.get('PATH', '')
    os.environ.setdefault('CONDA_ENVS_PATH', str(paths.ENVS))
    os.environ.setdefault('CONDA_PKGS_DIRS', str(paths.STORAGE / 'conda-pkgs'))
    os.environ.setdefault('HF_HOME', str(paths.HF_HOME))
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TORCH_HOME', str(paths.STORAGE / 'torch-home'))
    os.environ.setdefault('XDG_CACHE_HOME', str(paths.STORAGE / 'xdg-cache'))


def clip_table(scope):
    """Our clips with their upstream-style ids."""
    clips = manifest.load('clips', scope).sort_values(['subject', 'task', 'condition', 'paired_start_s']).reset_index(drop=True)
    clips['domain'] = [DOMAIN[t, c] for t, c in zip(clips.task, clips.condition)]
    clips['user_id'] = clips.subject.str.removeprefix('Sub').astype(int)
    clips['tag_number'] = clips.groupby(['subject', 'domain']).cumcount() + 1
    clips['b_clip_id'] = [f'robot_emotions_{d}_u{u:02d}_tag{t:02d}' for d, u, t in zip(clips.domain, clips.user_id, clips.tag_number)]
    if clips.b_clip_id.duplicated().any():
        raise ValueError('Upstream-style clip ids are not unique')
    output = paths.RESULTS / 'POSE2IMU'
    output.mkdir(parents=True, exist_ok=True)
    clips[['scope', 'clip_id', 'b_clip_id', 'subject', 'task', 'condition', 'domain', 'user_id', 'tag_number', 'paired_start_s', 'paired_end_s']].to_csv(
        output / f'{scope}_clips.csv', index=False)
    return clips


def read_jsonl(path):
    import json
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    import json
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def lookup(scope):
    table = pd.read_csv(paths.RESULTS / 'POSE2IMU' / f'{scope}_clips.csv')
    return table.set_index('b_clip_id')
