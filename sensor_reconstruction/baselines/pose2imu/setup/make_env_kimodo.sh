#!/usr/bin/env bash
# Phase 0, step 2: environment for Method B (POSE2IMU pipeline 2: Qwen3-VL, anchors, Kimodo, IMU export)
# and for Method A's Qwen3-VL step (HY-Motion pins an older transformers, so the VLM runs here).
# Follows upstream config_envs.sh section 3: Python 3.10, PyTorch for CUDA 12.4, `pip install -e kimodo`
# at the commit POSE2IMU pins as its submodule, transformers==5.1.0, huggingface_hub, accelerate,
# safetensors, av. A venv replaces the conda env because /home (conda's default) is full.
set -euo pipefail
STORAGE=/Data/zkavian/reconstruct_sensors_by_camera
ENV=$STORAGE/envs/kimodo
P2I=$STORAGE/upstream/POSE2IMU-Framework
export PIP_CACHE_DIR=$STORAGE/pip-cache TMPDIR=$STORAGE/tmp
mkdir -p "$TMPDIR"

# The submodule URL is an SSH address; fetch the same repository over HTTPS at the pinned commit.
if [ ! -f $P2I/kimodo/pyproject.toml ]; then
  git -C $P2I -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init kimodo
fi
echo "kimodo submodule at $(git -C $P2I/kimodo rev-parse HEAD)"

[ -x $ENV/bin/python ] || /usr/bin/python3.10 -m venv $ENV
$ENV/bin/pip install --quiet --upgrade pip wheel setuptools
$ENV/bin/pip install --quiet torch==2.5.1 torchvision==0.20.1
# Kimodo's C++ post-processing extension is built by CMake. With the venv not activated, CMake found
# the system-wide conda Python 3.14 and built for the wrong interpreter, so activate the venv first.
export VIRTUAL_ENV=$ENV PATH=$ENV/bin:$PATH
rm -f $P2I/kimodo/MotionCorrection/python/motion_correction/_motion_correction.cpython-314-*.so
$ENV/bin/pip install --quiet -e $P2I/kimodo
$ENV/bin/pip install --quiet --upgrade "transformers==5.1.0" huggingface_hub accelerate safetensors av
$ENV/bin/pip install --quiet scipy pyyaml pandas h5py scikit-learn matplotlib
$ENV/bin/pip freeze > $STORAGE/envs/kimodo.lock.txt
$ENV/bin/python - <<'EOF'
import torch, transformers, kimodo
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(),
      'transformers', transformers.__version__, 'kimodo', kimodo.__file__)
from transformers import Qwen3VLForConditionalGeneration  # noqa: F401
print('Qwen3VLForConditionalGeneration import ok')
try:
    import motion_correction  # noqa: F401
    print('motion_correction extension ok')
except Exception as error:
    print('motion_correction import FAILED:', repr(error))
EOF
echo "ENV kimodo READY $(date -Is)"
