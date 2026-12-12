#!/usr/bin/env bash
# Sockeye login node: Python 3.10.12 + the pinned packages of envs/kimodo + Kimodo with its C++ post-processing
# extension, built on the node's local /tmp as one relocatable folder and stored on scratch as ONE tar file
# (scratch is very slow for many small files). Each job unpacks it on its own node.
#   run as a login shell (the compiler comes from a module):  bash -l make_env_kimodo_remote.sh [--resume]
set -e
module load gcc/9.4.0          # the login node has no C++ compiler without it (Kimodo's extension needs C++17)
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
B=/tmp/zkavian-envs/kimodo
SRC=/tmp/zkavian-envs/kimodo_src
export UV_CACHE_DIR=/tmp/zkavian-uv-cache UV_PYTHON_INSTALL_DIR=$B UV_HTTP_TIMEOUT=900 UV_LINK_MODE=copy UV_PYTHON_INSTALL_BIN=0   # no link in ~/.local/bin
UV=$W/tools/uv/uv
if [ "$1" != "--resume" ]; then          # --resume: the packages are installed already, only build Kimodo and pack
  rm -rf $B && mkdir -p $B
  $UV python install 3.10.12
fi
PY=$(ls -d $B/cpython-3.10.12-*/bin/python3.10)
if [ "$1" != "--resume" ]; then
  # --no-deps: the list is the complete frozen set of the lab server (pip accepted gradio next to the older
  # huggingface-hub that Kimodo's lock file pins; a resolver refuses that pair), so it is installed exactly as listed
  $UV pip install --python $PY --system --break-system-packages --no-deps -r $W/VSMP_IMU/jobs/sockeye/requirements_kimodo.txt
  $UV pip install --python $PY --system --break-system-packages cmake setuptools wheel
fi
rm -rf $SRC
# Kimodo at the commit POSE2IMU pins, non-editable, so that the built extension travels inside the environment
cp -r $W/storage/upstream/POSE2IMU-Framework/kimodo $SRC
export PATH=$(dirname $PY):$PATH Python3_ROOT_DIR=$(dirname $(dirname $PY))
$UV pip install --python $PY --system --break-system-packages --no-deps --no-build-isolation $SRC
cd /tmp
$PY - <<'PYEOF'
import torch, transformers, peft, kimodo, motion_correction
from motion_correction import _motion_correction
print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)
print('kimodo', kimodo.__file__)
print('extension', _motion_correction.__file__)
PYEOF
$PY -m compileall -q -j 8 $(dirname $(dirname $PY))/lib/python3.10/site-packages > /dev/null 2>&1 || true
du -sh $B | cut -f1
mkdir -p $W/env
tar cf $W/env/kimodo_env.tar.tmp -C $B . && mv $W/env/kimodo_env.tar.tmp $W/env/kimodo_env.tar
ls -la $W/env/kimodo_env.tar
echo ENV_KIMODO_DONE
