#!/usr/bin/env bash
# Sockeye login node: Python 3.10.12 + the pinned packages of envs/vsmp (same versions as on the lab server),
# built on the node's local /tmp as one relocatable folder and stored on scratch as ONE tar file (scratch is very
# slow for many small files). Each job unpacks it on its own node (see hymotion.sbatch).
#   bash make_env_vsmp_remote.sh
set -e
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
B=/tmp/zkavian-envs/vsmp
export UV_CACHE_DIR=/tmp/zkavian-uv-cache UV_PYTHON_INSTALL_DIR=$B UV_HTTP_TIMEOUT=900 UV_LINK_MODE=copy UV_PYTHON_INSTALL_BIN=0   # no link in ~/.local/bin
UV=$W/tools/uv/uv
if [ ! -x $UV ]; then
  mkdir -p $W/tools/uv && curl -LsSf https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz | tar xz -C $W/tools/uv --strip-components=1
fi
rm -rf $B && mkdir -p $B
$UV python install 3.10.12
PY=$(ls -d $B/cpython-3.10.12-*/bin/python3.10)
$UV pip install --python $PY --system --break-system-packages -r $W/VSMP_IMU/jobs/sockeye/requirements_vsmp.txt
$PY -c "import torch, transformers, pandas, omegaconf, einops, torchdiffeq, yaml; print('torch', torch.__version__, 'transformers', transformers.__version__)"
$PY -m compileall -q -j 8 $(dirname $(dirname $PY))/lib/python3.10/site-packages > /dev/null 2>&1 || true
mkdir -p $W/env
tar cf $W/env/vsmp_env.tar.tmp -C $B . && mv $W/env/vsmp_env.tar.tmp $W/env/vsmp_env.tar
ls -la $W/env/vsmp_env.tar
echo ENV_VSMP_DONE
