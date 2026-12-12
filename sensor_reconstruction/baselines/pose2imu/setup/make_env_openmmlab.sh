#!/usr/bin/env bash
# Phase 0, step 2: POSE2IMU's `openmmlab` environment (ViTPose + MotionBERT), upstream config_envs.sh section 1.
# Python 3.8 and the OpenMMLab versions are upstream's pins. Upstream leaves PyTorch unpinned; mmcv 2.1.0 has
# prebuilt wheels for PyTorch 2.1, so 2.1.2 (CUDA 12.1) is used. Everything goes to the data disk.
set -euo pipefail
STORAGE=/Data/zkavian/reconstruct_sensors_by_camera
export PATH=/opt/miniconda3/bin:$PATH
export CONDA_PKGS_DIRS=$STORAGE/conda-pkgs CONDA_ENVS_PATH=$STORAGE/envs PIP_CACHE_DIR=$STORAGE/pip-cache TMPDIR=$STORAGE/tmp
export MIM_CACHE_DIR=$STORAGE/mim-cache XDG_CACHE_HOME=$STORAGE/xdg-cache TORCH_HOME=$STORAGE/torch-home
ENV=$STORAGE/envs/openmmlab
P2I=$STORAGE/upstream/POSE2IMU-Framework
mkdir -p "$TMPDIR" "$CONDA_PKGS_DIRS"

[ -x $ENV/bin/python ] || conda create -y -q -p $ENV -c conda-forge --override-channels python=3.8 pip
PIP="$ENV/bin/python -m pip"
$PIP install --quiet -U pip "setuptools<70" wheel
$PIP install --quiet torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
$PIP install --quiet "numpy<1.25" openmim fsspec
$PIP install --quiet chumpy --no-build-isolation || true
MIM="$ENV/bin/python -m mim"
$MIM install -q "mmengine==0.10.5"
$MIM install -q "mmcv==2.1.0"
$MIM install -q "mmdet==3.2.0"
$MIM install -q "mmpose==1.3.2"
$MIM install -q "mmpretrain==1.2.0"
$PIP freeze > $STORAGE/envs/openmmlab.lock.txt

# The exact checkpoints upstream lists (RTMDet-m detector, ViTPose-B, MotionBERT), into pose_module/checkpoints.
cd $P2I
for spec in "mmdet rtmdet_m_8xb32-300e_coco" "mmpose td-hm_ViTPose-base-simple_8xb64-210e_coco-256x192" "mmpose motionbert_dstformer-ft-243frm_8xb32-120e_h36m"; do
  set -- $spec
  $MIM download $1 --config $2 --dest $P2I/pose_module/checkpoints
done
ls -la $P2I/pose_module/checkpoints
$ENV/bin/python - <<'EOF'
import torch, mmcv, mmdet, mmpose, mmengine
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mmcv', mmcv.__version__, 'mmdet', mmdet.__version__, 'mmpose', mmpose.__version__, 'mmengine', mmengine.__version__)
from mmpose.apis import MMPoseInferencer  # noqa: F401
print('MMPoseInferencer import ok')
EOF
echo "ENV openmmlab READY $(date -Is)"
