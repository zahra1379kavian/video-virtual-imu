#!/usr/bin/env bash
# Phase 0, step 2: environment for Method A's motion generator (HY-Motion 1.0).
# Upstream pins are kept (requirements.txt at commit 4e426f5). Left out on purpose:
#   fbxsdkpy  - FBX export only, and it comes from an extra package index
#   openai/bitsandbytes prompter use - the LLM prompt rewrite is switched off (PLAN.md A7);
#   `openai` and `requests` stay installed because upstream imports them at module level.
# Everything is written to the data disk; /home is full.
set -euo pipefail
STORAGE=/Data/zkavian/reconstruct_sensors_by_camera
ENV=$STORAGE/envs/vsmp
export PIP_CACHE_DIR=$STORAGE/pip-cache TMPDIR=$STORAGE/tmp
mkdir -p "$TMPDIR"
[ -x $ENV/bin/python ] || /usr/bin/python3.10 -m venv $ENV
$ENV/bin/pip install --quiet --upgrade pip wheel
$ENV/bin/pip install --quiet \
  torch==2.5.1 torchvision==0.20.1 torchdiffeq==0.2.5 accelerate==0.30.1 diffusers==0.26.3 \
  transformers==4.53.3 einops==0.8.1 safetensors==0.5.3 "numpy>=1.24.0,<2.0" "scipy>=1.10.0" \
  transforms3d==0.4.2 PyYAML==6.0 omegaconf==2.3.0 click==8.1.3 requests==2.32.4 openai==1.78.1 \
  huggingface_hub==0.30.0 pandas h5py matplotlib scikit-learn
$ENV/bin/pip freeze > $STORAGE/envs/vsmp.lock.txt
$ENV/bin/python - <<'EOF'
import torch, transformers
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(),
      'devices', torch.cuda.device_count(), 'transformers', transformers.__version__)
EOF
echo "ENV vsmp READY $(date -Is)"
