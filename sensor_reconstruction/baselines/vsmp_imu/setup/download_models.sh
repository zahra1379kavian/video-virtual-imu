#!/usr/bin/env bash
# Phase 0, step 1: download the pinned model revisions to the data disk.
# Nothing is written to /home (it is full). The Hugging Face token is read from the user's
# existing login file; it is never copied or printed.
set -euo pipefail
STORAGE=/Data/zkavian/reconstruct_sensors_by_camera
export HF_HOME=$STORAGE/hf_home
export HF_TOKEN_PATH=$HOME/.cache/huggingface/token
export HF_HUB_DISABLE_TELEMETRY=1
HF=$STORAGE/envs/gvhmr/bin/hf

get() {  # repo revision [extra hf-download args]
  local repo=$1 rev=$2; shift 2
  echo "== $(date -Is) $repo @ $rev"
  "$HF" download "$repo" --revision "$rev" "$@" >/dev/null
  echo "   done $(date -Is)"
}

get Qwen/Qwen3-VL-8B-Instruct                          0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
get tencent/HY-Motion-1.0                              620dd559f8d964aac2f82f1204fe6a35ad8ad14d --exclude "assets/*"
get Qwen/Qwen3-8B                                      b968826d9c46dd6066d109eabc6255188de91218
get openai/clip-vit-large-patch14                      32bd64288804d66eefd0ccbe215aa642df71cc41 --exclude "*.h5" --exclude "*.msgpack" --exclude "pytorch_model.bin"
get nvidia/Kimodo-SMPLX-RP-v1                          1419ba56b734c48bbafb41fefa84088ca94583b5
get meta-llama/Meta-Llama-3-8B-Instruct                8afb486c1db24fe5011ec46dfbe5b5dccdb575c2 --exclude "original/*"
get McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp   31474e395ada192e8ed1586db6be79fb3b70c9c0
get McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised baa8ebf04a1c2500e61288e7dad65e8ae42601a7
echo "ALL DOWNLOADS DONE $(date -Is)"
du -sh $HF_HOME/hub/models--* 2>/dev/null
