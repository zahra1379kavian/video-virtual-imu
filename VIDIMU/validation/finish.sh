#!/usr/bin/env bash
# Resume here after the GPU stages have finished.
set -eo pipefail
source "$(dirname "$0")/env.sh"
CUDA_VISIBLE_DEVICES="" "$GP" -u simulate.py > logs/simulation.log
"$AP" movement.py > logs/virtual_only.log
"$AP" evaluate.py
"$AP" summarize.py
"$AP" figures.py
"$AP" verify.py
