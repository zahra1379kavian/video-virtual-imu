#!/usr/bin/env bash
# Run from raw video with the same two local CUDA cards. The two shards have disjoint IDs.
set -eo pipefail
source "$(dirname "$0")/env.sh"
"$AP" provenance.py
"$AP" stage.py > logs/stage.log
"$AP" reference.py > logs/ref.log
bash gpu.sh 0 2 > logs/shard0.log 2>&1 &
a=$!
bash gpu.sh 1 2 > logs/shard1.log 2>&1 &
b=$!
fail=0
wait "$a" || fail=1
wait "$b" || fail=1
if ((fail)); then echo 'GPU stage incomplete. Check logs/shard*.log.' >&2; exit 1; fi
bash finish.sh
