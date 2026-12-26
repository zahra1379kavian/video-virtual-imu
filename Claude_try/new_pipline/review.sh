#!/bin/bash
# From the pipeline directory. Pass only code/design files. No tool access or participant data.
set -euo pipefail
out=$1
shift
{ echo 'Review before execution for this exploratory virtual IMU research. Review each implementation for mathematical, scientific and logical mistakes wrt supplied protocol. Distinguish blocking errors from caveats. Concise actionable comments, max 350 words total. No tools.'; for src; do echo; echo "FILE $src"; cat "$src"; done; } | claude -p --tools "" --no-session-persistence --model sonnet --effort medium > "$out"
cat "$out"
