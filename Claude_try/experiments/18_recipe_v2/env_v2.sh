# Settings of the second round (source after Claude_try/env.sh):
#   dataset_v4   standing clips rebuilt from 30 Hz full-resolution tracks; worn targets advanced by the recording's clock offset
#   SYNC         every score delays the estimate by that offset (lib/sync.py); the same value for every method
#   STAGES=v4    spectral stages on an odd-reflected extension of the clip
export CLAUDE_TRY_DATASET=dataset_v4 CLAUDE_TRY_SYNC=1 CLAUDE_TRY_STAGES=v4
