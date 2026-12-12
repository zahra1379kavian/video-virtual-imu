#!/usr/bin/env bash
# Remove the copies of participant video from Sockeye scratch when the run is finished: the clip videos that were
# pushed for the description steps and the 5 s window videos that the sentence step wrote next to its results.
# Models, environments, code and the non-video results stay (remove the whole folder to free the space).
#   usage: cleanup_video.sh          (asks Sockeye what is there, removes it, lists what is left)
W=/scratch/st-mmckeown-1/zkavian/vsmp_imu
R=$W/storage/outputs/routes_20261110
ssh -o BatchMode=yes -o ConnectTimeout=20 sockeye "
  echo 'video files before:' \$(find $R -name '*.mp4' 2>/dev/null | wc -l)
  rm -rf $R/inputs
  find $R -name '*.mp4' -delete 2>/dev/null
  echo 'video files after:' \$(find $R -name '*.mp4' 2>/dev/null | wc -l)
  squeue -h -u \$USER | wc -l | sed 's/^/jobs still in the queue: /'"
