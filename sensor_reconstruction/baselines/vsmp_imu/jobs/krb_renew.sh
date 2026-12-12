#!/usr/bin/env bash
# Keeps the existing Kerberos ticket valid (kinit -R, no password) so that /mnt/TeamShare stays mounted during
# long runs. Works only inside the ticket's renewable lifetime. Stop with:  tmux kill-session -t krb_renew
while true; do
  kinit -R && echo "$(date -Is) renewed: $(klist | sed -n 5p)" || echo "$(date -Is) renewal failed"
  ls /mnt/TeamShare/Data_Masterfile > /dev/null 2>&1 && echo "$(date -Is) share ok" || echo "$(date -Is) share NOT reachable"
  sleep 14400
done
