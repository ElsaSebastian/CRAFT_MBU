#!/bin/bash
# Seeds 2 and 3 for MBUDet-U (scalar gate) and CRAFT-U E6 (pixel gate + IR jitter), MBU, 80 epochs.
# Each run waits for a MIG slice with 2 GB free (train_u.sh); runs are started 15 min apart so two never grab the same free memory.
cd /home/elsas/craft_mbu
start() { NAME=$1 EXTRA="$2" nohup bash jobs/train_u.sh > logs/train_$1.log 2>&1 & echo "$(date +%H:%M) queued $1"; }
for s in 2 3; do
  start mbudetu_scalar_s$s "--gate scalar --seed $s"
  until grep -q "CRAFT-U fusion" logs/train_mbudetu_scalar_s$s.log 2>/dev/null; do sleep 60; done; sleep 600
  start craftu_e6_s$s "--ir-jitter --seed $s"
  until grep -q "CRAFT-U fusion" logs/train_craftu_e6_s$s.log 2>/dev/null; do sleep 60; done; sleep 600
done
wait
echo "SEEDS QUEUE DONE"
