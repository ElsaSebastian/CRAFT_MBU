# Relaunch the two runs that crashed at 10:33 when three queued jobs picked the same MIG slice at once
# (mbudetu_scalar_s3 killed in epoch 2, spot_a3_s1 NVML allocator error in epoch 0).
# One at a time: start a run only when a slice has >= 2.5 GB free, and start the next only after the previous one has
# finished epoch 0 (its memory is then allocated, so the next free-memory check is honest).
cd /home/elsas/craft_mbu
start() {
  NAME=$1 EXTRA="$2" MIN_FREE_GB=2.5 nohup bash jobs/train_u.sh > logs/train_$1.log 2>&1 &
  echo "$(date +%H:%M) queued $1"
  until tr '\r' '\n' < logs/train_$1.log 2>/dev/null | grep -aq " 1/79\|Traceback\|Killed"; do sleep 60; done
  echo "$(date +%H:%M) $1 past epoch 0 (or failed)"; sleep 120
}
start mbudetu_scalar_s3 "--gate scalar --seed 3"
start spot_a3_s1 "--spot --ir-jitter --seed 1"
wait
echo "RELAUNCH QUEUE DONE"
