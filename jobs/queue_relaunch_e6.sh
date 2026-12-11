cd /home/elsas/craft_mbu
start() {
  while true; do
    NAME=$1 EXTRA="$2" MIN_FREE_GB=2 bash jobs/train_u.sh > logs/train_$1.log 2>&1 &
    PID=$!
    until tr '\r' '\n' < logs/train_$1.log 2>/dev/null | grep -aq " 1/79\|Traceback\|Killed\|ERROR: no MIG"; do sleep 60; done
    if grep -aq "ERROR: no MIG" logs/train_$1.log; then echo "$(date +%H:%M) $1 no slice, retry"; wait $PID; sleep 300; continue; fi
    echo "$(date +%H:%M) $1 past epoch 0 (or failed)"; break
  done
  sleep 120
}
start craftu_e6_s2 "--ir-jitter --seed 2"
start craftu_e6_s3 "--ir-jitter --seed 3"
wait
echo "E6 RELAUNCH QUEUE DONE"
