# Oracle upper-bound tests on top of E1 (pixel gate, seed 1, no jitter), trained AND tested with the oracle.
# align: TA flow = true per-drone offset; gate: alpha on IR boxes = true Gate Label. Compare with E1 (seed 1).
cd /home/elsas/craft_mbu
for O in align gate; do
  ( NAME=craft_oracle_$O EXTRA="--oracle $O" MIN_FREE_GB=1.9 bash jobs/train_any.sh > logs/train_oracle_$O.log 2>&1
    source jobs/common.sh; set +eu; MIN_FREE_GB=1.2 pick_gpu
    $PY eval_oracle.py --weights $CR/runs/craft_oracle_$O/weights/best.pt --oracle $O \
        --out $CR/runs/eval/craft_oracle_${O}_withoracle.json >> $CR/logs/train_oracle_$O.log 2>&1
    echo "ORACLE DONE $O" >> $CR/logs/train_oracle_$O.log ) &
  sleep 200
done
wait
echo "$(date) QUEUE DONE"
