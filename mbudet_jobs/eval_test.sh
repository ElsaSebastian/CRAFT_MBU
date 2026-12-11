#!/bin/bash
# Evaluate on the IR test split (IR labels, img 320): P, R, F1, AP50. Paper MBUDet: 97.3 / 87.0 / 91.8 / 90.1.
source /home/elsas/mbudet/jobs/common.sh; MIN_FREE_GB=${MIN_FREE_GB:-2} pick_gpu
NAME=${NAME:-mbudet_lf${LAM_FIELD:-0.1}}
W=${W:-$MB/runs/stage2/$NAME/weights/best.pt}
mkdir -p $MB/runs/eval
$PY eval_mbudet.py --weights $W --task test --project $MB/runs/eval --name $NAME --workers $WORKERS --out $MB/runs/eval/$NAME.json
