#!/bin/bash
# Stage 2: MBUDet. The RGB backbone is loaded from Stage 1 best.pt and frozen (BN eval). Loss = L_yolo(IR) + 0.1*L_field + 1*L_weight.
# 80 epochs, batch 16, img 320, hyp.mbu.yaml. Needs about 2 GB of GPU memory (sanity: 0.96 GB reserved at batch 8). Override with LAM_FIELD=1 for the paper's default 1/1 run.
source /home/elsas/mbudet/jobs/common.sh; MIN_FREE_GB=${MIN_FREE_GB:-2.3} pick_gpu
RGBW=${RGBW:-$MB/runs/stage1/rgb/weights/best.pt}
[ -f "$RGBW" ] || { echo "missing Stage 1 weights $RGBW" >&2; exit 1; }
$PY train_mbudet.py --data data/mbu_paired.yaml --rgb-weights $RGBW \
  --epochs ${EPOCHS:-80} --batch-size 16 --imgsz 320 --lam-field ${LAM_FIELD:-0.1} --lam-weight ${LAM_WEIGHT:-1.0} \
  --workers $WORKERS --cache ram --project $MB/runs/stage2 --name ${NAME:-mbudet_lf${LAM_FIELD:-0.1}} --exist-ok
