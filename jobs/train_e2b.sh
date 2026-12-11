#!/bin/bash
# CRAFT E2b = E1 (pixel gate) + P2 DETECTION level only: neck P2 path + fourth Detect output (models/yolov5s-p2.yaml),
# but fusion stays at P3-P5 as in E1 (E2 also fused at P2 and got worse). Everything else = E1.
source /home/elsas/craft_mbu/jobs/common.sh
until (MIN_FREE_GB=${MIN_FREE_GB:-2.4} pick_gpu >/dev/null 2>&1); do echo "$(date +%H:%M) waiting for a free MIG slice"; sleep 300; done
MIN_FREE_GB=${MIN_FREE_GB:-2.4} pick_gpu
NAME=${NAME:-craft_e2b_p2head}
RGBW=$MB/runs/stage1/rgb/weights/best.pt
$PY train_craft.py --data data/mbu_paired.yaml --cfg models/yolov5s-p2.yaml --p2 --p2-head-only --rgb-weights $RGBW --gate pixel \
  --epochs ${EPOCHS:-80} --batch-size 16 --imgsz 320 --lam-field 0.1 --lam-weight 1.0 \
  --workers $WORKERS --cache ram --project $CR/runs --name $NAME --exist-ok
W=$CR/runs/$NAME/weights/best.pt
$PY eval_mbudet.py --weights $W --task test --project $CR/runs/eval --name $NAME --workers $WORKERS --out $CR/runs/eval/$NAME.json
$PY eval_mbudet_attributes.py --weights $W --out $CR/runs/eval/${NAME}_attributes.json
echo "ALL DONE $NAME"
