#!/bin/bash
# CRAFT E2 = E1 (pixel gate) + P2 level: fourth fusion block at backbone layer 2 (stride 4, 80x80 at 320 px),
# P2 path in the neck and a fourth Detect output (models/yolov5s-p2.yaml). Everything else = E1.
source /home/elsas/craft_mbu/jobs/common.sh; MIN_FREE_GB=${MIN_FREE_GB:-2.4} pick_gpu
NAME=${NAME:-craft_e2_p2}
RGBW=$MB/runs/stage1/rgb/weights/best.pt
$PY train_craft.py --data data/mbu_paired.yaml --cfg models/yolov5s-p2.yaml --p2 --rgb-weights $RGBW --gate pixel \
  --epochs ${EPOCHS:-80} --batch-size 16 --imgsz 320 --lam-field 0.1 --lam-weight 1.0 \
  --workers $WORKERS --cache ram --project $CR/runs --name $NAME --exist-ok
W=$CR/runs/$NAME/weights/best.pt
$PY eval_mbudet.py --weights $W --task test --project $CR/runs/eval --name $NAME --workers $WORKERS --out $CR/runs/eval/$NAME.json
$PY eval_mbudet_attributes.py --weights $W --out $CR/runs/eval/${NAME}_attributes.json
echo "ALL DONE $NAME"
