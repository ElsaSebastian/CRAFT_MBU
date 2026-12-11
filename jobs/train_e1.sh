#!/bin/bash
# CRAFT E1: MBUDet with the scalar MWC replaced by a pixel-wise reliability gate. Everything else = MBUDet† (lam_field 0.1).
# Same data (rebuilt MBU), same Stage 1 RGB backbone (frozen), 80 epochs, batch 16, img 320. Then test eval + size/attribute eval.
source /home/elsas/craft_mbu/jobs/common.sh; MIN_FREE_GB=${MIN_FREE_GB:-2.3} pick_gpu
NAME=${NAME:-craft_e1_pixelgate}
RGBW=$MB/runs/stage1/rgb/weights/best.pt
$PY train_craft.py --data data/mbu_paired.yaml --rgb-weights $RGBW --gate pixel \
  --epochs ${EPOCHS:-80} --batch-size 16 --imgsz 320 --lam-field 0.1 --lam-weight 1.0 \
  --workers $WORKERS --cache ram --project $CR/runs --name $NAME --exist-ok
W=$CR/runs/$NAME/weights/best.pt
$PY eval_mbudet.py --weights $W --task test --project $CR/runs/eval --name $NAME --workers $WORKERS --out $CR/runs/eval/$NAME.json
$PY eval_mbudet_attributes.py --weights $W --out $CR/runs/eval/${NAME}_attributes.json
echo "ALL DONE $NAME"
