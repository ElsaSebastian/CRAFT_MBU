#!/bin/bash
# CRAFT E0: geometric pre-alignment (GA) instead of SA. One change vs MBUDet†: the RGB input.
# 1) Stage 1 YOLOv5s on GA-RGB (same settings as MBUDet Stage 1), 2) Stage 2 = MBUDet† (scalar MWC, lam_field 0.1)
# on IR + GA-RGB with that Stage 1 backbone, 3) test + size/attribute eval.
source /home/elsas/craft_mbu/jobs/common.sh
NAME=${NAME:-craft_e0_ga}
if [ ! -f $CR/runs/stage1/rgb_ga/weights/best.pt ]; then
  MIN_FREE_GB=${MIN_FREE_GB:-2} pick_gpu
  ( cd $MB/yolov5 && $PY train.py --data data/mbu_rgb_ga.yaml --cfg models/yolov5s.yaml --weights '' --hyp data/hyps/hyp.mbu.yaml \
    --epochs ${EPOCHS:-80} --batch-size 16 --imgsz 320 --workers $WORKERS --cache ram \
    --project $CR/runs/stage1 --name rgb_ga --exist-ok )
  unset CUDA_VISIBLE_DEVICES
fi
echo "STAGE1 DONE"
until (MIN_FREE_GB=${MIN_FREE_GB:-2.3} pick_gpu >/dev/null 2>&1); do echo "$(date +%H:%M) waiting for a free MIG slice"; sleep 300; done
MIN_FREE_GB=${MIN_FREE_GB:-2.3} pick_gpu
$PY train_craft.py --data data/mbu_paired_ga.yaml --rgb-weights $CR/runs/stage1/rgb_ga/weights/best.pt --gate scalar \
  --epochs ${EPOCHS:-80} --batch-size 16 --imgsz 320 --lam-field 0.1 --lam-weight 1.0 \
  --workers $WORKERS --cache ram --project $CR/runs --name $NAME --exist-ok
W=$CR/runs/$NAME/weights/best.pt
$PY eval_mbudet.py --weights $W --data data/mbu_paired_ga.yaml --task test --project $CR/runs/eval --name $NAME --workers $WORKERS --out $CR/runs/eval/$NAME.json
$PY eval_mbudet_attributes.py --weights $W --data data/mbu_paired_ga.yaml --out $CR/runs/eval/${NAME}_attributes.json
echo "ALL DONE $NAME"
