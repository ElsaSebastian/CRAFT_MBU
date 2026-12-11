#!/bin/bash
# Stage 1: plain YOLOv5s v6.1 on SA-RGB (RGB resized straight to 640x512) with RGB labels.
# Paper: from scratch, 80 epochs, batch 16, img 320, official hyp with fliplr=0 (data/hyps/hyp.mbu.yaml).
# Needs about 1.5 GB of GPU memory at batch 16.
source /home/elsas/mbudet/jobs/common.sh; MIN_FREE_GB=${MIN_FREE_GB:-2} pick_gpu
$PY train.py --data data/mbu_rgb.yaml --cfg models/yolov5s.yaml --weights '' --hyp data/hyps/hyp.mbu.yaml \
  --epochs ${EPOCHS:-80} --batch-size 16 --imgsz 320 --workers $WORKERS --cache ram \
  --project $MB/runs/stage1 --name rgb --exist-ok
