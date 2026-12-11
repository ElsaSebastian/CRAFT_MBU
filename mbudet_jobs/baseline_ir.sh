#!/bin/bash
# Optional reference: YOLOv5s IR only (paper: P 95.2 R 81.8 F1 87.9 AP50 86.4). Same settings as Stage 1.
source /home/elsas/mbudet/jobs/common.sh; MIN_FREE_GB=${MIN_FREE_GB:-2} pick_gpu
$PY train.py --data data/mbu_ir.yaml --cfg models/yolov5s.yaml --weights '' --hyp data/hyps/hyp.mbu.yaml \
  --epochs ${EPOCHS:-80} --batch-size 16 --imgsz 320 --workers $WORKERS --cache ram \
  --project $MB/runs/baseline --name ir --exist-ok
$PY eval_mbudet.py --yolo --data data/mbu_ir.yaml --weights $MB/runs/baseline/ir/weights/best.pt \
  --project $MB/runs/eval --name baseline_ir --out $MB/runs/eval/baseline_ir.json
