# Stage 1 for DroneVehicle: YOLOv5s v6.1 on RGB with RGB labels (COCO init; 30 epochs at 640 to fit the time budget).
source /home/elsas/craft_mbu/jobs/common.sh
until (MIN_FREE_GB=${MIN_FREE_GB:-3} pick_gpu >/dev/null 2>&1); do echo "$(date +%H:%M) waiting for a free MIG slice"; sleep 300; done
MIN_FREE_GB=${MIN_FREE_GB:-3} pick_gpu
$PY train.py --data data/dv_rgb.yaml --cfg models/yolov5s.yaml --weights yolov5s.pt --hyp data/hyps/hyp.mbu.yaml \
  --epochs ${EPOCHS:-30} --batch-size 16 --imgsz 640 --workers $WORKERS \
  --project $CR/runs/dv_stage1 --name rgb --exist-ok
echo "ALL DONE dv_stage1"
