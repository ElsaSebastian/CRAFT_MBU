# CRAFT-U on DroneVehicle. Usage: NAME=... DATA=dvs_paired EXTRA="..." bash jobs/train_u_dv.sh
source /home/elsas/craft_mbu/jobs/common.sh
until (MIN_FREE_GB=${MIN_FREE_GB:-3.5} pick_gpu >/dev/null 2>&1); do echo "$(date +%H:%M) waiting for a free MIG slice"; sleep 300; done
MIN_FREE_GB=${MIN_FREE_GB:-3.5} pick_gpu
export YOLO_CONFIG_DIR=$CR/yolonew/cfg PYTHONPATH=/home/elsas/yolonew_pkgs
$PY train_craft_u.py --data data/${DATA}.yaml ${EXTRA:-} --imgsz 640 --batch-size 8 --epochs ${EPOCHS:-30} \
  --close-mosaic 5 --cache none --rgb-weights $CR/runs/dv_stage1/rgb/weights/best.pt \
  --workers $WORKERS --project $CR/runs --name $NAME --exist-ok
$PY eval_craft_u.py --data data/${DATA}.yaml --imgsz 640 --batch-size 16 \
  --weights $CR/runs/$NAME/weights/best.pt --out $CR/runs/eval/$NAME.json
echo "ALL DONE $NAME"
