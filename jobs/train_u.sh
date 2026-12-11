# CRAFT-U run (Ultralytics recipe). Usage: NAME=... EXTRA="..." bash jobs/train_u.sh
source /home/elsas/craft_mbu/jobs/common.sh
until (MIN_FREE_GB=${MIN_FREE_GB:-2} pick_gpu >/dev/null 2>&1); do echo "$(date +%H:%M) waiting for a free MIG slice"; sleep 300; done
MIN_FREE_GB=${MIN_FREE_GB:-2} pick_gpu
export YOLO_CONFIG_DIR=$CR/yolonew/cfg PYTHONPATH=/home/elsas/yolonew_pkgs
$PY train_craft_u.py ${EXTRA:-} --epochs ${EPOCHS:-80} --workers $WORKERS --project $CR/runs --name $NAME --exist-ok
$PY eval_craft_u.py --weights $CR/runs/$NAME/weights/best.pt --out $CR/runs/eval/$NAME.json
echo "ALL DONE $NAME"
