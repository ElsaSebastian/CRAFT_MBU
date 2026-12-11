# One newer-YOLO baseline. Usage: M=yolo11s MOD=ir bash jobs/yolonew_one.sh
source /home/elsas/craft_mbu/jobs/common.sh
until (MIN_FREE_GB=${MIN_FREE_GB:-3} pick_gpu >/dev/null 2>&1); do echo "$(date +%H:%M) waiting for a free MIG slice"; sleep 300; done
MIN_FREE_GB=${MIN_FREE_GB:-3} pick_gpu
cd $CR/yolonew
PYTHONPATH=/home/elsas/yolonew_pkgs YOLO_CONFIG_DIR=$CR/yolonew/cfg $PY train_predict.py --model $M --modality $MOD --epochs ${EPOCHS:-80}
$PY score_yolonew.py ${M}_${MOD}_s1
echo "ALL DONE ${M}_${MOD}"
