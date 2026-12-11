# Generic CRAFT run on top of E1 (pixel gate, SA). Usage: NAME=... EXTRA="..." bash jobs/train_any.sh
source /home/elsas/craft_mbu/jobs/common.sh
until (MIN_FREE_GB=${MIN_FREE_GB:-1.9} pick_gpu >/dev/null 2>&1); do echo "$(date +%H:%M) waiting for a free MIG slice"; sleep 300; done
MIN_FREE_GB=${MIN_FREE_GB:-1.9} pick_gpu
RGBW=$MB/runs/stage1/rgb/weights/best.pt
$PY train_craft.py --data data/mbu_paired.yaml ${EXTRA:-} --rgb-weights $RGBW --gate pixel \
  --epochs ${EPOCHS:-80} --batch-size 16 --imgsz 320 --lam-field 0.1 --lam-weight 1.0 \
  --workers $WORKERS --cache ram --project $CR/runs --name $NAME --exist-ok
W=$CR/runs/$NAME/weights/best.pt
$PY eval_mbudet.py --weights $W --task test --project $CR/runs/eval --name $NAME --workers $WORKERS --out $CR/runs/eval/$NAME.json
$PY eval_mbudet_attributes.py --weights $W --out $CR/runs/eval/${NAME}_attributes.json
echo "ALL DONE $NAME"
