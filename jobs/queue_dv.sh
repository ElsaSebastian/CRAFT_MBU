# After DV prep: Stage 1 RGB and the IR-only DV run in parallel, then MBUDet-U and CRAFT-U on DV-Shift.
cd /home/elsas/craft_mbu
until grep -q "PREP DONE" /home/elsas/datasets/DroneVehicle/prep_train.log; do sleep 120; done
nohup bash jobs/dv_stage1.sh > logs/dv_stage1.log 2>&1 &
sleep 300
NAME=dv_craftu_ironly DATA=dvs_paired EXTRA="--fusion none" bash jobs/train_u_dv.sh > logs/dv_craftu_ironly.log 2>&1 &
wait %1 2>/dev/null; until grep -q "ALL DONE dv_stage1" logs/dv_stage1.log; do sleep 300; done
NAME=dvs_mbudetu DATA=dvs_paired EXTRA="--fusion mff --gate scalar" bash jobs/train_u_dv.sh > logs/dvs_mbudetu.log 2>&1 &
sleep 300
NAME=dvs_craftu_e1 DATA=dvs_paired EXTRA="--fusion mff" bash jobs/train_u_dv.sh > logs/dvs_craftu_e1.log 2>&1 &
wait
echo "QUEUE DONE"
