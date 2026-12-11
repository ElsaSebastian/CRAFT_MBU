# 5 runs in 3 parallel queues. E7 = E6 (pixel gate + IR jitter) with CRAFT v2 hub-and-spoke fusion instead of MFF.
cd /home/elsas/craft_mbu
( NAME=craft_e7_hub    EXTRA="--ir-jitter --fusion hub" bash jobs/train_any.sh > logs/train_e7.log 2>&1
  NAME=craft_e6_jitter_s3 EXTRA="--ir-jitter --seed 3" bash jobs/train_any.sh > logs/train_e6_s3.log 2>&1 ) &
sleep 150
( NAME=craft_e6_jitter_s2 EXTRA="--ir-jitter --seed 2" bash jobs/train_any.sh > logs/train_e6_s2.log 2>&1
  NAME=craft_e1_pixelgate_s3 EXTRA="--seed 3" bash jobs/train_any.sh > logs/train_e1_s3.log 2>&1 ) &
sleep 150
( NAME=craft_e1_pixelgate_s2 EXTRA="--seed 2" bash jobs/train_any.sh > logs/train_e1_s2.log 2>&1 ) &
wait
echo "$(date) QUEUE DONE"
