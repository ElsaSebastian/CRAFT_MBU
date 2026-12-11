# Fix E6's AP75 loss. E6c: crossover only on the central 60% of the drone box (edges stay sharp).
# E6d: E6 unchanged but no IR jitter in the last 10 epochs. Both seed 1, compare with E6 (seed 1) and E1.
cd /home/elsas/craft_mbu
NAME=craft_e6c_inner EXTRA="--ir-jitter --jitter-inner 0.6" bash jobs/train_any.sh > logs/train_e6c.log 2>&1 &
sleep 150
NAME=craft_e6d_offlast EXTRA="--ir-jitter --jitter-off-last 10" bash jobs/train_any.sh > logs/train_e6d.log 2>&1 &
wait
echo "$(date) QUEUE DONE"
