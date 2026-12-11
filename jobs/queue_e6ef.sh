# Fix E6's AP75 loss, round 2 (E6c inner / E6d off-last did not help enough).
# E6e: Gaussian-feathered (soft) crossover, no rectangle edge. E6f: soft + clean IR in last 10 epochs. Seed 1.
cd /home/elsas/craft_mbu
NAME=craft_e6e_soft EXTRA="--ir-jitter --jitter-soft" bash jobs/train_any.sh > logs/train_e6e.log 2>&1 &
sleep 150
NAME=craft_e6f_soft_offlast EXTRA="--ir-jitter --jitter-soft --jitter-off-last 10" bash jobs/train_any.sh > logs/train_e6f.log 2>&1 &
wait
echo "$(date) QUEUE DONE"
