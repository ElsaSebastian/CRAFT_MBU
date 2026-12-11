#!/bin/bash
# Full pipeline: Stage 1 -> Stage 2 -> test eval. Launch detached:
#   nohup bash /home/elsas/mbudet/jobs/run_all.sh > /home/elsas/mbudet/logs/run_all.log 2>&1 &
set -euo pipefail
J=/home/elsas/mbudet/jobs
bash $J/stage1_rgb.sh
bash $J/stage2_mbudet.sh
bash $J/eval_test.sh
