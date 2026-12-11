#!/bin/bash
# Re-run dvs_mbudetu (crashed at epoch 1 with a CUDA allocator/NVML error on the shared MIG slice) once a slice has 4 GB free.
cd /home/elsas/craft_mbu
PY=/home/elsas/mbudet/env/bin/python
while true; do
  for u in $(nvidia-smi -L | grep -o 'MIG-[0-9a-f-]*'); do
    f=$(CUDA_VISIBLE_DEVICES=$u $PY -c "import torch;print(int(torch.cuda.mem_get_info()[0]/2**20))" 2>/dev/null || echo 0)
    if [ "$f" -ge 4096 ]; then echo "$(date +%H:%M) $u has ${f} MiB free, starting"; break 2; fi
  done
  echo "$(date +%H:%M) waiting for 4 GB on a MIG slice"; sleep 300
done
mv runs/dvs_mbudetu runs/dvs_mbudetu_crashed_ep1 2>/dev/null
NAME=dvs_mbudetu DATA=dvs_paired EXTRA="--fusion mff --gate scalar" bash jobs/train_u_dv.sh > logs/dvs_mbudetu.log 2>&1
echo "RETRY DONE"
