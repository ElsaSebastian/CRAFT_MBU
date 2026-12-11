# Sourced by the job scripts. There is no SLURM/PBS on this host (Docker container, one H100 split into 3 MIG 2g.20gb
# slices shared with other users), so jobs run as plain bash under nohup or tmux, and the GPU is picked here.
set -euo pipefail
export MB=/home/elsas/mbudet   # data, env and Stage 1 weights
export CR=/home/elsas/craft_mbu
export PY=$MB/env/bin/python
export WANDB_MODE=disabled
# /dev/shm in this container is only 192 MB: 8 dataloader workers overflow it (Bus error / "Pin memory thread exited").
export WORKERS=${WORKERS:-2}
cd $CR/yolov5
pick_gpu() {   # choose the MIG slice with the most free memory; need ${MIN_FREE_GB:-4} GB
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then echo "using preset CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; return; fi
  local best="" bestfree=0
  for u in $(nvidia-smi -L | grep -o 'MIG-[0-9a-f-]*'); do
    f=$(CUDA_VISIBLE_DEVICES=$u $PY -c "import torch;print(int(torch.cuda.mem_get_info()[0]/2**20))" 2>/dev/null || echo 0)
    echo "  $u free ${f} MiB"
    if [ "$f" -gt "$bestfree" ]; then best=$u; bestfree=$f; fi
  done
  need=$(awk -v g=${MIN_FREE_GB:-4} "BEGIN{print int(g*1024)}")
  if [ "$bestfree" -lt "$need" ]; then
    echo "ERROR: no MIG slice has ${MIN_FREE_GB:-4} GB free (best ${bestfree} MiB). Set MIN_FREE_GB lower or wait." >&2; exit 2
  fi
  export CUDA_VISIBLE_DEVICES=$best; echo "picked $best (${bestfree} MiB free)"
}
