# MBUDet re-implementation + CRAFT — misaligned RGB-IR drone detection

1. **MBUDet re-implementation** (Ye et al., Information Fusion 2026; official code not released): MBU dataset rebuilt
   from Anti-UAV300, dual-backbone YOLOv5s with TMM (TA, MWC, MFF) and offset-label generation. Spec and every
   assumption: `docs/MBUDet_reproduction.md`.
2. **CRAFT**, built on top of MBUDet, up to the final model (CRAFT-U E6: YOLOv5s dual backbone + YOLOv8 head,
   pixel gate + IR jitter).

No datasets, weights or run outputs are included.

## Layout
- `dataset/` — dataset building: `build_mbu.py` (MBU from Anti-UAV300: frames, watermark inpainting, YOLO labels;
  `masks/` = the watermark masks used), `make_rgb_sa.py` / `make_rgb_ga.py` (RGB resized to IR size / aligned
  variants), `dv_convert.py`, `dv_shift.py` (DroneVehicle conversion and shifted version).
- `mbudet_jobs/` — launch scripts for the MBUDet reproduction (IR baseline, Stage 1 RGB, Stage 2 MBUDet, test eval).
- `docs/MBUDet_reproduction.md` — MBUDet reproduction spec.
- `craft_modules.py`, `mbudet_modules.py` — CRAFT block (TA offset warp, pixel gate, MFF) and MBUDet label/loss code.
- `yolov5/` — YOLOv5 v6.1 (AGPL-3.0, Ultralytics) with the MBUDet/CRAFT additions:
  - `models/mbudet.py`, `models/craft.py`, `models/craft_u.py` — models
  - `paired_datasets.py` — paired RGB-IR loader (same mosaic/affine for both)
  - `train_mbudet.py`, `train_craft.py`, `train_craft_u.py` — training
  - `eval_mbudet_attributes.py`, `eval_craft_u.py`, `eval_oracle.py` — evaluation (size + attribute splits, TC-HARD)
  - `bench_models.py` — params / GFLOPs / FPS
  - `check_*.py`, `diag_*.py`, `rgb_rescue*.py` — analysis scripts
- `jobs/` — the exact shell scripts used to launch each CRAFT experiment (E0–E7, CRAFT-U seeds, DroneVehicle).

## Environment
Python 3.8, PyTorch, plus `ultralytics` (8.x) on `PYTHONPATH` for CRAFT-U. Paths in `jobs/common.sh` and the data
yamls point to the original server (`/home/elsas/...`); change them on a new machine.

## Final model (example)
    cd yolov5
    PYTHONPATH=<ultralytics_pkgs> python train_craft_u.py --gate pixel --fusion mff --ir-jitter --epochs 80 --name craftu_e6
    python eval_craft_u.py --weights ../runs/craftu_e6/weights/best.pt --out ../runs/eval/craftu_e6.json
