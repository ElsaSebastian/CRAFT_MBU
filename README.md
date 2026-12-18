# MBUDet re-implementation + CRAFT — misaligned RGB-IR drone detection

This repository holds two pieces of work on the **MBU** dataset (RGB + thermal-IR drone videos where the two cameras
are not aligned):

1. **MBUDet re-implementation.** MBUDet (Ye et al., *Information Fusion* 127, 2026, doi:10.1016/j.inffus.2025.103756)
   has no released code, so it is re-implemented here from the paper: the MBU dataset rebuilt from Anti-UAV300, the
   dual-backbone YOLOv5s with the TMM module (TA, MWC, MFF) and the offset-label generation. Every detail the paper
   does not state, and the choice made for it, is listed in [`docs/MBUDet_reproduction.md`](docs/MBUDet_reproduction.md).
2. **CRAFT**, built on top of MBUDet, up to the final model **CRAFT-U E6** (YOLOv5s dual backbone + YOLOv8 head,
   pixel gate + IR jitter).

No datasets, weights or run outputs are included.

## Main result (MBU test set, 3 seeds, mean ± std)

Both models use the same YOLOv5s dual backbone and YOLOv8 head (the "-U" recipe), 320 px input, 80 epochs.

| Model | AP50 | AP75 | AP50:95 | Small AP50 | TC-HARD AP50 | Params | GFLOPs |
|---|---|---|---|---|---|---|---|
| MBUDet-U | 91.3 ± 0.3 | 40.7 ± 0.9 | 47.2 ± 0.4 | 83.7 ± 0.3 | 67.6 ± 0.3 | 14.21 M | 9.20 |
| **CRAFT-U E6** | **91.5 ± 0.1** | **42.4 ± 1.2** | **47.6 ± 0.2** | **84.0 ± 0.6** | **69.9 ± 0.4** | 14.18 M | 9.16 |

The clear gain is on TC-HARD (hard thermal-crossover sequences, +2.3). The E6 gain comes from the pixel gate and IR
jitter together; their separate effects have not been measured yet. Params and GFLOPs: batch 1, 320×320,
GFLOPs = 2 × thop MACs (`yolov5/bench_models.py`).

## Second detector: Faster R-CNN (MBU test set, 3 seeds, mean ± std)

torchvision Faster R-CNN R50-FPN v2 (COCO init), 320 px input, 80 epochs, batch 8, lr 0.01, same scoring as above.
CRAFT uses the same fusion block at ResNet stages 2–4 (before the FPN), with the auxiliary losses scaled down 10×
(`--lam-field 0.01 --lam-weight 0.1`, chosen on the validation set), because the Faster R-CNN detection loss is much
smaller than the YOLO loss.

| Model | AP50 | AP75 | AP50:95 | Small AP50 | TC-HARD AP50 | Params | GFLOPs | FPS |
|---|---|---|---|---|---|---|---|---|
| IR only | 92.3 ± 0.3 | **42.6 ± 0.6** | **48.5 ± 0.4** | **82.3 ± 1.4** | 69.2 ± 1.0 | 43.26 M | 295.7 | 39.6 |
| IR only + IR jitter | 92.0 ± 0.2 | 38.7 ± 0.8 | 46.6 ± 0.2 | 81.2 ± 0.4 | 71.8 ± 0.0 | 43.26 M | 295.7 | 39.6 |
| CRAFT | 92.3 ± 0.3 | 40.1 ± 0.4 | 47.2 ± 0.2 | 79.9 ± 0.6 | **71.9 ± 0.4** | 78.32 M | 313.5 | 30.4 |

On Faster R-CNN the TC-HARD gain comes from IR jitter, not from the fusion: IR jitter alone gives the same TC-HARD as
CRAFT (71.8 vs 71.9). Compared at the same augmentation (vs IR only + IR jitter), CRAFT fusion improves AP50:95
(+0.6) and AP75 (+1.4) but lowers small-drone AP50 (−1.2). Plain IR only (no jitter) has the best box accuracy.
The IR-only runs (no jitter) were trained on a different GPU from the other two rows. Params/GFLOPs/FPS: batch 1,
320×320, FP32, GFLOPs from `torch.utils.flop_counter` (`yolov5/bench_frcnn.py`; 9.07 vs 9.16 thop for CRAFT-U E6).

## Repository layout

```
dataset/            build the datasets
  build_mbu.py        MBU from Anti-UAV300: every 40th frame, watermark inpainting, YOLO labels
  masks/              the watermark masks used (IR and RGB)
  make_rgb_sa.py      RGB resized straight to IR size (MBUDet "SA")
  make_rgb_ga.py      globally pre-aligned RGB (experiment E0)
  dv_convert.py       DroneVehicle -> paired YOLO format;  dv_shift.py: shifted DroneVehicle
mbudet_modules.py   MBUDet TMM parts, offset labels (Eq. 3-11), field and weight losses
craft_modules.py    CRAFT block: TA offset warp, pixel gate, MFF, IR jitter, gate loss
yolov5/             YOLOv5 v6.1 (Ultralytics, AGPL-3.0) with the additions below
  paired_datasets.py    paired RGB-IR loader (same mosaic / affine for both modalities)
  models/mbudet.py      MBUDet model          train_mbudet.py   MBUDet Stage 2 training
  models/craft.py       CRAFT (YOLOv5 head)   train_craft.py    CRAFT training
  models/craft_u.py     CRAFT-U (YOLOv8 head) train_craft_u.py  CRAFT-U training (final model)
  eval_mbudet_attributes.py, eval_craft_u.py   test AP by size and by attribute (incl. TC-HARD)
  eval_oracle.py, diag_offset_e6.py, check_*.py, rgb_rescue*.py   analysis scripts
  bench_models.py       params / GFLOPs / FPS
  train_frcnn.py        Faster R-CNN R50-FPN v2 single-modality baseline (torchvision), same scoring
  train_frcnn_craft.py  CRAFT on Faster R-CNN (fusion before the FPN)
  train_rtdetr_craft.py RT-DETR-l: Stage 1 RGB, IR-only and CRAFT (fusion on the HGNetv2 outputs), same scoring
  data/mbu_*.yaml       dataset configs
mbudet_jobs/        launch scripts for the MBUDet reproduction (IR baseline, Stage 1, Stage 2, test eval)
jobs/               launch scripts for every CRAFT experiment (E0-E7, CRAFT-U seeds, DroneVehicle)
docs/               MBUDet reproduction spec
```

## Setup

Python 3.8, PyTorch with CUDA, then:

```bash
pip install -r yolov5/requirements.txt
pip install ultralytics thop     # needed for CRAFT-U (YOLOv8 head)
```

**Paths:** the scripts and `yolov5/data/*.yaml` still use the paths of the original server (`/home/elsas/...`).
Change them to your own folders before running (`jobs/common.sh`, `mbudet_jobs/common.sh`, the data yamls).

## How to run

**1. Build the MBU dataset** (needs Anti-UAV300 with `train/`, `val/`, `test/`):

```bash
cd dataset
python build_mbu.py masks --src <Anti-UAV300> --out MBU
python build_mbu.py build --src <Anti-UAV300> --out MBU
python make_rgb_sa.py --mbu MBU
```

**2. MBUDet (paper recipe).** Stage 1 trains the RGB detector; Stage 2 trains MBUDet with it:

```bash
cd yolov5
python train.py --data data/mbu_rgb.yaml --cfg models/yolov5s.yaml --weights '' --hyp data/hyps/hyp.mbu.yaml \
  --epochs 80 --batch-size 16 --imgsz 320 --project runs/stage1 --name rgb
python train_mbudet.py --data data/mbu_paired.yaml --rgb-weights runs/stage1/rgb/weights/best.pt \
  --epochs 80 --batch-size 16 --imgsz 320 --lam-field 0.1 --lam-weight 1.0 --project runs/stage2 --name mbudet
```

**3. CRAFT-U E6 (final model)** — IR branch starts from COCO `yolov5su.pt`, RGB branch from the Stage 1 weights:

```bash
cd yolov5
python train_craft_u.py --data data/mbu_paired.yaml --ir-weights yolov5su.pt \
  --rgb-weights runs/stage1/rgb/weights/best.pt --ir-jitter --seed 1 --epochs 80 --name craftu_e6_s1
python eval_craft_u.py --weights ../runs/craftu_e6_s1/weights/best.pt --out ../runs/eval/craftu_e6_s1.json
```

The attribute evaluation (TC-HARD etc.) needs the Anti-UAV300 test attribute file (`--attrs`).

## Credits

- YOLOv5 v6.1 by Ultralytics (AGPL-3.0); the YOLOv8 head and loss come from the `ultralytics` package.
- MBUDet: Ye et al., *MBUDet: Misaligned bimodal UAV target detection via target offset label generation*,
  Information Fusion 127 (2026) 103756. This repository is an independent re-implementation, not the authors' code.
- Anti-UAV300 dataset, from which MBU is rebuilt.
