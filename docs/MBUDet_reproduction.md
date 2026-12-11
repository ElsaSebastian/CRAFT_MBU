# MBUDet: reproduction spec

**Paper:** Ye et al., *MBUDet: Misaligned bimodal UAV target detection via target offset label generation*, **Information Fusion 127 (2026) 103756**, doi:10.1016/j.inffus.2025.103756
**Official code:** github.com/Yipzcc/MBUDet. Not released as of 2026-11-11; the repo contains only the README and LICENSE. The authors have been emailed for the code.
**Dataset (MBU):** Baidu Pan https://pan.baidu.com/s/1z7ghIuyUJFT6GOZBcVoiKA?pwd=g99q (code `g99q`). This is hard to download from outside China, so we rebuild it from Anti-UAV300.

Legend: ✅ = stated in the paper · ⚠️ = ambiguous or unstated, so this is my best reading or a choice you must make.

## 1. Environment (✅)
- YOLOv5 **v6.1**, model **YOLOv5s**
- PyTorch 1.11, CUDA 11.3, a single RTX 3090
- Training **from scratch**, **80 epochs**, **batch 16**, **img size 320**, official hyperparameters **with fliplr = 0.0**. Mosaic stays **on**.

## 2. Dataset: MBU (from Anti-UAV300, 318 video pairs)
| | Videos | Images (RGB+IR) | Targets | RGB | IR |
|---|---|---|---|---|---|
| train | 160 | 7530 | 7309 | 3578 | 3731 |
| val | 67 | 3122 | 2983 | 1462 | 1521 |
| test | 91 | 4294 | 4127 | 2008 | 2119 |

Checked on Anti-UAV300 (✔︎):
- Each video has `visible.mp4`, `infrared.mp4`, `visible.json` and `infrared.json`. RGB is 1920×1080 and IR is 640×512, both at 20 fps, with equal frame counts.
- `gt_rect` is [x, y, w, h], top-left corner, in pixels. An absent target is `[]` or `[0,0,0,0]`.
- Frame indices 0, 40, 80, … reproduce the image counts exactly.
- Keeping boxes with `exist == 1` and w, h > 0 matches 11 of the 12 target counts. Test RGB gives 2009 instead of 2008, likely from one box at the border (seq `20190925_111757_1_2`, frame 120).
- Watermarks (camera label, azimuth/pitch, timestamp, IR top rows, RGB reticle, occasional bottom-left tag) are removed with a fixed mask plus `cv2.inpaint`, using TELEA with radius 5 ⚠️ (the paper doesn't state these). The reticle can slightly damage some RGB targets.
- One class, at most one target per image. A frame with no target gets an empty label file. The IR and RGB boxes are not registered.

## 3. Architecture (Fig. 3)
- Two YOLOv5s backbones (RGB = sensed, IR = reference). A TMM (TA → MWC → MFF) sits at the outputs of layers 4/6/9 (128/256/512 channels, strides 8/16/32). The fused feature replaces the IR feature as the neck input. The neck and Detect head are standard. Detection loss uses IR labels.
- Params 12.2 M, 7.4 GFLOPs @320.
- **SA:** IR is letterboxed. RGB is resized directly to the IR size ⚠️ (resize RGB to 640×512 and scale its boxes, then apply identical letterbox, mosaic and affine parameters to both; HSV jitter per modality).
- **TA:** φ = Conv1x1(2C→32)-ReLU-Conv3x3-ReLU-Conv3x3-ReLU-Conv3x3(→2) on concat(f_RGB, f_IR); f̂_RGB = Warp(f_RGB, φ) with a per-pixel field.
- **Offset labels**, per image after mosaic:
  - Gaussian heatmaps with σ = W/6 and H/6, nonzero only inside each box.
  - Pad Y_RGB by W/4 and H/4, take conv2d with Y_IR, then argmax − pad gives one (dx, dy) per image.
  - M_e = Dilation((shift(Y_RGB) · Y_IR) > 0) ⚠️ (kernel size unstated).
  - Field label = offset × M_e. ⚠️ Mapping to the feature levels is unstated: max-pool the mask by the stride and divide the offset by the stride.
- **L_field** = ‖FieldLabel − φ ⊙ M_e‖² / ‖M_e‖₁, summed over levels ⚠️.
- **MWC:** Conv1x1-ReLU-Conv3x3-ReLU-Conv3x3-AvgPool-Conv1x1(→1), no sigmoid ⚠️. f̃ = W·f̂. Its label is 1 if M_e is nonzero. L_weight = (label − W)².
- **MFF:** sigmoid(conv_k(cat(Max&Mean(f̃_RGB), Max&Mean(f_IR)))) · f_IR, concatenated with f̃_RGB, then Conv1x1(2C→C); k = 7 ⚠️.
- **Total loss:** L_yolo(IR) + λ_field·L_field + λ_weight·L_weight. Best is λ_field = 0.1 and λ_weight = 1.

## 4. Two-stage training
1. Stage 1: YOLOv5s on RGB images (after SA) with RGB labels.
2. Stage 2: load its backbone into the RGB branch and freeze it (BN eval ⚠️), then train the rest from scratch. Without this step AP50 is only 86.8.

## 5. Targets (test, IR labels, img 320)
| Model | P | R | F1 | AP50 |
|---|---|---|---|---|
| YOLOv5s IR only | 95.2 | 81.8 | 87.9 | 86.4 |
| MBUDet λ = 1/1 | 97.3 | 87.0 | 91.8 | 90.1 |
| MBUDet λ_field = 0.1 | 97.5 | 87.0 | 92.0 | 90.4 |

## 6. HPC rebuild log (2026-11-13, `/home/elsas/mbudet`)
- **Files:** `build_mbu.py`, `mbudet_modules.py` and this spec were copied from the Windows session. The only change: three full-width `＠` characters in the transmitted text became ASCII `@`: `@torch.no_grad()`, `@staticmethod`, and "@320" here. With `＠`, the `.py` files are a SyntaxError.
- **Anti-UAV300 source:** `/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/{train,val,test}` (160/67/91 sequences, each with all four files). The JSONs have `exist` and `gt_rect` and are dated 2026-05-07. Ignored: `mini_train/` and `mini_val/` (JSON only), `label_new/`, `framecut.py`.
- **Machine:** a Docker container, **no SLURM/PBS**. 96 CPUs, 251 GB RAM, one H100 PCIe in MIG mode, showing three `2g.20gb` slices (~20 GB each, shared with other users). Driver 555, CUDA 12.5. `/home` has 963 GB free (ext4, no per-user quota tool). Jobs run as `nohup`/tmux shell scripts instead of `sbatch`.
- **Python env (⚠️ deviation):** conda isn't installed, and installing Miniforge was blocked by the session's permission policy. So the env is a venv at `/home/elsas/mbudet/env` on the uv-managed CPython 3.8.20. It has torch 2.1.2+cu121 and torchvision 0.16.2, because PyTorch 1.11/CUDA 11.3 (the paper's setup) doesn't support Hopper sm_90. The YOLOv5 v6.1 requirements are pinned for compatibility: numpy 1.23.5 (v6.1 uses `np.int`), Pillow < 10 (v6.1 uses `getsize`), and opencv-python 4.8.1.
- **Smoke test** (`env/bin/python mbudet_modules.py`): offset (12, 15), mask 425 px, wlabel 1.0. fused (2,128,40,40), φ (2,2,40,40), w (2,1,1,1). ✔︎
- **MBU build:** `build_mbu.py masks`: RGB mask 78131 px, IR 23057 px. Then `build`, output in `/home/elsas/mbudet/MBU` (log in `logs/build_mbu.log`, 920 MB). Result: train 7530 images / 7309 targets (RGB 3578, IR 3731); val 3122 / 2983 (1462, 1521); test 4294 / 4128 (2009, 2119). All counts match the paper except test RGB, 2009 vs 2008, the known one-box difference. File counts on disk agree. ✔︎


## 7. Phase B: YOLOv5 v6.1 integration (2026-11-13)
**Fig. 3 check** (done by the coordinating session from the paper): the two backbones are fully separate; each of the 3 TMMs takes RGB+IR at its level and outputs **straight to the neck**; nothing goes back into the IR backbone. RGB backbone = "Freeze Params" / "Load Params" from a separately trained "Train RGB Detection" model on RGB labels at Size(H_IR, W_IR). RGB goes through SA "w/o Letterbox" (resize to H_IR×W_IR); IR is letterboxed. ✅ The implementation follows this.

**Code** (`/home/elsas/mbudet/yolov5`, tag v6.1 = 3752807c; new files only, plus the one compat patch below):
| file | what |
|---|---|
| `../make_rgb_sa.py` | SA: every RGB frame resized (INTER_AREA) straight to 640×512 → `MBU/rgb_sa/` (labels copied; normalised YOLO labels don't change under a direct resize) |
| `data/mbu_rgb.yaml`, `data/mbu_ir.yaml`, `data/mbu_paired.yaml` | Stage 1 (SA-RGB), IR-only baseline, paired (IR `path` + `rgb_path`) |
| `data/hyps/hyp.mbu.yaml` | v6.1 `hyp.scratch-low.yaml` (the v6.1 train.py default) with `fliplr: 0.0` |
| `paired_datasets.py` | paired loader: IR letterboxed as in v6.1; RGB (already SA) follows the **same** mosaic partners/centre, letterbox and `random_perspective` matrix, because one saved Python `random` state is replayed per modality. HSV is drawn separately per modality (np.random); flips are a shared draw (both 0 here). Batch = 6-ch `[IR | RGB]`, IR targets, RGB targets |
| `models/mbudet.py` | `MBUDet`: full YOLOv5s for IR (backbone+neck+head) + RGB backbone layers 0–9 + 3 TMMs at layers 4/6/9 (128/256/512 ch). Fused features replace y[4], y[6], y[9] for the neck (layer 10 takes fused P5); IR layers 5 and 7 still take the **raw** IR features. φ and W are exposed in `model.aux` |
| `train_mbudet.py` | Stage 2 trainer: v6.1 loop (SGD 3 groups, nbs 64 accumulation, warmup, linear LR, EMA, AMP, autoanchor on IR labels, `val.run` each epoch, last/best by fitness) + offset labels + aux losses |
| `eval_mbudet.py` | IR test split, `val.run` defaults (conf 0.001, IoU 0.6): P, R, F1 = 2PR/(P+R), AP50, AP50-95 → JSON. `--yolo` evaluates plain single-modality checkpoints |
| `vis_offsets.py` | mosaic visualisation of offset labels, M_e and predicted φ (P3) + a numeric check |
| `../jobs/*.sh` | `stage1_rgb.sh`, `stage2_mbudet.sh`, `eval_test.sh`, `run_all.sh`, optional `baseline_ir.sh`; `common.sh` picks the MIG slice with the most free memory |

**Compat patches / environment fixes (not paper choices):**
- `utils/loss.py` line 217: `clamp_(0, int(gain[3]) - 1)` (v6.2 fix; v6.1 fails on torch ≥ 1.12). The only upstream file changed (`git diff`).
- `mbudet_modules.warp`: grid cast to `feat.dtype` (v6.1 `val.run` runs the model in FP16).
- `~/.config/Ultralytics/Arial.ttf` = matplotlib's DejaVuSans (the v6.1 download URL now redirects and fails); only affects plot labels.

**Choices where the paper is silent** (⚠️ ASSUMPTIONS, in addition to section 3):
- Offset labels: built **on the GPU in the training loop**, per image after mosaic + affine, at network-input resolution (320×320 mosaics), one (dx, dy) per mosaic as in Eq. 5–8. If either modality has no box in the mosaic, mask = 0 and wlabel = 0.
- Per-level labels: mask max-pooled by the stride (8/16/32), offset ÷ stride (φ is in feature pixels). L_field and L_weight are summed over the 3 levels.
- **Aux-loss scaling:** v6.1 returns L_yolo × batch size. The aux terms are added as plain per-batch means (`--aux-scale 1`), *without* the ×B factor. With ×B, the scalar MWC head diverged in the sanity run (L_weight ≈ 3·10⁴ after one epoch): under nbs-64 accumulation its effective step is lr·2·64 > 1.
- Frozen RGB branch: `requires_grad=False`, BN kept in eval mode (`model.train()` is overridden), RGB forward under `no_grad`, and frozen params are left out of the optimizer. Loaded from the Stage 1 **EMA** weights (layers 0–9, 198 tensors).
- Stage 1: plain v6.1 `train.py` on SA-RGB (640×512 → letterboxed to 320), autoanchor on, `--cache ram`.
- TMM φ head initialised to zero (identity warp); MWC without sigmoid; MFF k = 7; dilation k = 5 (as in `mbudet_modules.py`).
- Autoanchor (v6.1 default) runs on IR labels in Stage 2.
- Only the IR model's Detect head exists (no RGB head in Stage 2).
- Software: torch 2.1.2 / CUDA 12.1 instead of 1.11 / 11.3 (H100 needs sm_90); results may differ slightly.

**Model check:** 12.11 M params, 7.17 GFLOPs @320 (thop, 6-ch input); paper: 12.2 M, 7.4 GFLOPs. Inference output (1, 6300, 6); φ shapes (B,2,40/20/10); W (B,1,1,1).

## 8. Sanity runs (2026-11-13, subset: 8 train sequences / 172 pairs, 4 val sequences / 40 pairs, MIG slice 0)
Subset lists: `sanity/{ir,rgb}_{train,val}.txt`; runs in `sanity/runs/`.
- **Stage 1** (`train.py`, 2 epochs, batch 8): runs; 0.8 GB GPU memory; box loss 0.096 → 0.095. Autoanchor BPR 1.0.
- **Stage 2** (`train_mbudet.py`, batch 8, loading the sanity Stage 1 `best.pt`): 198 RGB tensors loaded and frozen; 7.94 M trainable of 12.11 M. 0.96 GB reserved, about 1.5 it/s.
  - 3 epochs: total 2.18 → 1.49 → 1.35, L_field 6.7 → 2.1, L_weight 0.64 → 0.29, val box 0.080 → 0.074.
  - 20 epochs (440 steps, all still inside the 1000-iteration warmup): total 2.18 → about 1.22–1.57 (noisy), box 0.102 → 0.085, L_field 6.7 → about 1.8–3.2, L_weight 0.64 → about 0.25–0.50. Val mAP stays 0, expected for a from-scratch YOLO after 440 small-batch steps on 172 images, so this checks plumbing, not accuracy.
  - The first attempt with aux losses × batch size diverged (L_weight ≈ 3·10⁴); fixed as described in section 7.
- **Offset labels** (`sanity/offset_labels.png`, from `vis_offsets.py`): arrows run from IR to RGB boxes, IR box + offset lands on the RGB box, M_e covers matched IR targets, and wlabel = 0 when one modality has no box. IR+offset → RGB centre error: median 0.6 px. Outliers (up to 148 px) come from mosaics whose tiles come from sequences with different true offsets; one offset per mosaic (Eq. 8) can only match one of them, which is inherent to the paper's per-image label.
  - The typical label offset on these mosaics is dx ≈ −10…+14, dy ≈ −10…−30 px at 320 (RGB boxes sit above the IR boxes).
- **Predicted φ** (`sanity/offset_phi.png`, 20-epoch checkpoint, P3 × 8 px): after 440 steps φ is an almost constant field ≈ (−1.2, −17.3) px everywhere, i.e. the TA head has learned the mean offset with the right sign. It isn't spatially specific yet. That's expected: L_field only constrains φ inside M_e, so φ is unconstrained elsewhere.
- **Paired-mosaic test** (2026-11-17, `yolov5/test_paired_mosaic.py`, full train split, 300 mosaics, seed 0, figure `sanity/paired_mosaic.png`). It runs the real `PairedDataset.__getitem__` → upstream `load_mosaic` → `random_perspective` and only observes them: a `load_image` subclass hook, a `random_perspective` wrapper (affine M rebuilt from the same random state and checked pixel-exactly against the real output), and every label's class replaced by its source-image index so each augmented box is traced back to its source pair. Results:
  - IR and RGB use the same 4 sources in the same quadrant order: 300/300. The replayed centre/partners/shuffle match: 300/300. Same per-tile resize: 300/300. Same affine M: 300/300, rebuilt pixel-exactly.
  - Pre-HSV, every pixel outside the warped tile footprints is gray 114 in both modalities: 300/300 (half the mosaics have such a border). An exact-114 IoU was tried first and dropped, because grayscale IR content pixels of value 114 look like border.
  - **Displacement is preserved.** For 371 unclipped source pairs (one IR and one RGB box), measured RGB−IR centre offset vs expected A·r·(original offset at 640×512), with A the affine linear part and r = 0.5: median error 0.000 px, p99 0.000, max 0.39 px. The median |expected offset| is 17.9 px.
  - 67 pairs have a box clipped by the mosaic or output border. Their centre offset differs by a median of 2.8 px (max 15.7), because clipping moves the box centre. This is the normal YOLOv5 clipping, and those boxes also feed the offset heatmaps.
  - Visually, the quadrant outlines coincide in IR and RGB, and the RGB box sits where the source pair puts it (mostly above the IR box).
  - Seen again in the figure: **one mosaic holds up to 4 different true offsets** (e.g. (−6,−15), (−7,−16), (−15,−19), (4,−17) px at 320 in one mosaic). The loader keeps them all correctly. But the Eq. 5–8 label gives one (dx, dy) per mosaic, so the field label is exact only for the tile(s) that the global template match picks. See section 9.
- **Shared memory limit** (2026-11-17): `/dev/shm` in this container is only 192 MB. With 8 dataloader workers, a plain v6.1 IR run trained fine but crashed in validation ("Bus error … out of shared memory", "Pin memory thread exited unexpectedly"). All jobs now use `WORKERS=2` (`jobs/common.sh`); `train_mbudet.py` / `eval_mbudet.py` default to 2, and the Stage 2 val loader no longer doubles the worker count. Check: paired 6-channel eval on the full val split (1561 pairs, batch 32) with 2 workers peaked at 31 MB of shm.
- **Eval script** runs end to end on the sanity checkpoint (all zeros, as expected).
- **GPU availability:** the three MIG slices are mostly occupied by other users. Free at last check: 2.6 / 0.6 / 0.4 GB. Only slice 0 can run the jobs, one at a time. `jobs/common.sh` picks the slice with the most free memory and refuses to start below `MIN_FREE_GB` (Stage 1: 2, Stage 2: 2.3, eval: 2).
- **Rough full-run estimate:** about 1 it/s at batch 16, so 236 steps per epoch is about 4 min plus val, about 6 h for Stage 2's 80 epochs. Stage 1 should be faster. Not measured yet.

## 8b. IR-only YOLOv5s baseline (2026-11-18, the user's own run)

Plain v6.1 clone in `/home/elsas/yolov5_baseline` (separate from the MBUDet tree):
- data `data/my_mbu_ir.yaml` (MBU IR); hyp `data/hyps/hyp.mbu.yaml` = scratch-low with `fliplr: 0.0`
- one-line loss fix: the `gj`/`gi` clamp in `utils/loss.py`
- run settings: `--weights '' --epochs 80 --batch-size 16 --imgsz 320 --workers 2`
- run: `runs/train/ir_baseline`, MIG slice 0, 0.96 h

Splits by video, no overlap: train 160, val 67, test 91.

| split | P | R | F1 | AP50 | AP50:95 |
|---|---|---|---|---|---|
| val (1561 img) | 98.6 | 96.4 | 97.5 | 98.1 | 58.3 |
| **test (2147 img)** | **96.9** | **82.2** | **88.9** | **87.7** | 42.4 |
| paper, IR-only YOLOv5s (test) | 95.2 | 81.8 | 87.9 | 86.4 | – |

- **Test reproduces the paper's IR baseline within about 1 point on every metric.** This also confirms the MBU IR data and the 320 setting.
- Val is much easier than test, so model selection on val says little about test.
- The `val.py --task test` defaults (conf 0.001, IoU 0.6) report P/R at the max-F1 confidence.

## 9. Open questions (asked of the authors by email)
- Are offset labels computed on mosaics (one offset for up to 4 sequences) or per source image / with mosaic off? The paper doesn't say. Our loader preserves every tile's offset (paired-mosaic test, section 8); the open part is the per-image label.
Dilation kernel; multi-scale label mapping; MWC sigmoid; inpaint method and radius; frozen BN; whether the fused feature also feeds the next IR backbone layer.
