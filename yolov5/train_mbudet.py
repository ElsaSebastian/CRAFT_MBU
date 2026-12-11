"""
MBUDet Stage 2 training on YOLOv5 v6.1 (single GPU). A trimmed copy of the v6.1 train.py loop.
Kept from v6.1: SGD with 3 param groups, nominal batch 64 with accumulation, weight-decay scaling, warmup, the
linear LambdaLR, ModelEMA, AMP, autoanchor on IR labels, per-epoch val.run, last.pt / best.pt by fitness.
MBUDet additions:
  - paired IR+RGB loader (paired_datasets.py), same geometry for both modalities
  - dual-backbone model (models/mbudet.py); the RGB branch is loaded from Stage 1 and frozen (BN eval)
  - per-image target offset labels, built on the GPU after augmentation (mbudet_modules.target_offset_label)
  - loss = L_yolo(IR) + lam_field * sum_l L_field + lam_weight * sum_l L_weight   (paper best: 0.1 / 1)

  python train_mbudet.py --data data/mbu_paired.yaml --rgb-weights runs/stage1/rgb/weights/best.pt \
      --epochs 80 --batch-size 16 --imgsz 320 --lam-field 0.1 --lam-weight 1.0 --name mbudet
"""
import argparse
import math
import os
import random
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.cuda import amp
from torch.optim import SGD, lr_scheduler
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
for p in (ROOT, ROOT.parent):           # yolov5/ and /home/elsas/mbudet (mbudet_modules.py)
    if str(p) not in sys.path:
        sys.path.append(str(p))

import val  # noqa: E402
from mbudet_modules import field_loss, labels_for_level, target_offset_label, weight_loss  # noqa: E402
from models.mbudet import MBUDet  # noqa: E402
from paired_datasets import create_paired_dataloader  # noqa: E402
from utils.autoanchor import check_anchors  # noqa: E402
from utils.general import (LOGGER, check_dataset, check_img_size, colorstr, increment_path, init_seeds,  # noqa: E402
                           labels_to_class_weights, strip_optimizer)
from utils.loss import ComputeLoss  # noqa: E402
from utils.metrics import fitness  # noqa: E402
from utils.torch_utils import ModelEMA, select_device  # noqa: E402


# ---------------------------------------------------------------------------------------------- offset labels
@torch.no_grad()
def build_offset_labels(t_ir, t_rgb, B, H, W, strides, dilate_k=5):
    """t_ir / t_rgb: (n, 6) [img, cls, xc, yc, w, h], normalised, on the GPU. One offset per image (after mosaic).
    Returns per-level (mask, field) lists, the (B,) wlabel tensor, the (B,2) offsets and the full-res masks."""
    dev = t_ir.device
    scale = torch.tensor([W, H, W, H], device=dev, dtype=torch.float32)
    masks, offs, wls = [], [], []
    for b in range(B):
        bi = t_ir[t_ir[:, 0] == b, 2:6].float() * scale
        br = t_rgb[t_rgb[:, 0] == b, 2:6].float() * scale
        if len(bi) == 0 or len(br) == 0:
            masks.append(torch.zeros(1, H, W, device=dev)); offs.append((0, 0)); wls.append(0.0)
            continue
        off, m, _, wl = target_offset_label(bi, br, H, W, dilate_k=dilate_k, device=dev)
        masks.append(m); offs.append(off); wls.append(wl)
    mask = torch.stack(masks)                                            # (B,1,H,W)
    offset = torch.tensor(offs, device=dev, dtype=torch.float32)         # (B,2) px, RGB = IR + offset
    levels = [labels_for_level(mask, offset, s) for s in strides]        # ASSUMPTION: maxpool mask, offset / stride
    return levels, torch.tensor(wls, device=dev), offset, mask


def aux_losses(aux, levels, wlabel):
    lf = sum(field_loss(phi.float(), fs, ms) for (phi, _), (ms, fs) in zip(aux, levels))
    lw = sum(weight_loss(w.float(), wlabel) for (_, w) in aux)
    return lf, lw


# ---------------------------------------------------------------------------------------------- train
def train(opt):
    device = select_device(opt.device, batch_size=opt.batch_size)
    save_dir = Path(increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok))
    w = save_dir / "weights"
    w.mkdir(parents=True, exist_ok=True)
    last, best = w / "last.pt", w / "best.pt"
    hyp = yaml.safe_load(open(opt.hyp))
    yaml.safe_dump(hyp, open(save_dir / "hyp.yaml", "w"), sort_keys=False)
    yaml.safe_dump(vars(opt), open(save_dir / "opt.yaml", "w"), sort_keys=False)
    LOGGER.info(colorstr("hyperparameters: ") + ", ".join(f"{k}={v}" for k, v in hyp.items()))
    init_seeds(1)
    data_dict = check_dataset(opt.data)
    nc, names = int(data_dict["nc"]), data_dict["names"]
    swap = ("/" + Path(data_dict["path"]).name + "/", "/" + Path(data_dict["rgb_path"]).name + "/")

    # Model
    model = MBUDet(opt.cfg, nc=nc, anchors=hyp.get("anchors")).to(device)
    if opt.rgb_weights:
        n = model.load_rgb_backbone(opt.rgb_weights)
        LOGGER.info(f"Loaded {n} RGB backbone tensors (layers 0-9) from {opt.rgb_weights}")
    if opt.freeze_rgb:
        model.freeze_rgb()
        LOGGER.info("RGB backbone frozen (requires_grad=False, BN eval)")
    gs = max(int(model.stride.max()), 32)
    imgsz = check_img_size(opt.imgsz, gs, floor=gs * 2)
    batch_size = opt.batch_size

    # Optimizer (v6.1 groups, trainable params only)
    nbs = 64
    accumulate = max(round(nbs / batch_size), 1)
    hyp["weight_decay"] *= batch_size * accumulate / nbs
    g0, g1, g2 = [], [], []
    for v in model.modules():
        if hasattr(v, "bias") and isinstance(v.bias, nn.Parameter) and v.bias.requires_grad:
            g2.append(v.bias)
        if isinstance(v, nn.BatchNorm2d):
            if v.weight.requires_grad:
                g0.append(v.weight)
        elif hasattr(v, "weight") and isinstance(v.weight, nn.Parameter) and v.weight.requires_grad:
            g1.append(v.weight)
    optimizer = SGD(g0, lr=hyp["lr0"], momentum=hyp["momentum"], nesterov=True)
    optimizer.add_param_group({"params": g1, "weight_decay": hyp["weight_decay"]})
    optimizer.add_param_group({"params": g2})
    LOGGER.info(f"optimizer: SGD with {len(g0)} weight (no decay), {len(g1)} weight, {len(g2)} bias "
                f"(trainable {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M / "
                f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M)")
    epochs = opt.epochs
    lf = lambda x: (1 - x / epochs) * (1.0 - hyp["lrf"]) + hyp["lrf"]  # noqa: E731  (v6.1 linear)
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    ema = ModelEMA(model)

    # Data
    train_path = opt.train_list or data_dict["train"]
    val_path = opt.val_list or data_dict["val"]
    train_loader, dataset = create_paired_dataloader(train_path, imgsz, batch_size, gs, hyp=hyp, augment=True,
                                                     cache=opt.cache, workers=opt.workers, shuffle=True, train=True,
                                                     rgb_swap=swap, prefix=colorstr("train: "))
    val_loader = create_paired_dataloader(val_path, imgsz, batch_size * 2, gs, hyp=hyp, cache=opt.cache, rect=True,
                                          workers=opt.workers, pad=0.5, train=False, rgb_swap=swap,
                                          prefix=colorstr("val: "))[0]
    nb = len(train_loader)
    if not opt.noautoanchor:
        check_anchors(dataset, model=model, thr=hyp["anchor_t"], imgsz=imgsz)   # on IR labels, as in v6.1
    model.half().float()

    nl = model.model[-1].nl
    hyp["box"] *= 3 / nl
    hyp["cls"] *= nc / 80 * 3 / nl
    hyp["obj"] *= (imgsz / 640) ** 2 * 3 / nl
    hyp["label_smoothing"] = 0.0
    model.nc, model.hyp, model.names = nc, hyp, names
    model.class_weights = labels_to_class_weights(dataset.labels, nc).to(device) * nc
    strides = [int(s) for s in model.stride]

    # Train
    t0 = time.time()
    nw = max(round(hyp["warmup_epochs"] * nb), 1000)
    last_opt_step, best_fitness = -1, 0.0
    results = (0, 0, 0, 0, 0, 0, 0)
    scheduler.last_epoch = -1
    scaler = amp.GradScaler(enabled=device.type != "cpu")
    compute_loss = ComputeLoss(model)
    log = open(save_dir / "results.csv", "w")
    log.write("epoch,box,obj,cls,field,weight,total,P,R,mAP50,mAP50-95,val_box,val_obj,val_cls,lr0\n")
    LOGGER.info(f"Image size {imgsz}, {nb} batches/epoch, lam_field={opt.lam_field}, lam_weight={opt.lam_weight}, "
                f"dilate_k={opt.dilate_k}\nLogging to {save_dir}\nStarting training for {epochs} epochs...")
    for epoch in range(epochs):
        model.train()
        mloss = torch.zeros(6, device=device)       # box obj cls field weight total(per-image)
        pbar = tqdm(enumerate(train_loader), total=nb, bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}")
        optimizer.zero_grad()
        for i, (imgs, t_ir, t_rgb, paths, _) in pbar:
            ni = i + nb * epoch
            imgs = imgs.to(device, non_blocking=True).float() / 255
            t_ir, t_rgb = t_ir.to(device), t_rgb.to(device)
            B, _, H, W = imgs.shape
            if ni <= nw:
                xi = [0, nw]
                accumulate = max(1, np.interp(ni, xi, [1, nbs / batch_size]).round())
                for j, x in enumerate(optimizer.param_groups):
                    x["lr"] = np.interp(ni, xi, [hyp["warmup_bias_lr"] if j == 2 else 0.0, x["initial_lr"] * lf(epoch)])
                    if "momentum" in x:
                        x["momentum"] = np.interp(ni, xi, [hyp["warmup_momentum"], hyp["momentum"]])

            levels, wlabel, _, _ = build_offset_labels(t_ir, t_rgb, B, H, W, strides, opt.dilate_k)
            with amp.autocast(enabled=device.type != "cpu"):
                pred = model(imgs)
                loss_yolo, items = compute_loss(pred, t_ir)          # = (lbox+lobj+lcls) * B
            l_field, l_weight = aux_losses(model.aux, levels, wlabel)
            model.aux = None                                         # keep the module deepcopy-able (EMA/ckpt)
            # ASSUMPTION: aux terms are the per-batch means of Eq. 14/17, added WITHOUT v6.1's x batch-size factor
            # on L_yolo. With x B (and nominal-batch accumulation), the scalar MWC head's effective step was
            # lr*2*64 > 1 and L_weight diverged to ~3e4 in the sanity run (2026-11-13).
            loss = loss_yolo + opt.aux_scale * (opt.lam_field * l_field + opt.lam_weight * l_weight)
            scaler.scale(loss).backward()
            if ni - last_opt_step >= accumulate:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 10.0) \
                    if opt.clip_grad else None
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema.update(model)
                last_opt_step = ni
            cur = torch.cat([items, torch.stack([l_field.detach().reshape(()), l_weight.detach().reshape(()),
                                                 (loss.detach()).reshape(())])])
            mloss = (mloss * i + cur) / (i + 1)
            mem = f"{torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0:.3g}G"
            pbar.set_description(("%10s" * 2 + "%10.4g" * 6) % (f"{epoch}/{epochs - 1}", mem, *mloss))
            if opt.max_batches and i + 1 >= opt.max_batches:
                break
        lr = [x["lr"] for x in optimizer.param_groups]
        scheduler.step()

        ema.update_attr(model, include=["yaml", "nc", "hyp", "names", "stride", "class_weights"])
        final_epoch = epoch + 1 == epochs
        if not opt.noval or final_epoch:
            results, maps, _ = val.run(data_dict, batch_size=batch_size * 2, imgsz=imgsz, model=ema.ema,
                                       dataloader=val_loader, save_dir=save_dir, plots=False,
                                       compute_loss=compute_loss)
        fi = fitness(np.array(results).reshape(1, -1))
        if fi > best_fitness:
            best_fitness = fi
        log.write(",".join(f"{v:.5g}" for v in [epoch, *mloss.tolist(), *results, lr[0]]) + "\n"); log.flush()
        ema.ema.aux = None
        ckpt = {"epoch": epoch, "best_fitness": best_fitness, "model": deepcopy(model).half(),
                "ema": deepcopy(ema.ema).half(), "updates": ema.updates, "optimizer": optimizer.state_dict(),
                "opt": vars(opt), "date": datetime.now().isoformat()}
        torch.save(ckpt, last)
        if best_fitness == fi:
            torch.save(ckpt, best)
        del ckpt
    LOGGER.info(f"\n{epochs} epochs completed in {(time.time() - t0) / 3600:.3f} hours. Results in {save_dir}")
    for f in (last, best):
        if f.exists():
            strip_optimizer(f)
    torch.cuda.empty_cache()
    return results


def parse_opt():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/mbu_paired.yaml"))
    ap.add_argument("--cfg", default=str(ROOT / "models/yolov5s.yaml"))
    ap.add_argument("--hyp", default=str(ROOT / "data/hyps/hyp.mbu.yaml"))
    ap.add_argument("--rgb-weights", default="", help="Stage 1 checkpoint (YOLOv5s on SA-RGB); empty = no load")
    ap.add_argument("--no-freeze-rgb", dest="freeze_rgb", action="store_false")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--lam-field", type=float, default=0.1)
    ap.add_argument("--lam-weight", type=float, default=1.0)
    ap.add_argument("--dilate-k", type=int, default=5, help="ASSUMPTION: M_e dilation kernel")
    ap.add_argument("--aux-scale", type=float, default=1.0, help="extra factor on the aux losses (B = v6.1-style)")
    ap.add_argument("--clip-grad", action="store_true", help="not in v6.1/paper; off by default")
    ap.add_argument("--cache", default=None, help="'ram' to cache both modalities")
    ap.add_argument("--workers", type=int, default=2)  # /dev/shm is 192 MB here
    ap.add_argument("--device", default="")
    ap.add_argument("--project", default=str(ROOT / "runs/stage2"))
    ap.add_argument("--name", default="mbudet")
    ap.add_argument("--exist-ok", action="store_true")
    ap.add_argument("--noval", action="store_true")
    ap.add_argument("--noautoanchor", action="store_true")
    ap.add_argument("--train-list", default="", help="override train split (dir or .txt of IR image paths)")
    ap.add_argument("--val-list", default="", help="override val split")
    ap.add_argument("--max-batches", type=int, default=0, help="sanity: stop each epoch after N batches")
    return ap.parse_args()


if __name__ == "__main__":
    train(parse_opt())
