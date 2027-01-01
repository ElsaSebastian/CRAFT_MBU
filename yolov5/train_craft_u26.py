"""
CRAFT-26 training: train_craft_u.py (CRAFT-U, E6 recipe) with the IR detector switched to Ultralytics YOLO26s.
Everything else is identical: paired loader, frozen RGB backbone, CRAFTBlock (TA -> pixel gate -> MFF), offset and
gate labels, aux losses (lam_field 0.1, lam_weight 1.0), IR jitter, AdamW 'auto', warmup, fliplr, close_mosaic, EMA.
YOLO26-specific (exactly as the Ultralytics trainer does for the yolo26s IR-only baseline):
  - loss = model.init_criterion() = E2ELoss (one-to-many + one-to-one heads), its o2m/o2o weights updated each epoch;
  - RGB backbone = YOLO26s layers 0-10 from the RGB-only YOLO26s detector (runs/yolonew/yolo26s_rgb_sa_s1), frozen;
  - fusion at layers 4 / 6 / 10 (models/craft_u26.py).
--fusion none = IR-only check: should reproduce the Ultralytics yolo26s IR baseline (90.8 AP50, seed 1).

  PYTHONPATH=/home/elsas/yolonew_pkgs python train_craft_u26.py --ir-jitter --name craft26_e6_s1 --seed 1
"""
import argparse
import math
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.cuda import amp
from torch.optim import lr_scheduler
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
for p in (str(ROOT), str(ROOT.parent), "/home/elsas/yolonew_pkgs"):
    if p not in sys.path:
        sys.path.append(p)


from craft_modules import ir_jitter  # noqa: E402
from eval_craft_u import evaluate  # noqa: E402
from models.craft_u26 import CRAFTU26  # noqa: E402
from paired_datasets import InfiniteDataLoader, PairedDataset, create_paired_dataloader  # noqa: E402
from train_craft import aux_losses, build_offset_labels, build_offset_labels_tile, ir_box_masks  # noqa: E402
from utils.general import LOGGER, check_dataset, colorstr, increment_path, init_seeds  # noqa: E402
from utils.torch_utils import ModelEMA, select_device  # noqa: E402


def make_loader(dataset, batch_size, workers):
    return InfiniteDataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True,
                              collate_fn=PairedDataset.collate_train)


def build_optimizer(model, lr, momentum, decay):
    """Ultralytics build_optimizer groups (trainable params only): weight (decay), bn (no decay), bias (no decay)."""
    bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
    g_w, g_bn, g_b = [], [], []
    for mname, module in model.named_modules():
        for pname, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            if "bias" in pname:
                g_b.append(param)
            elif isinstance(module, bn):
                g_bn.append(param)
            else:
                g_w.append(param)
    args = dict(lr=lr, betas=(momentum, 0.999), weight_decay=0.0)
    opt = torch.optim.AdamW([{"params": g_b, **args, "param_group": "bias"},
                             {"params": g_w, **args, "weight_decay": decay, "param_group": "weight"},
                             {"params": g_bn, **args, "param_group": "bn"}])
    LOGGER.info(f"optimizer: AdamW(lr={lr}, momentum={momentum}) groups: {len(g_w)} weight(decay={decay:.5g}), "
                f"{len(g_bn)} bn, {len(g_b)} bias")
    return opt


def train(opt):
    device = select_device(opt.device, batch_size=opt.batch_size)
    save_dir = Path(increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok))
    w = save_dir / "weights"
    w.mkdir(parents=True, exist_ok=True)
    last, best = w / "last.pt", w / "best.pt"
    hyp = yaml.safe_load(open(opt.hyp))
    hyp["fliplr"] = opt.fliplr                                   # recipe change 3
    yaml.safe_dump(hyp, open(save_dir / "hyp.yaml", "w"), sort_keys=False)
    yaml.safe_dump(vars(opt), open(save_dir / "opt.yaml", "w"), sort_keys=False)
    init_seeds(opt.seed)
    data_dict = check_dataset(opt.data)
    nc = int(data_dict["nc"])
    swap = ("/" + Path(data_dict["path"]).name + "/", "/" + Path(data_dict["rgb_path"]).name + "/")

    # Model (recipe change 1)
    assert not opt.spot, "SPOT is not ported to CRAFT-26"
    model = CRAFTU26(opt.cfg_u, nc=nc, gate=opt.gate, fusion=opt.fusion)
    n_ok, n_all = model.load_ir_coco(opt.ir_weights)
    LOGGER.info(f"IR {opt.cfg_u}: loaded {n_ok}/{n_all} COCO tensors from {opt.ir_weights}")
    if opt.fusion != "none":
        n = model.load_rgb_backbone(opt.rgb_weights)
        model.freeze_rgb()
        LOGGER.info(f"RGB backbone: {n} tensors from {opt.rgb_weights}, frozen")
    if getattr(model.ir.model[-1], "one2one_cv2", None) is not None:
        model.ir.model[-1].end2end = True      # YOLO26 NMS-free (one-to-one) inference for val/test
    model = model.to(device)
    model.ir.args = SimpleNamespace(box=opt.box, cls=opt.cls, dfl=opt.dfl, epochs=opt.epochs)
    criterion = model.ir.init_criterion()                     # E2ELoss for YOLO26
    loss_names = criterion.one2one.loss_names if hasattr(criterion, "one2one") else criterion.loss_names
    LOGGER.info(f"criterion: {type(criterion).__name__} {loss_names}")
    LOGGER.info(f"CRAFT-26 fusion={opt.fusion} gate={opt.gate} ir_jitter={opt.ir_jitter} fliplr={opt.fliplr} "
                f"close_mosaic={opt.close_mosaic} spot={opt.spot} seed={opt.seed} strides={model.stride.tolist()}")
    imgsz, batch_size, epochs = opt.imgsz, opt.batch_size, opt.epochs

    # Data
    _, dataset = create_paired_dataloader(data_dict["train"], imgsz, batch_size, 32, hyp=hyp, augment=True,
                                          cache=opt.cache, workers=0, shuffle=True, train=True, rgb_swap=swap,
                                          prefix=colorstr("train: "))
    train_loader = make_loader(dataset, batch_size, opt.workers)
    val_loader = create_paired_dataloader(data_dict["val"], imgsz, batch_size * 2, 32, hyp=hyp, cache=opt.cache,
                                          rect=True, workers=opt.workers, pad=0.5, train=False, rgb_swap=swap,
                                          prefix=colorstr("val: "))[0]
    nb = len(train_loader)

    # Optimizer (recipe change 2: Ultralytics 'auto')
    nbs = 64
    accumulate = max(round(nbs / batch_size), 1)
    decay = opt.weight_decay * batch_size * accumulate / nbs
    iterations = math.ceil(len(dataset) / max(batch_size, nbs)) * epochs
    assert iterations <= 10000, "Ultralytics 'auto' would pick MuSGD here; not ported"
    lr0 = round(0.002 * 5 / (4 + nc), 6)
    optimizer = build_optimizer(model, lr0, 0.9, decay)
    lf = lambda x: max(1 - x / epochs, 0) * (1.0 - opt.lrf) + opt.lrf  # noqa: E731
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    ema = ModelEMA(model)
    strides = [8, 16, 32]

    nw = round(opt.warmup_epochs * nb)
    last_opt_step, best_fitness = -1, -1.0
    scaler = amp.GradScaler(enabled=device.type != "cpu")
    log = open(save_dir / "results.csv", "w")
    log.write(f"epoch,{loss_names[0]},{loss_names[1]},{loss_names[2]},field,gate,total,val_AP50,val_AP50-95,fitness,lr\n")
    LOGGER.info(f"Image size {imgsz}, {nb} batches/epoch, warmup {nw} it, accumulate {accumulate}, "
                f"lam_field={opt.lam_field}, lam_weight={opt.lam_weight}\nLogging to {save_dir}")
    t0 = time.time()
    for epoch in range(epochs):
        if opt.close_mosaic and epoch == epochs - opt.close_mosaic:        # recipe change 4
            LOGGER.info("Closing dataloader mosaic")
            dataset.mosaic = False
            del train_loader
            train_loader = make_loader(dataset, batch_size, opt.workers)  # new workers see mosaic=False
        model.train()
        mloss = torch.zeros(6, device=device)
        pbar = tqdm(enumerate(train_loader), total=nb, bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}")
        optimizer.zero_grad()
        for i, (imgs, t_ir, t_rgb, paths, _) in pbar:
            ni = i + nb * epoch
            imgs = imgs.to(device, non_blocking=True).float() / 255
            t_ir, t_rgb = t_ir.to(device), t_rgb.to(device)
            if opt.ir_jitter and epoch < epochs - opt.jitter_off_last:
                imgs = ir_jitter(imgs, t_ir, opt.jitter_p_global, opt.jitter_p_box)
            B, _, H, W = imgs.shape
            if ni <= nw:
                xi = [0, nw]
                accumulate = max(1, int(np.interp(ni, xi, [1, nbs / batch_size]).round()))
                for x in optimizer.param_groups:
                    x["lr"] = float(np.interp(ni, xi, [0.0, x["initial_lr"] * lf(epoch)]))   # auto: bias from 0

            with amp.autocast(enabled=device.type != "cpu"):
                preds = model(imgs)
                batch = dict(batch_idx=t_ir[:, 0], cls=t_ir[:, 1], bboxes=t_ir[:, 2:6])
                loss_det, items = criterion(preds, batch)                 # = (box+cls+dfl) * B
                loss_det = loss_det.sum()
            items = torch.stack([items[k] for k in loss_names]).to(device)
            if opt.fusion != "none":
                gate_t = None
                if opt.offset_labels == "tile":
                    levels, wlabel, gate_t, _ = build_offset_labels_tile(t_ir, t_rgb, B, H, W, strides, opt.dilate_k)
                else:
                    levels, wlabel, _, _ = build_offset_labels(t_ir, t_rgb, B, H, W, strides, opt.dilate_k)
                ir_masks = ir_box_masks(t_ir, B, H, W, strides) if opt.gate == "pixel" else None
                l_field, l_gate = aux_losses(model.aux, levels, wlabel, ir_masks, gate_t)
            else:
                l_field = l_gate = torch.zeros((), device=device)
            model.aux = None
            loss = loss_det + opt.lam_field * l_field + opt.lam_weight * l_gate   # aux unscaled, as train_craft.py
            scaler.scale(loss).backward()
            if ni - last_opt_step >= accumulate:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema.update(model)
                last_opt_step = ni
            cur = torch.cat([items, torch.stack([l_field.detach().reshape(()), l_gate.detach().reshape(()),
                                                 loss.detach().reshape(())])])
            mloss = (mloss * i + cur) / (i + 1)
            mem = f"{torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0:.3g}G"
            pbar.set_description(("%10s" * 2 + "%10.4g" * 6) % (f"{epoch}/{epochs - 1}", mem, *mloss))
            if opt.max_batches and i + 1 >= opt.max_batches:
                break
        lr = optimizer.param_groups[1]["lr"]
        scheduler.step()
        if hasattr(criterion, "update"):
            criterion.update()                                     # E2ELoss o2m -> o2o schedule, per epoch

        ema.ema.aux = None
        final_epoch = epoch + 1 == epochs
        ap50 = ap = 0.0
        if not opt.noval or final_epoch:
            r = evaluate(ema.ema, val_loader, device, max_batches=opt.max_batches, nc=nc)
            ap50, ap = r["AP50"], r["AP50_95"]
        fi = 0.1 * ap50 + 0.9 * ap
        LOGGER.info(f"epoch {epoch}: val AP50 {ap50 * 100:.1f} AP50:95 {ap * 100:.1f} fitness {fi:.4f}")
        log.write(",".join(f"{v:.5g}" for v in [epoch, *mloss.tolist(), ap50, ap, fi, lr]) + "\n")
        log.flush()
        ckpt = {"epoch": epoch, "best_fitness": max(best_fitness, fi), "ema": deepcopy(ema.ema).half(),
                "opt": vars(opt), "date": datetime.now().isoformat()}
        torch.save(ckpt, last)
        if fi > best_fitness:
            best_fitness = fi
            torch.save(ckpt, best)
        del ckpt
    LOGGER.info(f"\n{epochs} epochs completed in {(time.time() - t0) / 3600:.3f} hours. Results in {save_dir}")
    torch.cuda.empty_cache()


def parse_opt():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/mbu_paired.yaml"))
    ap.add_argument("--cfg-u", default="yolo26s.yaml")
    ap.add_argument("--ir-weights", default="yolo26s.pt")
    ap.add_argument("--rgb-weights", default=str(ROOT.parent / "runs/yolonew/yolo26s_rgb_sa_s1/weights/best.pt"))
    ap.add_argument("--hyp", default=str(ROOT / "data/hyps/hyp.mbu.yaml"), help="augmentation hyps (v6.1 names)")
    ap.add_argument("--fusion", default="mff", choices=["mff", "none"], help="none = IR-only check (S1)")
    ap.add_argument("--gate", default="pixel", choices=["scalar", "pixel"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--lam-field", type=float, default=0.1)
    ap.add_argument("--lam-weight", type=float, default=1.0)
    ap.add_argument("--offset-labels", default="image", choices=["image", "tile"])
    ap.add_argument("--dilate-k", type=int, default=5)
    # Ultralytics 8.4 defaults
    ap.add_argument("--box", type=float, default=7.5)
    ap.add_argument("--cls", type=float, default=0.5)
    ap.add_argument("--dfl", type=float, default=1.5)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=0.0005)
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--fliplr", type=float, default=0.5)
    ap.add_argument("--close-mosaic", type=int, default=10)
    # jitter (E6)
    ap.add_argument("--ir-jitter", action="store_true")
    ap.add_argument("--spot", action="store_true", help="SPOT-Align: saliency offset prior + match score into the gate")
    ap.add_argument("--jitter-p-global", type=float, default=0.5)
    ap.add_argument("--jitter-p-box", type=float, default=0.3)
    ap.add_argument("--jitter-off-last", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cache", default="ram")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="")
    ap.add_argument("--project", default=str(ROOT.parent / "runs"))
    ap.add_argument("--name", default="craft26_e6")
    ap.add_argument("--exist-ok", action="store_true")
    ap.add_argument("--noval", action="store_true")
    ap.add_argument("--max-batches", type=int, default=0, help="smoke test: N batches per epoch / val")
    return ap.parse_args()


if __name__ == "__main__":
    train(parse_opt())
