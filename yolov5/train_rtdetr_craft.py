"""
CRAFT on RT-DETR-l (transformer detector). Same idea as train_craft_u.py (YOLO) and train_frcnn_craft.py (Faster R-CNN).

IR branch  = Ultralytics RT-DETR-l (HGNetv2 backbone -> AIFI + CCFM neck -> RTDETRDecoder), COCO weights rtdetr-l.pt.
RGB branch = RT-DETR-l backbone layers 0-9 from a Stage-1 RGB-only RT-DETR (this script with --fusion none on RGB data),
             frozen.
Fusion     = the same CRAFTBlock (TA warp -> pixel gate -> MFF) on the three backbone outputs the neck reads:
             layer 3 (P3, stride 8, 512 ch), layer 7 (P4, stride 16, 1024 ch), layer 9 (P5, stride 32, 2048 ch).
             The IR backbone itself runs on unfused features; only the neck reads the fused ones (as in CRAFT-U).
Loss       = RT-DETR loss (VFL + L1 + GIoU, all decoder layers + encoder + denoising) + lam_field * field + lam_weight * gate.
Recipe     = train_craft_u.py: paired IR+RGB loader (mosaic, fliplr 0.5, close_mosaic 10), AdamW 'auto' (lr 0.002),
             warmup 3 epochs, EMA, AMP, grad clip 10, 80 epochs, img 320, nominal batch 64, best.pt by
             0.1*AP50 + 0.9*AP50:95 on val. Test scoring = eval_craft_u.py / eval_mbudet_attributes.score (IR labels).

Three runs, one after another:
  1. Stage 1 (RGB only):  --fusion none --stage1-rgb                                      --name rtdetr_rgb_sa_s1
  2. IR only (control):   --fusion none [--ir-jitter]                                     --name rtdetr_ir_s1
  3. CRAFT:               --rgb-weights runs/rtdetr_rgb_sa_s1/weights/best.pt --ir-jitter  --name rtdetr_craft_s1
After training, best.pt is tested on the test split and written to <project>/eval/<name>_attributes.json.
Smoke test: add --epochs 1 --max-batches 5.
"""
import argparse
import json
import math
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
from torch.optim import lr_scheduler
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
for p in (str(ROOT), str(ROOT.parent), "/home/elsas/yolonew_pkgs"):
    if p not in sys.path:
        sys.path.append(p)

from ultralytics.models.utils.loss import RTDETRDetectionLoss  # noqa: E402
from ultralytics.nn.tasks import RTDETRDetectionModel  # noqa: E402

from craft_modules import CRAFTBlock, ir_jitter  # noqa: E402
from eval_mbudet_attributes import ATTRS, SIZES, score  # noqa: E402
from paired_datasets import InfiniteDataLoader, PairedDataset, create_paired_dataloader  # noqa: E402
from train_craft import aux_losses, build_offset_labels, ir_box_masks  # noqa: E402
from train_craft_u import build_optimizer  # noqa: E402
from utils.general import LOGGER, check_dataset, colorstr, increment_path, init_seeds, scale_coords, xywh2xyxy  # noqa: E402
from utils.torch_utils import ModelEMA, select_device  # noqa: E402

TMM_LAYERS = (3, 7, 9)      # backbone outputs read by the neck (layers 19, 14 and 10 of rtdetr-l.yaml)
STRIDES = [8, 16, 32]
FP32_FROM = 10              # AMP only in the backbone (layers 0-9); neck, transformer encoder and decoder run in fp32


def to_fp32(v):
    return [t.float() for t in v] if isinstance(v, (list, tuple)) else v.float()


def repair_bn(model, ref):
    """Replace non-finite BatchNorm running stats in model by those of ref (the EMA model, not yet updated).
    Returns how many BN layers were repaired."""
    n = 0
    refm = dict(ref.named_modules())
    for name, mod in model.named_modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm) and mod.running_mean is not None:
            if not (torch.isfinite(mod.running_mean).all() and torch.isfinite(mod.running_var).all()):
                mod.running_mean.copy_(refm[name].running_mean)
                mod.running_var.copy_(refm[name].running_var)
                n += 1
    return n


def tload(path):
    """torch.load that also works on torch >= 2.6 (Ultralytics checkpoints are full pickles)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class CRAFTRTDETR(nn.Module):
    def __init__(self, cfg="rtdetr-l.yaml", nc=1, gate="pixel", fusion="mff"):
        super().__init__()
        self.ir = RTDETRDetectionModel(cfg, nc=nc, verbose=False)
        self.fusion, self.gate = fusion, gate
        self.rgb_frozen = False
        self.aux = None
        if fusion != "none":
            rgb = RTDETRDetectionModel(cfg, nc=nc, verbose=False)
            self.rgb = nn.ModuleList(list(rgb.model)[:max(TMM_LAYERS) + 1])
            chs = [self._out_ch(self.ir.model[i]) for i in TMM_LAYERS]
            self.tmm = nn.ModuleList(CRAFTBlock(c, gate=gate, fusion="mff") for c in chs)
        self.names = {0: "uav"}

    @staticmethod
    def _out_ch(m):          # HGBlock: ec (excitation conv) gives the output channels
        return m.ec.conv.out_channels

    # ---------------------------------------------------------------- weights
    @staticmethod
    def _state_dict(ck):
        m = ck.get("ema") or ck["model"]
        return m.float().state_dict()

    def load_ir(self, path):
        """COCO rtdetr-l.pt (keys model.*) or one of our checkpoints (keys ir.model.*); mismatched shapes skipped."""
        if not Path(path).exists():
            from ultralytics.utils.downloads import attempt_download_asset
            path = attempt_download_asset(Path(path).name)       # e.g. rtdetr-l.pt from the Ultralytics release
        src = self._state_dict(tload(path))
        src = {k[3:] if k.startswith("ir.") else k: v for k, v in src.items()}
        dst = self.ir.state_dict()
        ok = {k: v for k, v in src.items() if k in dst and v.shape == dst[k].shape}
        self.ir.load_state_dict(ok, strict=False)
        return len(ok), len(dst)

    def load_rgb_backbone(self, path):
        """Stage-1 RGB RT-DETR: from our checkpoint (ir.model.0-9.*) or an Ultralytics one (model.0-9.*)."""
        src = self._state_dict(tload(path))
        n = len(self.rgb)
        new = {}
        for k, v in src.items():
            k2 = k[3:] if k.startswith("ir.") else k
            if k2.startswith("model.") and int(k2.split(".")[1]) < n:
                new[k2[len("model."):]] = v
        self.rgb.load_state_dict(new, strict=True)
        return len(new)

    def freeze_rgb(self):
        for p in self.rgb.parameters():
            p.requires_grad_(False)
        self.rgb_frozen = True
        self.rgb.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.rgb_frozen:
            self.rgb.eval()
        return self

    # ---------------------------------------------------------------- forward
    def _run_rgb(self, x):
        y, feats = [], {}
        for i, m in enumerate(self.rgb):
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x)
            if i in TMM_LAYERS:
                feats[i] = x
        return feats

    def forward(self, x, batch=None):
        """x (B, 6, H, W) = [IR | RGB]. Training: raw decoder outputs (for the loss). Eval: ((B, 300, 6) cxcywh-norm
        score cls, raw)."""
        f_rgb = None
        if self.fusion != "none":
            if self.rgb_frozen:
                with torch.no_grad():
                    f_rgb = self._run_rgb(x[:, 3:])
            else:
                f_rgb = self._run_rgb(x[:, 3:])
        imgs = x
        x = x[:, :3]
        y, aux = [], []
        for m in self.ir.model[:-1]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if m.i >= FP32_FROM:
                # fp16 overflows here gave inf BatchNorm statistics (val AP 0) and, when they came at every step, drove
                # the GradScaler to 0 and the weights to NaN (rtdetr_ir_s1, epoch 22)
                with torch.autocast(device_type=imgs.device.type, enabled=False):
                    x = m(to_fp32(x))
            else:
                x = m(x)
            if f_rgb is not None and m.i in TMM_LAYERS:
                k = TMM_LAYERS.index(m.i)
                with torch.autocast(device_type=x.device.type, enabled=False):
                    fused, phi, w = self.tmm[k](f_rgb[m.i].float(), x.float())
                aux.append((phi, w))
                y.append(fused)                  # the neck reads the fused feature ...
                if m.i == TMM_LAYERS[-1]:
                    x = fused                    # ... and layer 10 reads -1 right after layer 9
            else:
                y.append(x if m.i in self.ir.save else None)
        self.aux = aux
        head = self.ir.model[-1]
        with torch.autocast(device_type=imgs.device.type, enabled=False):
            return head(to_fp32([y[j] for j in head.f]), batch)


def rtdetr_loss(criterion, preds, targets):
    """Same as RTDETRDetectionModel.loss (Ultralytics 8.4)."""
    dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta = preds
    if dn_meta is None:
        dn_bboxes = dn_scores = None
    else:
        dn_bboxes, dec_bboxes = torch.split(dec_bboxes, dn_meta["dn_num_split"], dim=2)
        dn_scores, dec_scores = torch.split(dec_scores, dn_meta["dn_num_split"], dim=2)
    dec_bboxes = torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes])
    dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores])
    loss = criterion((dec_bboxes, dec_scores), targets, dn_bboxes=dn_bboxes, dn_scores=dn_scores, dn_meta=dn_meta)
    items = torch.stack([loss["loss_giou"].detach(), loss["loss_class"].detach(), loss["loss_bbox"].detach()])
    return sum(loss.values()), items


def make_targets(t, B):
    """Paired-loader labels (img, cls, xc, yc, w, h normalised) -> RT-DETR target dict."""
    bi = t[:, 0].long()
    return {"cls": t[:, 1].long(), "bboxes": t[:, 2:6], "batch_idx": bi,
            "gt_groups": [int((bi == i).sum()) for i in range(B)]}


@torch.no_grad()
def predict(model, loader, device, max_batches=0):
    """List of dict(seq, pred (n,6) xyxy conf cls in original pixels, gt (m,5) cls xyxy), as eval_craft_u.predict.
    RT-DETR needs no NMS: the decoder's top-300 (query, class) pairs are kept, conf > 0.001."""
    was_training = model.training
    model.eval()
    images = []
    for bi, (im, t_ir, paths, shapes) in enumerate(loader):
        im = im.to(device).float() / 255
        t_ir = t_ir.to(device)
        nb, _, h, w = im.shape
        out = model(im)[0].float()                              # (B, 300, 6): cx cy w h (0-1), score, cls
        model.aux = None
        if out.shape[-1] == 5:                                  # older Ultralytics: cx cy w h score (1 class, no cls)
            out = torch.cat([out, torch.zeros_like(out[..., :1])], -1)
        t = t_ir.clone()
        t[:, 2:] *= torch.tensor([w, h, w, h], device=device)
        for si in range(nb):
            o = out[si]
            o = o[o[:, 4] > 0.001]
            box = xywh2xyxy(o[:, :4] * torch.tensor([w, h, w, h], device=device))
            predn = torch.cat([box, o[:, 4:6]], 1)
            scale_coords(im[si].shape[1:], predn[:, :4], shapes[si][0], shapes[si][1])
            labels = t[t[:, 0] == si, 1:]
            tbox = xywh2xyxy(labels[:, 1:5])
            scale_coords(im[si].shape[1:], tbox, shapes[si][0], shapes[si][1])
            images.append(dict(seq=Path(paths[si]).stem.rsplit("_", 1)[0], pred=predn.cpu(),
                               gt=torch.cat((labels[:, 0:1], tbox), 1).cpu()))
        if max_batches and bi + 1 >= max_batches:
            break
    model.train(was_training)
    return images


def test(model, data_dict, swap, opt, device, out_json):
    loader = create_paired_dataloader(data_dict["test"], opt.imgsz, opt.batch_size * 2, 32, hyp=None, rect=True,
                                      pad=0.5, workers=opt.workers, train=False, rgb_swap=swap,
                                      prefix=colorstr("test: "))[0]
    images = predict(model, loader, device, max_batches=opt.max_batches)
    res = {"Overall": score(images)}
    for k, band in SIZES.items():
        res[k] = score(images, band)
    if opt.attrs and Path(opt.attrs).exists():
        seq_attrs = json.load(open(opt.attrs))
        for k in ATTRS:
            res[k] = score([d for d in images if k in seq_attrs.get(d["seq"], [])])
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(results=res, weights=str(opt.weights_used), params=vars(opt)), open(out_json, "w"), indent=1,
              default=str)
    o = res["Overall"]
    g = lambda k: "n/a" if res.get(k) is None else f"{res[k]['AP50'] * 100:.1f}"  # noqa: E731
    LOGGER.info(f"{opt.name}  AP50 {o['AP50'] * 100:.1f}  AP75 {o['AP75'] * 100:.1f}  AP50:95 {o['AP50_95'] * 100:.1f}"
                f"  Small {g('Small')}  TC-HARD {g('TC-HARD')}  R {o['R'] * 100:.1f}  -> {out_json}")


def train(opt):
    device = select_device(opt.device, batch_size=opt.batch_size)
    save_dir = Path(increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok))
    w = save_dir / "weights"
    w.mkdir(parents=True, exist_ok=True)
    last, best = w / "last.pt", w / "best.pt"
    hyp = yaml.safe_load(open(opt.hyp))
    hyp["fliplr"] = opt.fliplr
    yaml.safe_dump(hyp, open(save_dir / "hyp.yaml", "w"), sort_keys=False)
    yaml.safe_dump(vars(opt), open(save_dir / "opt.yaml", "w"), sort_keys=False)
    init_seeds(opt.seed)
    data_dict = check_dataset(opt.data)
    nc = int(data_dict["nc"])
    if opt.stage1_rgb:          # Stage 1: train and test on the RGB images with the RGB labels (same yaml)
        ir_p, rgb_p = Path(data_dict["path"]), Path(data_dict["rgb_path"])       # Path: also right on Windows
        for k in ("train", "val", "test"):
            data_dict[k] = str(rgb_p / Path(data_dict[k]).relative_to(ir_p))
        data_dict["path"] = str(rgb_p)
        # the paired loader needs a second image per sample; the IR image is loaded but not used (--fusion none)
        swap = ("/" + rgb_p.name + "/", "/" + ir_p.name + "/")
        LOGGER.info(f"Stage 1 (RGB only): {data_dict['train']}")
    else:
        swap = ("/" + Path(data_dict["path"]).name + "/", "/" + Path(data_dict["rgb_path"]).name + "/")

    model = CRAFTRTDETR(opt.cfg, nc=nc, gate=opt.gate, fusion=opt.fusion)
    n_ok, n_all = model.load_ir(opt.ir_weights)
    LOGGER.info(f"IR RT-DETR: loaded {n_ok}/{n_all} tensors from {opt.ir_weights}")
    if opt.fusion != "none":
        n = model.load_rgb_backbone(opt.rgb_weights)
        model.freeze_rgb()
        LOGGER.info(f"RGB backbone: {n} tensors from {opt.rgb_weights}, frozen")
    model = model.to(device)
    criterion = RTDETRDetectionLoss(nc=nc, use_vfl=True)
    n_p = sum(p.numel() for p in model.parameters())
    n_t = sum(p.numel() for p in model.parameters() if p.requires_grad)
    LOGGER.info(f"CRAFT-RTDETR fusion={opt.fusion} gate={opt.gate} ir_jitter={opt.ir_jitter} seed={opt.seed} "
                f"params {n_p / 1e6:.2f}M (trainable {n_t / 1e6:.2f}M)")
    imgsz, batch_size, epochs = opt.imgsz, opt.batch_size, opt.epochs

    _, dataset = create_paired_dataloader(data_dict["train"], imgsz, batch_size, 32, hyp=hyp, augment=True,
                                          cache=opt.cache, workers=0, shuffle=True, train=True, rgb_swap=swap,
                                          prefix=colorstr("train: "))
    mk = lambda: InfiniteDataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=opt.workers,  # noqa
                                    pin_memory=True, collate_fn=PairedDataset.collate_train)
    train_loader = mk()
    val_loader = create_paired_dataloader(data_dict["val"], imgsz, batch_size * 2, 32, hyp=hyp, cache=opt.cache,
                                          rect=True, workers=opt.workers, pad=0.5, train=False, rgb_swap=swap,
                                          prefix=colorstr("val: "))[0]
    nb = len(train_loader)

    nbs = 64
    accumulate = max(round(nbs / batch_size), 1)
    decay = opt.weight_decay * batch_size * accumulate / nbs
    lr0 = opt.lr if opt.lr > 0 else round(0.002 * 5 / (4 + nc), 6)       # Ultralytics 'auto' (AdamW)
    optimizer = build_optimizer(model, lr0, 0.9, decay)
    lf = lambda x: max(1 - x / epochs, 0) * (1.0 - opt.lrf) + opt.lrf  # noqa: E731
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    ema = ModelEMA(model)
    nw = round(opt.warmup_epochs * nb)
    last_opt_step, best_fitness = -1, -1.0
    n_bn_fix = 0
    scaler = amp.GradScaler(enabled=device.type != "cpu")
    log = open(save_dir / "results.csv", "w")
    log.write("epoch,giou,cls,l1,det_total,field,gate,total,val_AP50,val_AP50-95,fitness,lr\n")
    LOGGER.info(f"Image size {imgsz}, {nb} batches/epoch, warmup {nw} it, accumulate {accumulate}, lr0 {lr0}, "
                f"lam_field={opt.lam_field}, lam_weight={opt.lam_weight}\nLogging to {save_dir}")
    t0 = time.time()
    for epoch in range(epochs):
        if opt.close_mosaic and epoch == epochs - opt.close_mosaic:
            LOGGER.info("Closing dataloader mosaic")
            dataset.mosaic = False
            del train_loader
            train_loader = mk()
        model.train()
        mloss = torch.zeros(7, device=device)
        pbar = tqdm(enumerate(train_loader), total=nb, bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}")
        optimizer.zero_grad()
        for i, (imgs, t_ir, t_rgb, paths, _) in pbar:
            ni = i + nb * epoch
            imgs = imgs.to(device, non_blocking=True).float() / 255
            t_ir, t_rgb = t_ir.to(device), t_rgb.to(device)
            if opt.ir_jitter:
                imgs = ir_jitter(imgs, t_ir, opt.jitter_p_global, opt.jitter_p_box)
            B, _, H, W = imgs.shape
            if ni <= nw:
                accumulate = max(1, int(np.interp(ni, [0, nw], [1, nbs / batch_size]).round()))
                for x in optimizer.param_groups:
                    x["lr"] = float(np.interp(ni, [0, nw], [0.0, x["initial_lr"] * lf(epoch)]))
            targets = make_targets(t_ir, B)
            with amp.autocast(enabled=device.type != "cpu"):
                preds = model(imgs, targets)
            loss_det, items = rtdetr_loss(criterion, [p.float() if torch.is_tensor(p) else p for p in preds], targets)
            if opt.fusion != "none":
                levels, wlabel, _, _ = build_offset_labels(t_ir, t_rgb, B, H, W, STRIDES, opt.dilate_k)
                ir_masks = ir_box_masks(t_ir, B, H, W, STRIDES) if opt.gate == "pixel" else None
                l_field, l_gate = aux_losses(model.aux, levels, wlabel, ir_masks)
            else:
                l_field = l_gate = torch.zeros((), device=device)
            model.aux = None
            loss = loss_det + opt.lam_field * l_field + opt.lam_weight * l_gate
            scaler.scale(loss).backward()
            with torch.no_grad():
                nfix = repair_bn(model, ema.ema)          # safety net: never let inf/NaN BN stats into the EMA
            if nfix:
                n_bn_fix += nfix
                LOGGER.info(f"WARNING: repaired non-finite BatchNorm stats in {nfix} layers (epoch {epoch}, batch {i})")
            if ni - last_opt_step >= accumulate:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                if scaler.is_enabled() and scaler.get_scale() < 1e-3:   # at 0 the next step would write NaN weights
                    raise SystemExit(f"STOPPED: training collapsed (every step overflows) at epoch {epoch}, batch {i}")
                optimizer.zero_grad()
                ema.update(model)
                last_opt_step = ni
            cur = torch.cat([items.to(device), torch.stack([loss_det.detach(), l_field.detach().reshape(()),
                                                            l_gate.detach().reshape(()), loss.detach()])])
            mloss = (mloss * i + cur) / (i + 1)
            mem = f"{torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0:.3g}G"
            pbar.set_description(("%10s" * 2 + "%10.4g" * 7) % (f"{epoch}/{epochs - 1}", mem, *mloss))
            if opt.max_batches and i + 1 >= opt.max_batches:
                break
        lr = optimizer.param_groups[1]["lr"]
        scheduler.step()

        ema.ema.aux = None
        ap50 = ap = 0.0
        if not opt.noval or epoch + 1 == epochs:
            images = predict(ema.ema, val_loader, device, max_batches=opt.max_batches)
            r = score(images)
            ap50, ap = (r["AP50"], r["AP50_95"]) if r else (0.0, 0.0)
        fi = 0.1 * ap50 + 0.9 * ap
        LOGGER.info(f"epoch {epoch}: det {mloss[3]:.3f} field {mloss[4]:.4f} gate {mloss[5]:.4f}  "
                    f"val AP50 {ap50 * 100:.1f} AP50:95 {ap * 100:.1f} fitness {fi:.4f}")
        log.write(",".join(f"{v:.5g}" for v in [epoch, *mloss.tolist(), ap50, ap, fi, lr]) + "\n")
        log.flush()
        ckpt = {"epoch": epoch, "best_fitness": max(best_fitness, fi), "ema": deepcopy(ema.ema).half(),
                "opt": vars(opt), "date": datetime.now().isoformat()}
        torch.save(ckpt, last)
        if fi > best_fitness:
            best_fitness = fi
            torch.save(ckpt, best)
        del ckpt
    LOGGER.info(f"BatchNorm repairs during training: {n_bn_fix}")
    LOGGER.info(f"\n{epochs} epochs completed in {(time.time() - t0) / 3600:.3f} hours. Results in {save_dir}")

    # test with best.pt
    ck = tload(best)
    LOGGER.info(f"test with best.pt (epoch {ck['epoch']})")
    tm = ck["ema"].float().to(device).eval()
    opt.weights_used = best
    test(tm, data_dict, swap, opt, device, str(Path(opt.project) / "eval" / f"{opt.name}_attributes.json"))


def parse_opt():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/mbu_paired.yaml"))
    ap.add_argument("--cfg", default="rtdetr-l.yaml")
    ap.add_argument("--ir-weights", default="/home/elsas/craft_mbu/yolonew/rtdetr-l.pt",
                    help="COCO rtdetr-l.pt (Ultralytics downloads it if you pass just 'rtdetr-l.pt' and it is missing)")
    ap.add_argument("--rgb-weights", default="", help="Stage-1 RGB RT-DETR best.pt (needed unless --fusion none)")
    ap.add_argument("--hyp", default=str(ROOT / "data/hyps/hyp.mbu.yaml"))
    ap.add_argument("--attrs", default="/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/test.json")
    ap.add_argument("--fusion", default="mff", choices=["mff", "none"], help="none = single-branch RT-DETR")
    ap.add_argument("--stage1-rgb", action="store_true", help="Stage 1: RGB-only RT-DETR on rgb_path (use with --fusion none)")
    ap.add_argument("--gate", default="pixel", choices=["scalar", "pixel"])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--lr", type=float, default=0, help="0 = Ultralytics 'auto' (0.002 for 1 class)")
    ap.add_argument("--lam-field", type=float, default=0.1)
    ap.add_argument("--lam-weight", type=float, default=1.0)
    ap.add_argument("--dilate-k", type=int, default=5)
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=0.0005)
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--fliplr", type=float, default=0.5)
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--ir-jitter", action="store_true")
    ap.add_argument("--jitter-p-global", type=float, default=0.5)
    ap.add_argument("--jitter-p-box", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cache", default="ram")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", default="")
    ap.add_argument("--project", default=str(ROOT.parent / "runs"))
    ap.add_argument("--name", default="rtdetr_craft_s1")
    ap.add_argument("--exist-ok", action="store_true")
    ap.add_argument("--noval", action="store_true")
    ap.add_argument("--max-batches", type=int, default=0, help="smoke test: N batches per epoch / val / test")
    opt = ap.parse_args()
    if opt.fusion != "none" and not opt.rgb_weights:
        ap.error("--rgb-weights (Stage-1 RGB RT-DETR) is needed unless --fusion none")
    if opt.stage1_rgb and opt.fusion != "none":
        ap.error("--stage1-rgb needs --fusion none")
    return opt


if __name__ == "__main__":
    train(parse_opt())
