"""CRAFT on Faster R-CNN (ResNet-50 FPN v2): does CRAFT's gain carry over to a two-stage detector?

IR branch  = the same COCO Faster R-CNN as train_frcnn.py (IR-only baseline), trainable.
RGB branch = ResNet-50 body of the Stage-1 RGB-only Faster R-CNN (train_frcnn.py --root <MBU>/rgb_sa), frozen.
Fusion     = the SAME CRAFTBlock (TA -> pixel gate -> MFF) on the ResNet C3 / C4 / C5 outputs (layer2/3/4,
             stride 8 / 16 / 32, 512 / 1024 / 2048 ch); the FPN reads the fused features (as the YOLO neck does).
Losses     = Faster R-CNN losses + 0.1 * field loss + 1.0 * gate loss, with the same offset labels, gate labels and
             IR jitter code as CRAFT-U (train_craft.py / craft_modules.py). --gate scalar gives the MBUDet-style gate.
Everything else (input size, anchors, optimiser, schedule, val, scoring) is identical to train_frcnn.py.

  python train_frcnn_craft.py --root <MBU>/ir --rgb-root <MBU>/rgb_sa --rgb-weights <stage1 best.pt> \
      --attrs <test.json> --ir-jitter --name frcnn_craft_s1
"""
import argparse, glob, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.append(p)
from craft_modules import CRAFTBlock, ir_jitter  # noqa: E402
from eval_mbudet_attributes import ATTRS, SIZES, score  # noqa: E402
from train_craft import aux_losses, build_offset_labels, ir_box_masks  # noqa: E402
from train_frcnn import build_model, collate  # noqa: E402

FUSE_KEYS = ("1", "2", "3")          # IntermediateLayerGetter outputs of layer2 / layer3 / layer4
FUSE_CH = (512, 1024, 2048)
STRIDES = [8, 16, 32]


def read_boxes(lf, w, h):
    rows = [list(map(float, l.split()[:5])) for l in open(lf) if l.strip()] if os.path.exists(lf) else []
    return torch.tensor([[(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]
                         for _, xc, yc, bw, bh in rows], dtype=torch.float32).reshape(-1, 4)


class PairedFolder(torch.utils.data.Dataset):
    """IR + RGB frame pair with both label sets. <root>/images/<split>/x.jpg <-> <rgb_root>/images/<split>/x.jpg."""

    def __init__(self, root, rgb_root, split, train=False):
        self.root, self.rgb_root, self.split, self.train = root, rgb_root, split, train
        self.imgs = sorted(glob.glob(os.path.join(root, "images", split, "*.jpg")))
        assert self.imgs, f"no images in {os.path.join(root, 'images', split)}"
        miss = [p for p in self.imgs if not os.path.exists(self._rgb(p))]
        assert not miss, f"{len(miss)} IR frames have no RGB frame, e.g. {self._rgb(miss[0])}"

    def _rgb(self, p):
        return os.path.join(self.rgb_root, "images", self.split, os.path.basename(p))

    def _lab(self, root, p):
        return os.path.join(root, "labels", self.split, os.path.basename(p)[:-4] + ".txt")

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        p = self.imgs[i]
        ir, rgb = Image.open(p).convert("RGB"), Image.open(self._rgb(p)).convert("RGB")
        assert ir.size == rgb.size, (p, ir.size, rgb.size)
        w, h = ir.size
        b_ir, b_rgb = read_boxes(self._lab(self.root, p), w, h), read_boxes(self._lab(self.rgb_root, p), w, h)
        t = torch.cat([TF.pil_to_tensor(ir), TF.pil_to_tensor(rgb)], 0)  # (6, H, W) uint8 = [IR | RGB]; /255 on the GPU
        # (uint8 keeps the worker -> main shared-memory traffic 4x smaller than float; /dev/shm can be small)
        if self.train and random.random() < 0.5:
            t = t.flip(-1)
            fl = lambda b: torch.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], 1) if len(b) else b  # noqa: E731
            b_ir, b_rgb = fl(b_ir), fl(b_rgb)
        target = dict(boxes=b_ir, labels=torch.ones(len(b_ir), dtype=torch.int64), rgb_boxes=b_rgb)
        seq = os.path.basename(p)[:-4].rsplit("_", 1)[0]
        return t, target, seq


def to_norm(boxes_list, H, W):
    """list of (n,4) xyxy px boxes (one per image) -> (N,6) [img, cls, xc, yc, w, h] normalised to (H, W)."""
    rows = []
    for b, bx in enumerate(boxes_list):
        if len(bx):
            xc, yc = (bx[:, 0] + bx[:, 2]) / 2 / W, (bx[:, 1] + bx[:, 3]) / 2 / H
            bw, bh = (bx[:, 2] - bx[:, 0]) / W, (bx[:, 3] - bx[:, 1]) / H
            rows.append(torch.stack([torch.full_like(xc, b), torch.zeros_like(xc), xc, yc, bw, bh], 1))
    return torch.cat(rows) if rows else torch.zeros(0, 6, device=boxes_list[0].device if boxes_list else "cpu")


class CRAFTFRCNN(nn.Module):
    def __init__(self, imgsz, gate="pixel", residual=False):
        super().__init__()
        self.det = build_model(imgsz)                         # IR Faster R-CNN, COCO weights
        self.rgb = build_model(imgsz, pretrained=False).backbone.body   # replaced by Stage-1 weights
        self.tmm = nn.ModuleList(CRAFTBlock(c, gate=gate, fusion="mff") for c in FUSE_CH)
        self.aux, self.rgb_frozen = None, False
        # --residual (Fix B): fused = f_ir + gamma * CRAFTBlock(...), gamma per channel, starting at 0, so training
        # starts from the plain IR detector and the COCO FPN first sees unchanged IR features.
        self.gamma = nn.ParameterList(nn.Parameter(torch.zeros(1, c, 1, 1)) for c in FUSE_CH) if residual else None

    def load_rgb(self, ckpt):
        sd = torch.load(ckpt, map_location="cpu")["model"]
        new = {k[len("backbone.body."):]: v for k, v in sd.items() if k.startswith("backbone.body.")}
        self.rgb.load_state_dict(new, strict=True)
        for p in self.rgb.parameters():
            p.requires_grad_(False)
        self.rgb_frozen = True
        self.rgb.eval()
        return len(new)

    def train(self, mode=True):
        super().train(mode)
        if self.rgb_frozen:
            self.rgb.eval()
        return self

    def forward(self, ims, targets=None):
        """ims: list of (6,H,W) [IR | RGB] in [0,1]. targets: list of dicts (boxes, labels, rgb_boxes) or None.
        Mirrors torchvision GeneralizedRCNN.forward with the CRAFT blocks between the ResNet body and the FPN.
        Training: returns (loss dict, t_ir, t_rgb, H, W) for the CRAFT aux losses; eval: detections."""
        det = self.det
        orig = [im.shape[-2:] for im in ims]
        ir_t = [dict(boxes=t["boxes"], labels=t["labels"]) for t in targets] if targets is not None else None
        rgb_t = [dict(boxes=t["rgb_boxes"], labels=torch.ones(len(t["rgb_boxes"]), dtype=torch.int64,
                                                               device=t["rgb_boxes"].device)) for t in targets] \
            if targets is not None else None
        il_ir, ir_t = det.transform([im[:3] for im in ims], ir_t)      # same resize + pad for both modalities
        il_rgb, rgb_t = det.transform([im[3:] for im in ims], rgb_t)
        assert il_ir.tensors.shape == il_rgb.tensors.shape
        feats = det.backbone.body(il_ir.tensors)
        with torch.set_grad_enabled(not self.rgb_frozen and torch.is_grad_enabled()):
            f_rgb = self.rgb(il_rgb.tensors)
        aux = []
        for i, (k, blk) in enumerate(zip(FUSE_KEYS, self.tmm)):
            fused, phi, w = blk(f_rgb[k], feats[k])
            feats[k] = fused if self.gamma is None else feats[k] + self.gamma[i] * fused
            aux.append((phi, w))
        self.aux = aux
        features = det.backbone.fpn(feats)
        proposals, rpn_losses = det.rpn(il_ir, features, ir_t)
        detections, roi_losses = det.roi_heads(features, proposals, il_ir.image_sizes, ir_t)
        if self.training:
            H, W = il_ir.tensors.shape[-2:]
            t_ir = to_norm([t["boxes"] for t in ir_t], H, W)
            t_rgb = to_norm([t["boxes"] for t in rgb_t], H, W)
            return {**rpn_losses, **roi_losses}, t_ir, t_rgb, H, W
        return det.transform.postprocess(detections, il_ir.image_sizes, orig)


@torch.no_grad()
def predict(model, loader, device, max_batches=0):
    model.eval()
    out = []
    for bi, (ims, tgts, seqs) in enumerate(loader):
        res = model([x.to(device).float() / 255 for x in ims])
        for r, t, s in zip(res, tgts, seqs):
            pred = torch.cat([r["boxes"].float().cpu(), r["scores"].float().cpu()[:, None],
                              torch.zeros(len(r["boxes"]), 1)], 1)
            gt = torch.cat([torch.zeros(len(t["boxes"]), 1), t["boxes"]], 1)      # IR labels
            out.append(dict(seq=s, pred=pred, gt=gt))
        if max_batches and bi + 1 >= max_batches:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="IR folder with images/ and labels/, e.g. MBU/ir")
    ap.add_argument("--rgb-root", required=True, help="RGB folder with images/ and labels/, e.g. MBU/rgb_sa")
    ap.add_argument("--rgb-weights", default="", help="Stage-1 RGB-only Faster R-CNN best.pt (train_frcnn.py)")
    ap.add_argument("--attrs", default="", help="Anti-UAV300 test attribute json (for TC-HARD etc.)")
    ap.add_argument("--gate", default="pixel", choices=["pixel", "scalar"])
    ap.add_argument("--residual", action="store_true", help="Fix B: fused = IR + gamma*CRAFT, gamma starts at 0")
    ap.add_argument("--ir-jitter", action="store_true", help="IR jitter augmentation (final CRAFT recipe)")
    ap.add_argument("--lam-field", type=float, default=0.1)
    ap.add_argument("--lam-weight", type=float, default=1.0)
    ap.add_argument("--dilate-k", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--max-batches", type=int, default=0, help="smoke test: batches per epoch / eval")
    ap.add_argument("--project", default=str(ROOT.parent / "runs"))
    ap.add_argument("--name", default="frcnn_craft_s1")
    ap.add_argument("--eval-only", action="store_true")
    opt = ap.parse_args()

    random.seed(opt.seed); np.random.seed(opt.seed); torch.manual_seed(opt.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    save = Path(opt.project) / opt.name
    (save / "weights").mkdir(parents=True, exist_ok=True)
    json.dump(vars(opt), open(save / "opt.json", "w"), indent=1)
    mk = lambda split, train, bs: torch.utils.data.DataLoader(  # noqa: E731
        PairedFolder(opt.root, opt.rgb_root, split, train), batch_size=bs, shuffle=train, num_workers=opt.workers,
        collate_fn=collate, pin_memory=True, persistent_workers=opt.workers > 0)
    val_loader = mk("val", False, opt.batch_size)
    model = CRAFTFRCNN(opt.imgsz, gate=opt.gate, residual=opt.residual)
    if not opt.eval_only:
        assert opt.rgb_weights and os.path.exists(opt.rgb_weights), "--rgb-weights (Stage-1 RGB best.pt) is required"
        n = model.load_rgb(opt.rgb_weights)
        print(f"RGB ResNet-50 body: {n} tensors from {opt.rgb_weights}, frozen", flush=True)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"CRAFT Faster R-CNN R50-FPN v2: {n_params / 1e6:.2f} M params ({n_train / 1e6:.2f} M trainable), "
          f"gate {opt.gate}, ir_jitter {opt.ir_jitter}, residual {opt.residual}, lam_field {opt.lam_field}, lam_weight {opt.lam_weight}, imgsz {opt.imgsz}", flush=True)

    if not opt.eval_only:
        train_loader = mk("train", True, opt.batch_size)
        params = [p for p in model.parameters() if p.requires_grad]
        optim = torch.optim.SGD(params, lr=opt.lr, momentum=0.9, weight_decay=1e-4)
        nb = len(train_loader) if not opt.max_batches else min(opt.max_batches, len(train_loader))
        total, warm = opt.epochs * nb, nb
        lr_at = lambda it: opt.lr * (it / warm if it < warm else  # noqa: E731
                                     0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm))) * 0.99 + 0.01)
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
        log = open(save / "results.csv", "w")
        log.write("epoch,loss,loss_cls,loss_box,loss_obj,loss_rpn_box,field,gate,val_AP50,val_AP50-95,fitness,lr\n")
        best, it = -1.0, 0
        for ep in range(opt.epochs):
            model.train()
            t0, agg = time.time(), np.zeros(7)
            for bi, (ims, tgts, _) in enumerate(train_loader):
                if bi >= nb:
                    break
                for g in optim.param_groups:
                    g["lr"] = lr_at(it)
                ims = [x.to(device, non_blocking=True).float() / 255 for x in ims]
                tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
                if opt.ir_jitter:      # all MBU frames are 640x512, so the batch stacks at full resolution
                    x6 = torch.stack(ims)
                    H0, W0 = x6.shape[-2:]
                    x6 = ir_jitter(x6, to_norm([t["boxes"] for t in tgts], H0, W0), 0.5, 0.3)
                    ims = list(x6)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    ld, t_ir, t_rgb, H, W = model(ims, tgts)
                    loss_det = sum(ld.values())
                levels, wlabel, _, _ = build_offset_labels(t_ir, t_rgb, len(ims), H, W, STRIDES, opt.dilate_k)
                ir_masks = ir_box_masks(t_ir, len(ims), H, W, STRIDES) if opt.gate == "pixel" else None
                l_field, l_gate = aux_losses(model.aux, levels, wlabel, ir_masks)
                model.aux = None
                loss = loss_det + opt.lam_field * l_field + opt.lam_weight * l_gate
                optim.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                scaler.step(optim)
                scaler.update()
                it += 1
                agg += np.array([loss.item(), ld["loss_classifier"].item(), ld["loss_box_reg"].item(),
                                 ld["loss_objectness"].item(), ld["loss_rpn_box_reg"].item(),
                                 float(l_field), float(l_gate)])
                if bi % 50 == 0:
                    print(f"  ep {ep}/{opt.epochs - 1} it {bi}/{nb} loss {loss.item():.3f} field {float(l_field):.3f} "
                          f"gate {float(l_gate):.3f} lr {optim.param_groups[0]['lr']:.5f} "
                          f"mem {torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0:.1f}G",
                          flush=True)
            agg /= max(1, min(nb, bi + 1))
            ap50 = ap5095 = fi = float("nan")
            if (ep + 1) % opt.val_every == 0 or ep == opt.epochs - 1:
                r = score(predict(model, val_loader, device, opt.max_batches))
                ap50, ap5095 = (r["AP50"], r["AP50_95"]) if r else (0.0, 0.0)
                fi = 0.1 * ap50 + 0.9 * ap5095
                if fi > best:
                    best = fi
                    torch.save(dict(epoch=ep, model=model.state_dict(), imgsz=opt.imgsz, fitness=fi),
                               save / "weights" / "best.pt")
            torch.save(dict(epoch=ep, model=model.state_dict(), imgsz=opt.imgsz), save / "weights" / "last.pt")
            log.write(f"{ep},{','.join(f'{x:.5f}' for x in agg)},{ap50:.5f},{ap5095:.5f},{fi:.5f},"
                      f"{optim.param_groups[0]['lr']:.6f}\n")
            log.flush()
            print(f"epoch {ep}: loss {agg[0]:.3f} field {agg[5]:.3f} gate {agg[6]:.3f}  val AP50 {ap50:.4f} "
                  f"AP50:95 {ap5095:.4f}  {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---- test (IR labels)
    ck = torch.load(save / "weights" / "best.pt", map_location="cpu")
    model.load_state_dict(ck["model"])
    print(f"test with best.pt (epoch {ck['epoch']})", flush=True)
    images = predict(model, mk("test", False, opt.batch_size), device, opt.max_batches)
    res = {"Overall": score(images)}
    for k, band in SIZES.items():
        res[k] = score(images, band)
    if opt.attrs and os.path.exists(opt.attrs):
        seq_attrs = json.load(open(opt.attrs))
        for k in ATTRS:
            res[k] = score([d for d in images if k in seq_attrs.get(d["seq"], [])])
    out = Path(opt.project) / "eval" / f"{opt.name}_attributes.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(results=res, weights=str(save / "weights" / "best.pt"), params=n_params), open(out, "w"), indent=1)
    o = res["Overall"]
    g = lambda k: "n/a" if res.get(k) is None else f"{res[k]['AP50'] * 100:.1f}"  # noqa: E731
    print(f"{opt.name}  AP50 {o['AP50'] * 100:.1f}  AP75 {o['AP75'] * 100:.1f}  AP50:95 {o['AP50_95'] * 100:.1f}  "
          f"Small {g('Small')}  TC-HARD {g('TC-HARD')}  R {o['R'] * 100:.1f}  -> {out}", flush=True)


if __name__ == "__main__":
    main()
