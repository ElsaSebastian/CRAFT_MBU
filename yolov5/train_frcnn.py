"""Faster R-CNN (ResNet-50 FPN v2, torchvision, COCO-pretrained) single-modality baseline on MBU.

Recipe kept close to our YOLO runs where it makes sense for a two-stage detector:
  - input: long side 320 px (IR frames 640x512 -> 320x256), horizontal flip 0.5, no mosaic
  - 80 epochs, batch 16, SGD (lr 0.02, momentum 0.9, wd 1e-4), 1-epoch linear warmup, cosine decay, AMP
  - small-object change: RPN anchor sizes (16, 32, 64, 128, 256) instead of (32 ... 512)
    (median drone is about 18 px at 320 input; the default smallest anchor is 32)
  - test: score thresh 0.001, NMS IoU 0.6, max 300 detections (same as our YOLO scoring)
Best checkpoint = highest val fitness (0.1*AP50 + 0.9*AP50:95), checked every --val-every epochs.
Scoring = eval_mbudet_attributes.score (same code as CRAFT / YOLO numbers): overall, sizes, attributes.

  python train_frcnn.py --root <MBU>/ir --attrs <test.json> --name frcnn_ir_s1
  python train_frcnn.py --root <MBU>/ir --attrs <test.json> --name frcnn_ir_s1 --eval-only
"""
import argparse, glob, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.append(p)
from craft_modules import ir_jitter  # noqa: E402
from eval_mbudet_attributes import ATTRS, SIZES, score  # noqa: E402


class YoloFolder(torch.utils.data.Dataset):
    """<root>/images/<split>/*.jpg + <root>/labels/<split>/*.txt (class xc yc w h, normalised)."""

    def __init__(self, root, split, train=False):
        self.imgs = sorted(glob.glob(os.path.join(root, "images", split, "*.jpg")))
        assert self.imgs, f"no images in {os.path.join(root, 'images', split)}"
        self.train = train

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        p = self.imgs[i]
        im = Image.open(p).convert("RGB")
        w, h = im.size
        lf = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(p))), "labels",
                          os.path.basename(os.path.dirname(p)), os.path.basename(p)[:-4] + ".txt")
        rows = [list(map(float, l.split()[:5])) for l in open(lf) if l.strip()] if os.path.exists(lf) else []
        b = torch.tensor([[(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]
                          for _, xc, yc, bw, bh in rows], dtype=torch.float32).reshape(-1, 4)
        t = TF.to_tensor(im)
        if self.train and random.random() < 0.5:
            t = t.flip(-1)
            b = torch.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], 1) if len(b) else b
        target = dict(boxes=b, labels=torch.ones(len(b), dtype=torch.int64))
        seq = os.path.basename(p)[:-4].rsplit("_", 1)[0]
        return t, target, seq


def collate(batch):
    return tuple(zip(*batch))


def build_model(imgsz, pretrained=True):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None
    m = fasterrcnn_resnet50_fpn_v2(weights=weights, min_size=int(imgsz * 0.8), max_size=imgsz,
                                   box_score_thresh=0.001, box_nms_thresh=0.6, box_detections_per_img=300)
    m.rpn.anchor_generator = AnchorGenerator(sizes=((16,), (32,), (64,), (128,), (256,)),
                                             aspect_ratios=((0.5, 1.0, 2.0),) * 5)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    return m


@torch.no_grad()
def predict(model, loader, device, max_batches=0):
    model.eval()
    out = []
    for bi, (ims, tgts, seqs) in enumerate(loader):
        res = model([x.to(device) for x in ims])
        for r, t, s in zip(res, tgts, seqs):
            pred = torch.cat([r["boxes"].float().cpu(), r["scores"].float().cpu()[:, None],
                              torch.zeros(len(r["boxes"]), 1)], 1)
            gt = torch.cat([torch.zeros(len(t["boxes"]), 1), t["boxes"]], 1)
            out.append(dict(seq=s, pred=pred, gt=gt))
        if max_batches and bi + 1 >= max_batches:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="modality folder with images/ and labels/, e.g. MBU/ir")
    ap.add_argument("--attrs", default="", help="Anti-UAV300 test attribute json (for TC-HARD etc.)")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--ir-jitter", action="store_true",
                    help="IR jitter augmentation (same as CRAFT, p_global 0.5, p_box 0.3); separates jitter from fusion")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--max-batches", type=int, default=0, help="smoke test: batches per epoch / eval")
    ap.add_argument("--project", default=str(ROOT.parent / "runs"))
    ap.add_argument("--name", default="frcnn_ir_s1")
    ap.add_argument("--eval-only", action="store_true")
    opt = ap.parse_args()

    random.seed(opt.seed); np.random.seed(opt.seed); torch.manual_seed(opt.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    save = Path(opt.project) / opt.name
    (save / "weights").mkdir(parents=True, exist_ok=True)
    mk = lambda split, train, bs: torch.utils.data.DataLoader(  # noqa: E731
        YoloFolder(opt.root, split, train), batch_size=bs, shuffle=train, num_workers=opt.workers,
        collate_fn=collate, pin_memory=True, persistent_workers=opt.workers > 0)
    val_loader = mk("val", False, opt.batch_size)
    model = build_model(opt.imgsz).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Faster R-CNN R50-FPN v2, {n_params / 1e6:.2f} M params, imgsz {opt.imgsz}, root {opt.root}, "
          f"ir_jitter {opt.ir_jitter}", flush=True)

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
        log.write("epoch,loss,loss_cls,loss_box,loss_obj,loss_rpn_box,val_AP50,val_AP50-95,fitness,lr\n")
        best, it = -1.0, 0
        for ep in range(opt.epochs):
            model.train()
            t0, agg = time.time(), np.zeros(5)
            for bi, (ims, tgts, _) in enumerate(train_loader):
                if bi >= nb:
                    break
                for g in optim.param_groups:
                    g["lr"] = lr_at(it)
                ims = [x.to(device, non_blocking=True) for x in ims]
                tgts = [{k: v.to(device) for k, v in t.items()} for t in tgts]
                if opt.ir_jitter:      # all MBU frames are 640x512, so the batch stacks at full resolution
                    x = torch.stack(ims)
                    H0, W0 = x.shape[-2:]
                    rows = [torch.stack([torch.full_like(b[:, 0], i), torch.zeros_like(b[:, 0]),
                                         (b[:, 0] + b[:, 2]) / 2 / W0, (b[:, 1] + b[:, 3]) / 2 / H0,
                                         (b[:, 2] - b[:, 0]) / W0, (b[:, 3] - b[:, 1]) / H0], 1)
                            for i, b in enumerate(t["boxes"] for t in tgts) if len(b)]
                    t_ir = torch.cat(rows) if rows else torch.zeros(0, 6, device=device)
                    ims = list(ir_jitter(x, t_ir, 0.5, 0.3))
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                    ld = model(ims, tgts)
                    loss = sum(ld.values())
                optim.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                scaler.step(optim)
                scaler.update()
                it += 1
                agg += np.array([loss.item(), ld["loss_classifier"].item(), ld["loss_box_reg"].item(),
                                 ld["loss_objectness"].item(), ld["loss_rpn_box_reg"].item()])
                if bi % 50 == 0:
                    print(f"  ep {ep}/{opt.epochs - 1} it {bi}/{nb} loss {loss.item():.3f} "
                          f"lr {optim.param_groups[0]['lr']:.5f} mem {torch.cuda.max_memory_allocated() / 2**30 if device.type == 'cuda' else 0:.1f}G",
                          flush=True)
            agg /= max(1, min(nb, bi + 1))
            ap50 = ap5095 = fi = float("nan")
            last_ep = ep == opt.epochs - 1
            if (ep + 1) % opt.val_every == 0 or last_ep:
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
            print(f"epoch {ep}: loss {agg[0]:.3f}  val AP50 {ap50:.4f} AP50:95 {ap5095:.4f}  "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)

    # ---- test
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
