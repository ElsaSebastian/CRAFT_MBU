"""Size (small / medium / large) and Anti-UAV attribute breakdown for the paired MBUDet model on the MBU test split.

Same scoring as /home/elsas/yolov5_baseline/eval_attributes.py (IR labels, img 320, conf 0.001, NMS IoU 0.6,
COCO size bands on box area in 640x512 IR pixels, attributes per video from Anti-UAV300 label_new/test.json),
so the numbers are directly comparable with the IR-only baseline. Only the model input differs: 6 channels
(IR + SA-RGB) from the paired dataloader.

Usage (from /home/elsas/mbudet/yolov5, env active, CUDA_VISIBLE_DEVICES set):
    python eval_mbudet_attributes.py --weights ../runs/stage2/mbudet_lf0.1/weights/best.pt \
        --out ../runs/eval/mbudet_lf0.1_attributes.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT.parent):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from paired_datasets import create_paired_dataloader  # noqa: E402
from utils.general import check_dataset, non_max_suppression, scale_coords, xywh2xyxy  # noqa: E402
from utils.metrics import ap_per_class, box_iou  # noqa: E402
from val import process_batch  # noqa: E402

ATTRS = ["OV", "OC", "FM", "SV", "LI", "TC", "LR", "TC-EASY", "TC-MID", "TC-HARD"]
SIZES = {"Small": (0, 32 ** 2), "Medium": (32 ** 2, 96 ** 2), "Large": (96 ** 2, float("inf"))}
IOUV = torch.linspace(0.5, 0.95, 10)


def area(b):
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])


def load(opt, bs):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(opt.weights, map_location="cpu")
    model = (ck.get("ema") or ck["model"]).float().to(device).eval()
    data = check_dataset(opt.data)
    swap = ("/" + Path(data["path"]).name + "/", "/" + Path(data["rgb_path"]).name + "/")
    loader = create_paired_dataloader(data["test"], opt.imgsz, bs, int(model.stride.max()), hyp=None, rect=True,
                                      pad=0.5, workers=opt.workers, train=False, rgb_swap=swap, prefix="test: ")[0]
    return model, loader, device


@torch.no_grad()
def collect(opt):
    model, loader, device = load(opt, opt.batch_size)
    images = []
    for im, targets, paths, shapes in loader:
        im = im.to(device).float() / 255
        targets = targets.to(device)
        nb, _, h, w = im.shape
        out = model(im, val=True)[0]
        out = non_max_suppression(out, opt.conf_thres, opt.iou_thres, multi_label=True)
        targets[:, 2:] *= torch.tensor([w, h, w, h], device=device)
        for si, pred in enumerate(out):
            labels = targets[targets[:, 0] == si, 1:]
            shape = shapes[si][0]
            predn = pred.clone()
            scale_coords(im[si].shape[1:], predn[:, :4], shape, shapes[si][1])
            tbox = xywh2xyxy(labels[:, 1:5])
            scale_coords(im[si].shape[1:], tbox, shape, shapes[si][1])
            images.append(dict(seq=Path(paths[si]).stem.rsplit("_", 1)[0], pred=predn.cpu(),
                               gt=torch.cat((labels[:, 0:1], tbox), 1).cpu()))
    return images


def score(images, size=None):
    stats = []
    for d in images:
        pred, gt = d["pred"], d["gt"]
        if size is not None:
            lo, hi = size
            inband = (area(gt[:, 1:]) >= lo) & (area(gt[:, 1:]) < hi)
            gt_in, gt_out = gt[inband], gt[~inband]
        else:
            gt_in, gt_out = gt, gt[:0]
        if len(pred) == 0:
            if len(gt_in):
                stats.append((torch.zeros(0, 10, dtype=torch.bool), torch.zeros(0), torch.zeros(0), gt_in[:, 0].tolist()))
            continue
        correct = process_batch(pred, gt_in, IOUV) if len(gt_in) else torch.zeros(len(pred), 10, dtype=torch.bool)
        keep = torch.ones(len(pred), dtype=torch.bool)
        if size is not None:
            unmatched = ~correct[:, 0]
            hits_other = (box_iou(pred[:, :4], gt_out[:, 1:]) >= 0.5).any(1) if len(gt_out) else torch.zeros_like(keep)
            outside = (area(pred[:, :4]) < lo) | (area(pred[:, :4]) >= hi)
            keep = ~(unmatched & (hits_other | outside))
        stats.append((correct[keep], pred[keep, 4], pred[keep, 5], gt_in[:, 0].tolist()))
    if not stats:
        return None
    correct, conf, pcls, tcls = [np.concatenate(x, 0) if i < 3 else np.array(sum(x, [])) for i, x in enumerate(zip(*stats))]
    if len(tcls) == 0:
        return None
    tp, fp, p, r, f1, ap, _ = ap_per_class(correct, conf, pcls, tcls, names={0: "uav"})
    return dict(n_images=len(images), n_drones=int(len(tcls)), P=float(p[0]), R=float(r[0]), F1=float(f1[0]),
                AP50=float(ap[0, 0]), AP75=float(ap[0, 5]), AP50_95=float(ap[0].mean()))


@torch.no_grad()
def measure_fps(opt, n=300):
    model, loader, device = load(opt, 1)
    t, k = 0.0, 0
    for im, _, _, _ in loader:
        torch.cuda.synchronize()
        t0 = time.time()
        out = model(im.to(device).float() / 255, val=True)[0]
        non_max_suppression(out, opt.conf_thres, opt.iou_thres)
        torch.cuda.synchronize()
        t += time.time() - t0
        k += 1
        if k == n:
            break
    return k / t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT.parent / "runs/stage2/mbudet_lf0.1/weights/best.pt"))
    ap.add_argument("--data", default=str(ROOT / "data/mbu_paired.yaml"))
    ap.add_argument("--attrs", default="/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/test.json")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--conf-thres", type=float, default=0.001)
    ap.add_argument("--iou-thres", type=float, default=0.6)
    ap.add_argument("--out", default=str(ROOT.parent / "runs/eval/mbudet_lf0.1_attributes.json"))
    opt = ap.parse_args()

    images = collect(opt)
    seq_attrs = json.load(open(opt.attrs))
    res = {"Overall": score(images)}
    for name, band in SIZES.items():
        res[name] = score(images, band)
    for a in ATTRS:
        res[a] = score([d for d in images if a in seq_attrs.get(d["seq"], [])])
    fps = measure_fps(opt)

    o, pct = res["Overall"], lambda v: "  n/a" if v is None else f"{v * 100:5.1f}%"
    g = lambda k, m: None if res[k] is None else res[k][m]
    print("=" * 46)
    print(f"MBUDet  test images: {o['n_images']:,}   drones: {o['n_drones']:,}")
    print("=" * 46)
    print(f"mAP@0.5            : {pct(o['AP50'])}")
    print(f"mAP@0.75           : {pct(o['AP75'])}")
    print(f"mAP@0.5:0.95       : {pct(o['AP50_95'])}")
    for s in SIZES:
        n = 0 if res[s] is None else res[s]["n_drones"]
        print(f"AP-{s + '@0.5':<16}: {pct(g(s, 'AP50'))}   ({n} drones)")
    print(f"AP-Small@0.75      : {pct(g('Small', 'AP75'))}")
    print()
    print(f"Precision (best F1): {pct(o['P'])}")
    print(f"Recall    (best F1): {pct(o['R'])}")
    print(f"F1 Score           : {pct(o['F1'])}")
    print()
    print(f"FPS (batch 1)      : {fps:.1f}")
    print()
    print("Per-attribute AP@0.5:")
    for a in ATTRS:
        n = 0 if res[a] is None else res[a]["n_images"]
        print(f"  {a:<8}: {pct(g(a, 'AP50'))}   ({n} images)")
    print("=" * 46)
    Path(opt.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(results=res, fps_batch1=fps, weights=opt.weights), open(opt.out, "w"), indent=1)
    print(f"saved {opt.out}")


if __name__ == "__main__":
    main()
