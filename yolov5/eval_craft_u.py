"""Evaluate a CRAFT-U checkpoint (train_craft_u.py) on the MBU test split, with the SAME protocol and score() as
eval_mbudet_attributes.py / eval_oracle.py (IR labels, img 320, rect pad 0.5, conf 0.001, NMS IoU 0.6, max_det 300),
so the numbers sit in the same table as E1 / E6 / MBUDet.

  PYTHONPATH=/home/elsas/yolonew_pkgs python eval_craft_u.py --weights ../runs/craftu_e1/weights/best.pt \
      --out ../runs/eval/craftu_e1.json      -> craftu_e1.json + craftu_e1_attributes.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent), "/home/elsas/yolonew_pkgs"):
    if p not in sys.path:
        sys.path.append(p)

from ultralytics.utils.nms import non_max_suppression  # noqa: E402

from eval_mbudet_attributes import ATTRS, IOUV, SIZES, area, score  # noqa: E402
from utils.metrics import ap_per_class, box_iou  # noqa: E402
from val import process_batch  # noqa: E402


def score_mc(images, size=None, names=None):
    """Multi-class version of score() (DroneVehicle): same matching, AP per class, then the mean over classes."""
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
    names = names or {i: str(i) for i in range(int(tcls.max()) + 1)}
    tp, fp, p, r, f1, ap, ucls = ap_per_class(correct, conf, pcls, tcls, names=names)
    return dict(n_images=len(images), n_drones=int(len(tcls)), P=float(p.mean()), R=float(r.mean()),
                F1=float(f1.mean()), AP50=float(ap[:, 0].mean()), AP75=float(ap[:, 5].mean()),
                AP50_95=float(ap.mean()), per_class_AP50={names[int(c)]: float(a) for c, a in zip(ucls, ap[:, 0])})
from utils.general import scale_coords, xywh2xyxy  # noqa: E402


@torch.no_grad()
def predict(model, loader, device, max_batches=0):
    """Returns the list of dict(seq, pred (n,6) xyxy conf cls in original pixels, gt (m,5) cls xyxy) used by score()."""
    was_training = model.training
    model.eval()
    half = next(model.parameters()).dtype == torch.float16
    images = []
    for bi, (im, t_ir, paths, shapes) in enumerate(loader):
        im = im.to(device).float() / 255
        im = im.half() if half else im
        t_ir = t_ir.to(device)
        nb, _, h, w = im.shape
        out = model(im)[0].float()
        model.aux = None
        out = non_max_suppression(out, 0.001, 0.6, multi_label=True, max_det=300)
        t = t_ir.clone()
        t[:, 2:] *= torch.tensor([w, h, w, h], device=device)
        for si, pred in enumerate(out):
            labels = t[t[:, 0] == si, 1:]
            predn = pred[:, :6].clone()
            scale_coords(im[si].shape[1:], predn[:, :4], shapes[si][0], shapes[si][1])
            tbox = xywh2xyxy(labels[:, 1:5])
            scale_coords(im[si].shape[1:], tbox, shapes[si][0], shapes[si][1])
            images.append(dict(seq=Path(paths[si]).stem.rsplit("_", 1)[0], pred=predn.cpu(),
                               gt=torch.cat((labels[:, 0:1], tbox), 1).cpu()))
        if max_batches and bi + 1 >= max_batches:
            break
    model.train(was_training)
    return images


def evaluate(model, loader, device, max_batches=0, nc=1):
    images = predict(model, loader, device, max_batches)
    return score(images) if nc == 1 else score_mc(images)


def main():
    from paired_datasets import create_paired_dataloader
    from utils.general import check_dataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/mbu_paired.yaml"))
    ap.add_argument("--task", default="test", choices=["val", "test"])
    ap.add_argument("--attrs", default="/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/test.json")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    opt = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(opt.weights, map_location="cpu")
    model = ck["ema"].float().to(device).eval()
    data = check_dataset(opt.data)
    swap = ("/" + Path(data["path"]).name + "/", "/" + Path(data["rgb_path"]).name + "/")
    loader = create_paired_dataloader(data[opt.task], opt.imgsz, opt.batch_size, 32, hyp=None, rect=True, pad=0.5,
                                      workers=opt.workers, train=False, rgb_swap=swap, prefix=f"{opt.task}: ")[0]
    images = predict(model, loader, device)
    nc = int(data["nc"])
    names = dict(enumerate(data["names"]))
    sc = score if nc == 1 else (lambda im, band=None: score_mc(im, band, names))
    res = {"Overall": sc(images)}
    for k, band in SIZES.items():
        res[k] = sc(images, band)
    if opt.task == "test" and nc == 1:
        seq_attrs = json.load(open(opt.attrs))
        for k in ATTRS:
            res[k] = score([d for d in images if k in seq_attrs.get(d["seq"], [])])
    o = res["Overall"]
    Path(opt.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"weights": opt.weights, "split": opt.task, "P": o["P"], "R": o["R"], "F1": o["F1"],
               "AP50": o["AP50"], "AP50-95": o["AP50_95"]}, open(opt.out, "w"), indent=1)
    json.dump(dict(results=res, weights=opt.weights), open(opt.out.replace(".json", "_attributes.json"), "w"),
              indent=1)
    g = lambda k: "n/a" if res.get(k) is None else f"{res[k]['AP50'] * 100:.1f}"  # noqa: E731
    print(f"{Path(opt.out).stem}  AP50 {o['AP50'] * 100:.1f}  AP75 {o['AP75'] * 100:.1f}  AP50:95 "
          f"{o['AP50_95'] * 100:.1f}  Small {g('Small')}  TC-HARD {g('TC-HARD')}  R {o['R'] * 100:.1f}")


if __name__ == "__main__":
    main()
