"""AP on the test frames where the drone is in IR but NOT in RGB (gate label 0), vs frames where it is in both."""
import os, sys, json, argparse
from pathlib import Path
sys.path[:0] = ["/home/elsas/craft_mbu/yolov5", "/home/elsas/craft_mbu"]
import torch
import eval_mbudet_attributes as E
from utils.general import non_max_suppression, scale_coords, xywh2xyxy

MBU = "/home/elsas/mbudet/MBU"

@torch.no_grad()
def collect(weights):
    opt = argparse.Namespace(weights=weights, data="/home/elsas/craft_mbu/yolov5/data/mbu_paired.yaml", imgsz=320,
                             batch_size=32, workers=2, conf_thres=0.001, iou_thres=0.6)
    model, loader, device = E.load(opt, 32)
    out_imgs = []
    for im, targets, paths, shapes in loader:
        im = im.to(device).float() / 255; targets = targets.to(device)
        nb, _, h, w = im.shape
        out = non_max_suppression(model(im, val=True)[0], 0.001, 0.6, multi_label=True)
        targets[:, 2:] *= torch.tensor([w, h, w, h], device=device)
        for si, pred in enumerate(out):
            labels = targets[targets[:, 0] == si, 1:]
            predn = pred.clone(); scale_coords(im[si].shape[1:], predn[:, :4], shapes[si][0], shapes[si][1])
            tbox = xywh2xyxy(labels[:, 1:5]); scale_coords(im[si].shape[1:], tbox, shapes[si][0], shapes[si][1])
            stem = Path(paths[si]).stem
            f = f"{MBU}/rgb_sa/labels/test/{stem}.txt"
            in_rgb = os.path.exists(f) and len(open(f).read().split()) >= 5
            out_imgs.append(dict(stem=stem, in_rgb=in_rgb, pred=predn.cpu(), gt=torch.cat((labels[:, 0:1], tbox), 1).cpu()))
    return out_imgs

runs = {"MBUDet† (scalar MWC)": "/home/elsas/mbudet/runs/stage2/mbudet_lf0.1/weights/best.pt",
        "E1 (pixel gate)": "/home/elsas/craft_mbu/runs/craft_e1_pixelgate/weights/best.pt",
        "E6 (pixel gate + IR jitter)": "/home/elsas/craft_mbu/runs/craft_e6_jitter/weights/best.pt"}
res = {}
for name, w in runs.items():
    ims = collect(w)
    has_ir = [d for d in ims if len(d["gt"])]
    miss = [d for d in has_ir if not d["in_rgb"]]
    both = [d for d in has_ir if d["in_rgb"]]
    res[name] = {"IR only (not in RGB)": E.score(miss), "in both": E.score(both)}
    for k, v in res[name].items():
        print(f"{name:30s} {k:22s} n={v['n_drones']:4d}  AP50 {v['AP50']*100:5.1f}  AP75 {v['AP75']*100:5.1f}  R {v['R']*100:5.1f}  P {v['P']*100:5.1f}")
json.dump(res, open("/home/elsas/craft_mbu/runs/eval/rgb_missing_subset.json", "w"), indent=1)
