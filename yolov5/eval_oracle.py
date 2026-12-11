"""Evaluate a CRAFT checkpoint with an ORACLE (label-derived) alignment and/or gate on the MBU test split.
Same scoring as eval_mbudet_attributes.py (score(), IR labels, img 320, conf 0.001, NMS IoU 0.6), so the numbers are
comparable with every other run. --oracle none must reproduce eval_mbudet_attributes.py (sanity check).

  python eval_oracle.py --weights ../runs/craft_e1_pixelgate/weights/best.pt --oracle align --out ../runs/eval/x.json
  -> x.json (overall) and x_attributes.json (sizes + attributes)
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT.parent):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from eval_mbudet_attributes import ATTRS, SIZES, score  # noqa: E402
from paired_datasets import create_paired_dataloader  # noqa: E402
from train_craft import set_oracle  # noqa: E402
from utils.general import check_dataset, non_max_suppression, scale_coords, xywh2xyxy  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--oracle", default="align", choices=["none", "align", "gate", "both"])
    ap.add_argument("--data", default=str(ROOT / "data/mbu_paired.yaml"))
    ap.add_argument("--attrs", default="/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/test.json")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    opt = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(opt.weights, map_location="cpu")
    model = (ck.get("ema") or ck["model"]).float().to(device).eval()
    strides = [{2: 4, 4: 8, 6: 16, 9: 32}[i] for i in model.tmm_layers]
    data = check_dataset(opt.data)
    swap = ("/" + Path(data["path"]).name + "/", "/" + Path(data["rgb_path"]).name + "/")
    loader = create_paired_dataloader(data["test"], opt.imgsz, opt.batch_size, int(model.stride.max()), hyp=None,
                                      rect=True, pad=0.5, workers=opt.workers, train=True, rgb_swap=swap,
                                      prefix="test: ")[0]       # train=True collate only: also returns RGB labels
    images = []
    for im, t_ir, t_rgb, paths, shapes in loader:
        im = im.to(device).float() / 255
        t_ir, t_rgb = t_ir.to(device), t_rgb.to(device)
        nb, _, h, w = im.shape
        set_oracle(model, opt.oracle, t_ir, t_rgb, nb, h, w, strides)
        out = model(im, val=True)[0]
        set_oracle(model, "none", None, None, 0, 0, 0, strides)
        out = non_max_suppression(out, 0.001, 0.6, multi_label=True)
        t = t_ir.clone()
        t[:, 2:] *= torch.tensor([w, h, w, h], device=device)
        for si, pred in enumerate(out):
            labels = t[t[:, 0] == si, 1:]
            predn = pred.clone()
            scale_coords(im[si].shape[1:], predn[:, :4], shapes[si][0], shapes[si][1])
            tbox = xywh2xyxy(labels[:, 1:5])
            scale_coords(im[si].shape[1:], tbox, shapes[si][0], shapes[si][1])
            images.append(dict(seq=Path(paths[si]).stem.rsplit("_", 1)[0], pred=predn.cpu(),
                               gt=torch.cat((labels[:, 0:1], tbox), 1).cpu()))
    seq_attrs = json.load(open(opt.attrs))
    res = {"Overall": score(images)}
    for k, band in SIZES.items():
        res[k] = score(images, band)
    for k in ATTRS:
        res[k] = score([d for d in images if k in seq_attrs.get(d["seq"], [])])
    o = res["Overall"]
    Path(opt.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"weights": opt.weights, "oracle": opt.oracle, "split": "test", "P": o["P"], "R": o["R"],
               "F1": o["F1"], "AP50": o["AP50"], "AP50-95": o["AP50_95"]}, open(opt.out, "w"), indent=1)
    json.dump(dict(results=res, weights=opt.weights, oracle=opt.oracle),
              open(opt.out.replace(".json", "_attributes.json"), "w"), indent=1)
    g = lambda k: "n/a" if res[k] is None else f"{res[k]['AP50'] * 100:.1f}"
    print(f"oracle={opt.oracle}  AP50 {o['AP50'] * 100:.1f}  AP75 {o['AP75'] * 100:.1f}  AP50:95 "
          f"{o['AP50_95'] * 100:.1f}  Small {g('Small')}  TC-HARD {g('TC-HARD')}  R {o['R'] * 100:.1f}")


if __name__ == "__main__":
    main()
