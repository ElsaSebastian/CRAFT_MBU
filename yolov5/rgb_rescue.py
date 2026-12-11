"""RGB-rescue (training-free late module on top of CRAFT-U): drones that the IR-led detector misses or scores low
(thermal crossover) are taken from the frozen Stage-1 RGB detector and brought into IR coordinates with the model's
own Target-Alignment flow (inverted by a fixed-point iteration).

  For each RGB detection q (score s_r):
    p = q - phi(p)  (3 iterations, phi = P3 TA flow, bilinear)           -> RGB box moved into the IR frame
    if an IR detection lies within d * max(w,h) of p: noisy-OR boost of its score  s = 1-(1-s)(1-a*s_r)
    else: add the moved box with score g*a*s_r
  then class-agnostic NMS (IoU 0.6, max_det 300).

Same protocol and score() as eval_craft_u.py. Settings (a, g, d) are chosen on VAL, then frozen for TEST.

  PYTHONPATH=/home/elsas/yolonew_pkgs python rgb_rescue.py --task val  --grid
  PYTHONPATH=/home/elsas/yolonew_pkgs python rgb_rescue.py --task test --a 0.6 --g 0.5 --d 1.0
"""
import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent), "/home/elsas/yolonew_pkgs"):
    if p not in sys.path:
        sys.path.append(p)

from ultralytics.utils.nms import non_max_suppression as nms_u  # noqa: E402

from eval_mbudet_attributes import ATTRS, SIZES, score  # noqa: E402
from utils.general import non_max_suppression as nms_v5  # noqa: E402
from utils.general import scale_coords, xywh2xyxy  # noqa: E402

RGB_W = "/home/elsas/mbudet/runs/stage1/rgb/weights/best.pt"


@torch.no_grad()
def cache(weights, task, device, path):
    """Run both models once; store per image: IR preds, RGB preds (letterbox px), P3 flow, gt, geometry."""
    if Path(path).exists():
        return pickle.load(open(path, "rb"))
    from paired_datasets import create_paired_dataloader
    from utils.general import check_dataset
    m = torch.load(weights, map_location="cpu")["ema"].float().to(device).eval()
    r = torch.load(RGB_W, map_location="cpu")
    r = (r.get("ema") or r["model"]).float().to(device).eval()
    data = check_dataset(str(ROOT / "data/mbu_paired.yaml"))
    loader = create_paired_dataloader(data[task], 320, 16, 32, hyp=None, rect=True, pad=0.5, workers=2,
                                      train=False, rgb_swap=("/ir/", "/rgb_sa/"), prefix=f"{task}: ")[0]
    out = []
    for im, t_ir, paths, shapes in loader:
        im = im.to(device).float() / 255
        pi = nms_u(m(im)[0].float(), 0.001, 0.6, multi_label=True, max_det=300)
        phi = m.aux[0][0].float() * 8                      # (B,2,h,w) px in the letterboxed image
        m.aux = None
        pr = nms_v5(r(im[:, 3:])[0].float(), 0.001, 0.6, max_det=300)
        nb, _, h, w = im.shape
        t = t_ir.clone()
        t[:, 2:] *= torch.tensor([w, h, w, h])
        for si in range(nb):
            lab = t[t[:, 0] == si, 1:]
            out.append(dict(seq=Path(paths[si]).stem.rsplit("_", 1)[0], ir=pi[si][:, :6].cpu(), rgb=pr[si][:, :6].cpu(),
                            phi=phi[si].cpu(), lab=lab, shape=im[si].shape[1:], s0=shapes[si][0], s1=shapes[si][1]))
    pickle.dump(out, open(path, "wb"))
    return out


def sample(phi, xy):
    """bilinear phi (2,h,w, stride 8) at points xy (n,2) in px -> (n,2)."""
    _, h, w = phi.shape
    g = torch.stack(((xy[:, 0] / 8 - 0.5) / w * 2 - 1, (xy[:, 1] / 8 - 0.5) / h * 2 - 1), 1)
    return F.grid_sample(phi[None], g[None, None], align_corners=False, padding_mode="border")[0, :, 0].T


def fuse(d, a, g, dk, rmin=0.01):
    ir = d["ir"].clone()
    rgb = d["rgb"][d["rgb"][:, 4] >= rmin]
    if a <= 0 or len(rgb) == 0:
        return ir
    c = (rgb[:, :2] + rgb[:, 2:4]) / 2
    wh = rgb[:, 2:4] - rgb[:, :2]
    p = c.clone()
    for _ in range(3):
        p = c - sample(d["phi"], p)
    sr = rgb[:, 4]
    has = torch.zeros(len(rgb), dtype=torch.bool)
    if len(ir):
        ci = (ir[:, :2] + ir[:, 2:4]) / 2
        near = torch.cdist(p, ci) <= dk * wh.max(1).values[:, None]   # (n_rgb, n_ir)
        has = near.any(1)
        if has.any():
            # each RGB box boosts its highest-scoring nearby IR box (noisy-OR, several boosts multiply)
            j = torch.where(near[has], ir[:, 4][None].expand(int(has.sum()), -1), torch.tensor(-1.0)).argmax(1)
            logk = torch.zeros(len(ir)).scatter_add_(0, j, torch.log1p(-(a * sr[has]).clamp(max=0.999)))
            ir[:, 4] = 1 - (1 - ir[:, 4]) * logk.exp()
    k = ~has
    if k.any() and g > 0:
        add = torch.cat((p[k] - wh[k] / 2, p[k] + wh[k] / 2, (g * a * sr[k])[:, None], rgb[k, 5:6]), 1)
        ir = torch.cat((ir, add), 0)
    keep = torchvision.ops.nms(ir[:, :4], ir[:, 4], 0.6)[:300]
    return ir[keep]


def images(cached, a, g, dk):
    res = []
    for d in cached:
        pred = fuse(d, a, g, dk)
        pred[:, :4] = scale_coords(d["shape"], pred[:, :4].clone(), d["s0"], d["s1"])
        tb = scale_coords(d["shape"], xywh2xyxy(d["lab"][:, 1:5]), d["s0"], d["s1"])
        res.append(dict(seq=d["seq"], pred=pred, gt=torch.cat((d["lab"][:, 0:1], tb), 1)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT.parent / "runs/craftu_e6/weights/best.pt"))
    ap.add_argument("--task", default="val", choices=["val", "test"])
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--a", type=float, default=0.6)
    ap.add_argument("--g", type=float, default=0.5)
    ap.add_argument("--d", type=float, default=1.0)
    ap.add_argument("--attrs", default="/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/test.json")
    opt = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tag = Path(opt.weights).parent.parent.name
    cached = cache(opt.weights, opt.task, device, f"/tmp/claude-1000/rescue_{tag}_{opt.task}.pkl")
    f = lambda o: f"AP50 {o['AP50']*100:.1f} AP75 {o['AP75']*100:.1f} AP50:95 {o['AP50_95']*100:.1f} R {o['R']*100:.1f}"  # noqa
    base = score(images(cached, 0, 0, 0))
    print("no rescue      ", f(base))
    if opt.grid:
        rows = []
        for a, g, dk in itertools.product((0.2, 0.4, 0.6, 0.8, 1.0), (0.0, 0.25, 0.5, 1.0), (0.5, 1.0, 2.0)):
            o = score(images(cached, a, g, dk))
            rows.append((a, g, dk, o))
            print(f"a={a} g={g} d={dk}  ", f(o), flush=True)
        best = max(rows, key=lambda x: x[3]["AP50_95"] + x[3]["AP50"])
        print("BEST on", opt.task, best[:3], f(best[3]))
        return
    im = images(cached, opt.a, opt.g, opt.d)
    res = {"Overall": score(im)}
    for k, band in SIZES.items():
        res[k] = score(im, band)
    if opt.task == "test":
        sa = json.load(open(opt.attrs))
        for k in ATTRS:
            res[k] = score([x for x in im if k in sa.get(x["seq"], [])])
    o = res["Overall"]
    g2 = lambda k: "n/a" if res.get(k) is None else f"{res[k]['AP50']*100:.1f}"  # noqa
    print(f"rescue a={opt.a} g={opt.g} d={opt.d}", f(o), "Small", g2("Small"), "TC-HARD", g2("TC-HARD"))
    out = ROOT.parent / f"runs/eval/{tag}_rescue_{opt.task}_attributes.json"
    json.dump(dict(results=res, weights=opt.weights, a=opt.a, g=opt.g, d=opt.d), open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
