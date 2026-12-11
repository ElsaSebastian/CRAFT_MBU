"""Offline diagnostic (NO training): where does the CRAFT-U alignment fail?
For every IR drone on MBU test that also has an RGB box: true offset t (RGB centre - IR centre, px at 640x512),
the model's P3 flow at the drone cell, the gate value there, and whether the model detected the drone
(IoU>=0.5 with a prediction of conf>=0.25). Errors are then split by sequence attribute (TC-HARD ...),
drone size and offset size.

  PYTHONPATH=/home/elsas/yolonew_pkgs python diag_offset_e6.py --weights ../runs/craftu_e6/weights/best.pt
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

from check_saliency_align import MBU, H, W, read_lab  # noqa: E402
from utils.general import scale_coords, xywh2xyxy  # noqa: E402
from utils.metrics import box_iou  # noqa: E402


@torch.no_grad()
def run(weights, device):
    from paired_datasets import create_paired_dataloader
    from utils.general import check_dataset
    ck = torch.load(weights, map_location="cpu")
    model = ck["ema"].float().to(device).eval()
    data = check_dataset(str(ROOT / "data/mbu_paired.yaml"))
    loader = create_paired_dataloader(data["test"], 320, 16, 32, hyp=None, rect=True, pad=0.5, workers=2,
                                      train=False, rgb_swap=("/ir/", "/rgb_sa/"), prefix="test: ")[0]
    out = {}
    for im, t_ir, paths, shapes in loader:
        im = im.to(device).float() / 255
        pred = model(im)[0].float()
        phi, w = model.aux[0]                              # P3 flow (cell units, stride 8), gate
        model.aux = None
        pred = non_max_suppression(pred, 0.25, 0.6, max_det=300)
        _, _, h, wd = im.shape
        for si, p in enumerate(paths):
            (h0, w0), ((gy, gx), (padw, padh)) = shapes[si][0], shapes[si][1]
            pd = pred[si][:, :4].clone()
            scale_coords(im[si].shape[1:], pd, shapes[si][0], shapes[si][1])
            for row in t_ir[t_ir[:, 0] == si]:
                xc, yc = float(row[2]) * wd, float(row[3]) * h
                i, j = min(int(yc / 8), phi.shape[2] - 1), min(int(xc / 8), phi.shape[3] - 1)
                f = phi[si, :, i, j].float() * 8
                g = float(w[si].float().mean(0)[i, j]) if w is not None and w.dim() == 4 else float("nan")
                bx = row[2:6].clone().view(1, 4) * torch.tensor([wd, h, wd, h], device=row.device)
                bx = xywh2xyxy(bx)
                scale_coords(im[si].shape[1:], bx, shapes[si][0], shapes[si][1])
                hit = bool(len(pd) and box_iou(bx.to(pd.device), pd).max() >= 0.5)
                key = (Path(p).stem, round((xc - padw) / gx), round((yc - padh) / gy))
                out[key] = dict(flow=[float(f[0]) / gx, float(f[1]) / gy], gate=g, hit=hit)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT.parent / "runs/craftu_e6/weights/best.pt"))
    ap.add_argument("--attrs", default="/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/test.json")
    ap.add_argument("--out", default=str(ROOT.parent / "runs/eval/diag_offset_e6.json"))
    opt = ap.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pr = run(opt.weights, device)
    attrs = json.load(open(opt.attrs))
    rows = []
    for s in sorted(p.stem for p in (MBU / "ir/images/test").glob("*.jpg")):
        bi = read_lab(MBU / "ir/labels/test" / f"{s}.txt")
        br = read_lab(MBU / "rgb_sa/labels/test" / f"{s}.txt")
        for b in bi:
            cand = [(abs(k[1] - b[0]) + abs(k[2] - b[1]), v) for k, v in pr.items() if k[0] == s]
            if not cand:
                continue
            v = min(cand, key=lambda x: x[0])[1]
            present = False
            if len(br):
                d = np.abs(br[:, :2] - b[:2])
                ok = (d[:, 0] <= W / 4) & (d[:, 1] <= H / 4)
                k = int(np.argmin(np.where(ok, d.sum(1), np.inf)))
                present = bool(ok[k])
            r = dict(stem=s, box=b.tolist(), seq=s.rsplit("_", 1)[0], area=float(b[2] * b[3]), hit=v["hit"], gate=v["gate"], present=present)
            if present:
                t = br[k, :2] - b[:2]
                r["true"] = float(np.hypot(*t))
                r["err"] = float(np.hypot(*(np.array(v["flow"]) - t)))
            rows.append(r)

    def summ(sub):
        e = np.array([r["err"] for r in sub if "err" in r])
        return dict(n=len(sub), n_present=len(e), detected=round(100 * np.mean([r["hit"] for r in sub]), 1),
                    true_med=round(float(np.median([r["true"] for r in sub if "true" in r])), 1) if len(e) else None,
                    err_med=round(float(np.median(e)), 1) if len(e) else None,
                    err_le8=round(float((e <= 8).mean() * 100), 1) if len(e) else None,
                    gate_mean=round(float(np.nanmean([r["gate"] for r in sub])), 3))
    A = lambda r: attrs.get(r["seq"], [])  # noqa: E731
    groups = {
        "all": rows,
        "TC-HARD": [r for r in rows if "TC-HARD" in A(r)],
        "TC-MID": [r for r in rows if "TC-MID" in A(r)],
        "TC-EASY": [r for r in rows if "TC-EASY" in A(r)],
        "not TC": [r for r in rows if "TC" not in A(r)],
        "small (<32^2)": [r for r in rows if r["area"] < 32 ** 2],
        "detected": [r for r in rows if r["hit"]],
        "missed": [r for r in rows if not r["hit"]],
        "missed & TC-HARD": [r for r in rows if not r["hit"] and "TC-HARD" in A(r)],
        "absent in RGB": [r for r in rows if not r["present"]],
        "offset>64px": [r for r in rows if r.get("true", 0) > 64],
    }
    json.dump(rows, open(opt.out.replace(".json", "_rows.json"), "w"))
    res = {k: summ(v) for k, v in groups.items() if v}
    json.dump(res, open(opt.out, "w"), indent=1)
    for k, v in res.items():
        print(f"{k:18s}", v)


if __name__ == "__main__":
    main()
