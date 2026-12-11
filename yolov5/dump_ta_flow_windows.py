"""Inference only: run a trained CRAFT-U model on extracted raw-video frames and save the Target Alignment
flow (P3, stride 8) at the IR ground-truth drone cell, in 640x512 pixels (same read-out as diag_offset_e6.py).
  PYTHONPATH=/home/elsas/yolonew_pkgs python dump_ta_flow_windows.py --src <OUT>/ir/images/test --out flows.json"""
import argparse, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent), "/home/elsas/yolonew_pkgs"):
    if p not in sys.path: sys.path.append(p)

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT.parent / "runs/craftu_e6/weights/best.pt"))
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--workers", type=int, default=16)
    o = ap.parse_args()
    from paired_datasets import create_paired_dataloader
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(48)
    model = torch.load(o.weights, map_location="cpu")["ema"].float().to(dev).eval()
    loader = create_paired_dataloader(o.src, 320, o.bs, 32, hyp=None, rect=True, pad=0.5, workers=o.workers,
                                      train=False, rgb_swap=("/ir/", "/rgb_sa/"), prefix="win: ")[0]
    out, nb = {}, len(loader)
    for b, (im, t_ir, paths, shapes) in enumerate(loader):
        im = im.to(dev).float() / 255
        model(im); phi, _ = model.aux[0]; model.aux = None
        _, _, h, wd = im.shape
        for si, p in enumerate(paths):
            (gy, gx), (padw, padh) = shapes[si][1]
            for row in t_ir[t_ir[:, 0] == si]:
                xc, yc = float(row[2]) * wd, float(row[3]) * h
                i, j = min(int(yc / 8), phi.shape[2] - 1), min(int(xc / 8), phi.shape[3] - 1)
                f = phi[si, :, i, j].float() * 8
                out[Path(p).stem] = [float(f[0]) / gx, float(f[1]) / gy]
        if b % 50 == 0: print(f"{b}/{nb}", flush=True)
    json.dump(dict(weights=o.weights, flows=out), open(o.out, "w"))
    print("saved", len(out))

if __name__ == "__main__":
    main()
