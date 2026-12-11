"""Inference only: run a trained model on the MBU test split and save, per image, the detections with conf >= 0.05
(xyxy in original 640x512 IR pixels, conf) after the same NMS as eval_craft_u.py (IoU 0.6). For CRAFT models also save
the P3 Target Alignment flow at the IR ground-truth cell (same read-out as dump_ta_flow_windows.py).
  PYTHONPATH=/home/elsas/yolonew_pkgs python dump_test_preds.py --weights ../runs/craftu_e6/weights/best.pt --out x.json"""
import argparse, json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent), "/home/elsas/yolonew_pkgs"):
    if p not in sys.path: sys.path.append(p)
from ultralytics.utils.nms import non_max_suppression  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--src", default="/home/elsas/mbudet/MBU/ir/images/test")
    ap.add_argument("--bs", type=int, default=32)
    o = ap.parse_args()
    from paired_datasets import create_paired_dataloader
    torch.set_num_threads(32)
    model = torch.load(o.weights, map_location="cpu")["ema"].float().eval()
    loader = create_paired_dataloader(o.src, 320, o.bs, 32, hyp=None, rect=True, pad=0.5, workers=0,
                                      train=False, rgb_swap=("/ir/", "/rgb_sa/"), prefix="test: ")[0]
    preds, flows, nb = {}, {}, len(loader)
    for b, (im, t_ir, paths, shapes) in enumerate(loader):
        im = im.float() / 255
        out = model(im)[0].float()
        aux = getattr(model, "aux", None)
        phi = aux[0][0] if aux else None
        model.aux = None
        out = non_max_suppression(out, 0.001, 0.6, multi_label=True, max_det=300)
        _, _, h, wd = im.shape
        for si, p in enumerate(paths):
            (gy, gx), (padw, padh) = shapes[si][1]
            d = out[si]
            d = d[d[:, 4] >= 0.05]
            preds[Path(p).stem] = [[(float(r[0]) - padw) / gx, (float(r[1]) - padh) / gy,
                                    (float(r[2]) - padw) / gx, (float(r[3]) - padh) / gy, float(r[4])] for r in d]
            if phi is not None:
                for row in t_ir[t_ir[:, 0] == si]:
                    xc, yc = float(row[2]) * wd, float(row[3]) * h
                    i, j = min(int(yc / 8), phi.shape[2] - 1), min(int(xc / 8), phi.shape[3] - 1)
                    f = phi[si, :, i, j].float() * 8
                    flows[Path(p).stem] = [float(f[0]) / gx, float(f[1]) / gy]
        if b % 10 == 0: print(f"{b}/{nb}", flush=True)
    json.dump(dict(weights=o.weights, preds=preds, flows=flows), open(o.out, "w"))
    print("saved", len(preds), len(flows))


if __name__ == "__main__":
    main()
