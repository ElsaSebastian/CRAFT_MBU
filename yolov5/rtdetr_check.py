"""Check a CRAFT RT-DETR checkpoint for the 'val AP 0.0' problem.
Prints: non-finite weights/buffers, and whether eval-mode / train-mode outputs on a few val batches are finite.
Usage: python rtdetr_check.py ..\\runs\\rtdetr_craft_s1\\weights\\last.pt
"""
import sys
from pathlib import Path

import torch

sys.argv += [] if len(sys.argv) > 1 else ["../runs/rtdetr_craft_s1/weights/last.pt"]
import json  # noqa: E402

import __main__  # noqa: E402
import train_rtdetr_craft as T  # noqa: E402

__main__.CRAFTRTDETR = T.CRAFTRTDETR      # the checkpoint was saved from the training script (__main__)

# 1) test results of all RT-DETR runs so far
for f in sorted(Path("../runs/eval").glob("rtdetr_*_attributes.json")):
    r = json.load(open(f))["results"]
    g = lambda k, m="AP50": "n/a" if r.get(k) is None else f"{r[k][m] * 100:.1f}"  # noqa: E731
    print(f"{f.name[:-16]:22s} AP50 {g('Overall')}  AP75 {g('Overall', 'AP75')}  AP50:95 {g('Overall', 'AP50_95')}"
          f"  Small {g('Small')}  TC-HARD {g('TC-HARD')}")
print()
from utils.general import check_dataset  # noqa: E402
from paired_datasets import create_paired_dataloader  # noqa: E402

ck = T.tload(sys.argv[1])
print("checkpoint epoch", ck["epoch"], "best_fitness", ck["best_fitness"])
m = ck["ema"].float()
bad = [(k, int((~torch.isfinite(v)).sum())) for k, v in m.state_dict().items()
       if v.dtype.is_floating_point and not torch.isfinite(v).all()]
print("non-finite tensors:", len(bad))
for k, n in bad[:30]:
    print("   ", k, n)
big = sorted(((float(v.abs().max()), k) for k, v in m.state_dict().items() if v.dtype.is_floating_point and v.numel()),
             reverse=True)[:8]
print("largest |values|:")
for v, k in big:
    print(f"    {v:.3g}  {k}")

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
m = m.to(dev)
o = ck["opt"]
dd = check_dataset(o["data"])
swap = ("/" + Path(dd["path"]).name + "/", "/" + Path(dd["rgb_path"]).name + "/")
loader = create_paired_dataloader(dd["val"], o["imgsz"], 8, 32, hyp=None, rect=True, pad=0.5, workers=0,
                                  train=False, rgb_swap=swap)[0]
for mode in ("eval", "train"):
    m.train(mode == "train")
    with torch.no_grad():
        for bi, (im, t, paths, shapes) in enumerate(loader):
            im = im.to(dev).float() / 255
            if mode == "eval":
                out = m(im)[0]
                sc = out[..., 4]
                print(f"[{mode}] batch {bi}: finite {bool(torch.isfinite(out).all())}  score max {float(sc.nan_to_num(-1).max()):.4f}"
                      f"  boxes>0.001 {int((sc > 0.001).sum())}")
            else:
                out = m(im, T.make_targets(t.to(dev), im.shape[0]))
                print(f"[{mode}] batch {bi}: finite {all(bool(torch.isfinite(p).all()) for p in out[:4])}")
            if m.aux:
                for k, (phi, w) in enumerate(m.aux):
                    print(f"     level {k}: offset finite {bool(torch.isfinite(phi).all())} |max| {float(phi.abs().nan_to_num(0).max()):.3g}"
                          f"  gate finite {bool(torch.isfinite(w).all())}")
            m.aux = None
            if bi >= 1:
                break
