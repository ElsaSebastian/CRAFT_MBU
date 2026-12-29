"""Why did a RT-DETR run collapse? Prints loss / validation per epoch, then checks the last weights and the size of
each layer's output on one validation batch, in fp16 (as in training) and in fp32. No training.
Usage: python rtdetr_diag.py            (rtdetr_ir_s1 and rtdetr_rgb_sa_s1)
"""
import csv
import sys
from pathlib import Path

import torch

import __main__
import train_rtdetr_craft as T
from paired_datasets import create_paired_dataloader
from utils.general import check_dataset

__main__.CRAFTRTDETR = T.CRAFTRTDETR
RUNS = Path(__file__).resolve().parents[1] / "runs"
names = sys.argv[1:] or ["rtdetr_ir_s1", "rtdetr_rgb_sa_s1"]
if __name__ == "__main__":
    for n in names:
        rows = list(csv.DictReader((RUNS / n / "results.csv").open()))
        print(f"\n== {n}: epoch:det-loss/val-AP50")
        cells = [f"{r['epoch']:>2s}:{float(r['det_total']):.1f}/{float(r['val_AP50']) * 100:.0f}" for r in rows]
        for i in range(0, len(cells), 10):
            print("  ".join(f"{c:12s}" for c in cells[i:i + 10]))
        ck = T.tload(RUNS / n / "weights" / "last.pt")
        m = ck["ema"].float()
        sd = [(k, v) for k, v in m.state_dict().items() if v.dtype.is_floating_point and v.numel()]
        print("non-finite tensors in last.pt:", sum(not bool(torch.isfinite(v).all()) for _, v in sd))
        top = sorted(((float(v.abs().max()), k) for k, v in sd if torch.isfinite(v).all()), reverse=True)[:3]
        print("largest values:", ", ".join(f"{v:.3g} {k}" for v, k in top))
        if not torch.cuda.is_available():
            continue
        o = ck["opt"]
        dd = check_dataset(o["data"])
        ir, rgb = Path(dd["path"]).name, Path(dd["rgb_path"]).name
        val = dd["val"]
        swap = (f"/{ir}/", f"/{rgb}/")
        if o.get("stage1_rgb"):        # this model was trained on RGB images
            val, swap = str(Path(dd["rgb_path"]) / Path(val).relative_to(dd["path"])), (f"/{rgb}/", f"/{ir}/")
        im = next(iter(create_paired_dataloader(val, o["imgsz"], 8, 32, hyp=None, rect=True, pad=0.5, workers=0,
                                                train=False, rgb_swap=swap)[0]))[0].cuda().float() / 255
        m = m.cuda().train()           # batch statistics, as in training
        out = {}
        hooks = [l.register_forward_hook(lambda _, __, y, i=l.i: out.__setitem__(i, y)) for l in m.ir.model[:-1]]
        for amp in (True, False):
            with torch.no_grad(), torch.autocast("cuda", enabled=amp):
                x = im[:, :3] if o["fusion"] == "none" else im
                m.ir.model[-1].eval()  # the decoder needs no targets in eval mode
                m(x)
            bad = [i for i, y in out.items() if not bool(torch.isfinite(y).all())]
            big = sorted(((float(y.float().nan_to_num(0, 0, 0).abs().max()), i) for i, y in out.items()), reverse=True)[:3]
            print(f"{'fp16' if amp else 'fp32'}: first non-finite layer {min(bad) if bad else 'none'};"
                  f" largest outputs " + ", ".join(f"{v:.3g} (layer {i})" for v, i in big))
        for h in hooks:
            h.remove()
