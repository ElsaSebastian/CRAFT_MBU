"""Params / GFLOPs / FPS for the Faster R-CNN and RT-DETR models (complexity table), same timing method as
bench_craft26_fps.py: batch 1, FP32, forward only, 50 warm-up + 300 timed runs, 3 repeats, median.

GFLOPs are counted with torch.utils.flop_counter (2 FLOPs per multiply-add, convolutions and matmuls).
CRAFT-U is measured too, with both counters, as a check that this counter matches the thop numbers we already report.
Inputs: one real IR test frame (and its RGB pair for the 6-channel models). The Faster R-CNN models resize 640x512 to
320x256 inside (our training size); the YOLO / RT-DETR models get 320x320 (as in the YOLO benchmark).

  PYTHONPATH=/home/elsas/yolonew_pkgs python bench_frcnn.py
"""
import glob, json, os, sys, time
from copy import deepcopy
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent), "/home/elsas/yolonew_pkgs"):
    if p not in sys.path:
        sys.path.append(p)
from train_frcnn import build_model  # noqa: E402
from train_frcnn_craft import CRAFTFRCNN  # noqa: E402

RUNS = Path("/home/elsas/craft_github/runs")
MBU = "/home/elsas/mbudet/MBU"
dev = torch.device("cuda:0")


def gflops(fn):
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            fn()
    return fc.get_total_flops() / 1e9


def fps(fn):
    out = []
    with torch.no_grad():
        for _ in range(3):
            for _ in range(50):
                fn()
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(300):
                fn()
            torch.cuda.synchronize(); out.append(300 / (time.perf_counter() - t))
    return sorted(out)[1], out


img = sorted(glob.glob(f"{MBU}/ir/images/test/*.jpg"))[0]
ir = TF.to_tensor(Image.open(img).convert("RGB"))
rgb = TF.to_tensor(Image.open(img.replace("/ir/", "/rgb_sa/")).convert("RGB"))
x6 = torch.cat([ir, rgb])
res = {}


def record(name, model, fn_cpu, fn_gpu, n_params):
    g = gflops(fn_cpu)
    model.to(dev)
    f, all_f = fps(fn_gpu)
    res[name] = dict(params_M=round(n_params / 1e6, 2), GFLOPs=round(g, 2), FPS_median=round(f, 1),
                     FPS_all=[round(v, 1) for v in all_f])
    print(name, res[name], flush=True)
    model.cpu(); torch.cuda.empty_cache()


# Faster R-CNN IR only
m = build_model(320, pretrained=False).eval()
m.load_state_dict(torch.load(RUNS / "frcnn_rgb_sa_s1/weights/best.pt", map_location="cpu")["model"])  # same architecture
record("Faster R-CNN IR only", m, lambda: m([ir]), lambda: m([ir.to(dev)]), sum(p.numel() for p in m.parameters()))

# CRAFT + Faster R-CNN (Fix A weights; the architecture is the same for all CRAFT variants)
c = CRAFTFRCNN(320).eval()
c.load_state_dict(torch.load(RUNS / "frcnn_craft_lowaux_s1/weights/best.pt", map_location="cpu")["model"])
record("CRAFT (Faster R-CNN)", c, lambda: c([x6]), lambda: c([x6.to(dev)]), sum(p.numel() for p in c.parameters()))

# RT-DETR-l IR only (Ultralytics), 320x320
ck = torch.load("/home/elsas/craft_mbu/runs/yolonew/rtdetr-l_ir_s1/weights/best.pt", map_location="cpu")
r = (ck.get("ema") or ck["model"]).float().eval()
xr = torch.nn.functional.interpolate(ir[None], size=(320, 320), mode="bilinear")
record("RT-DETR-l IR only", r, lambda: r(xr), lambda: r(xr.to(dev)), sum(p.numel() for p in r.parameters()))

# Check: CRAFT-U E6 with this counter vs thop (we report 9.16 GFLOPs from thop)
import thop  # noqa: E402
u = torch.load("/home/elsas/craft_mbu/runs/craftu_e6/weights/best.pt", map_location="cpu")["ema"].float().eval()
xu = torch.zeros(1, 6, 320, 320)
g_thop = 2 * thop.profile(deepcopy(u), inputs=(xu,), verbose=False)[0] / 1e9
u.aux = None
record("CRAFT-U E6 (check)", u, lambda: u(xu), lambda: u(xu.to(dev)), sum(p.numel() for p in u.parameters()))
res["CRAFT-U E6 (check)"]["GFLOPs_thop"] = round(g_thop, 2)
print("CRAFT-U thop GFLOPs", round(g_thop, 2))

out = RUNS / "eval/bench_frcnn_rtdetr.json"
json.dump(dict(image=os.path.basename(img), results=res), open(out, "w"), indent=1)
print("->", out)
