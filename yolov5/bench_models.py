"""Params / FLOPs / FPS / GPU memory for the paper's Table-1 columns.
Same machine for every model: batch 1, input 320x320, FP32, forward only (no NMS), 50 warm-up + 300 timed runs.
Params = all parameters including the frozen RGB branch (as MBUDet counts them). FLOPs = 2 x thop MACs.
  PYTHONPATH=/home/elsas/yolonew_pkgs python bench_models.py
"""
import json, sys, time
from copy import deepcopy
from pathlib import Path
import torch, thop
ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent), "/home/elsas/yolonew_pkgs"):
    if p not in sys.path: sys.path.append(p)
R = "/home/elsas/craft_mbu/runs/"
MODELS = [("YOLOv5s(IR)†", "/home/elsas/yolov5_baseline/runs/train/ir_baseline/weights/best.pt", 3),
          ("MBUDet†", "/home/elsas/mbudet/runs/stage2/mbudet_lf0.1/weights/best.pt", 6),
          ("CRAFT E1", R + "craft_e1_pixelgate/weights/best.pt", 6),
          ("CRAFT E6", R + "craft_e6_jitter/weights/best.pt", 6),
          ("IR-only-U", R + "craftu_s1_ironly/weights/best.pt", 3),
          ("MBUDet-U", R + "mbudetu_scalar/weights/best.pt", 6),
          ("CRAFT-U E1", R + "craftu_e1/weights/best.pt", 6),
          ("CRAFT-U E6", R + "craftu_e6/weights/best.pt", 6)]
dev = torch.device("cuda:0")
out = {}
for name, w, ch in MODELS:
    ck = torch.load(w, map_location="cpu")
    m = (ck.get("ema") or ck["model"]).float().eval()
    params = sum(p.numel() for p in m.parameters()) / 1e6
    x = torch.zeros(1, ch, 320, 320)
    try:
        macs = thop.profile(deepcopy(m), inputs=(x,), verbose=False)[0]
        gflops = 2 * macs / 1e9
    except Exception as e:
        print(name, "thop failed", e); gflops = None
    m = m.to(dev); x = x.to(dev)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.no_grad():
        for _ in range(50):
            m(x); m.aux = None
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(300):
            m(x); m.aux = None
        torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 300
    mem = torch.cuda.max_memory_allocated() / 2**20
    out[name] = dict(params_M=round(params, 2), GFLOPs=gflops and round(gflops, 2), FPS=round(1 / dt, 1),
                     mem_MB=round(mem, 1))
    print(name, out[name], flush=True)
    del m; torch.cuda.empty_cache()
json.dump(out, open(R + "eval/bench_models.json", "w"), indent=1)
