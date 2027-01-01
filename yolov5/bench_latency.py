"""Latency table for the paper: params, GFLOPs, latency (ms per image), FPS and GPU memory of all detectors, IR only
and CRAFT (and MBUDet on YOLOv5su), measured on ONE machine with the same method. Run it on an idle GPU.

  python bench_latency.py            (from the yolov5 folder; about 5 minutes)

Method: batch 1, FP32, PyTorch, no layer fusing, 50 warm-up images, then 300 timed images (GPU synchronised before and
after each image), 3 repeats; the repeat with the median mean latency is reported. YOLO and RT-DETR get 320x320; Faster
R-CNN resizes 640x512 to 320x256 inside, as in training. Timed: the network, from the image tensor on the GPU to the raw
boxes. Faster R-CNN includes its own NMS; YOLO26s and RT-DETR need none; for YOLOv5su and Swin-T (YOLOv5su head) NMS is NOT included
(0.7-0.9 ms per image with our trained models on the H100 slice).
IR jitter is used in training only, so "IR only + jitter" costs the same as "IR only", and MBUDet + jitter as MBUDet.
Memory = peak GPU memory of tensors while detecting one image (weights included, CUDA context not included).
Speed does not depend on the weights for YOLO and RT-DETR (random weights are used). Faster R-CNN speed depends on how
many proposals survive, so trained weights are loaded when found under --runs; otherwise the row says "random".
"""
import argparse, gc, json, logging, platform, statistics, subprocess, sys, time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent), "/home/elsas/yolonew_pkgs"):
    if p not in sys.path:
        sys.path.append(p)
import train_frcnn_craft  # noqa: E402
from models.craft_swin import CRAFTSwin  # noqa: E402
from models.craft_u import CRAFTU  # noqa: E402
from models.craft_u26 import CRAFTU26  # noqa: E402
from train_frcnn import build_model  # noqa: E402
from train_rtdetr_craft import CRAFTRTDETR  # noqa: E402
try:
    from torch.utils.flop_counter import FlopCounterMode
except ImportError:
    FlopCounterMode = None


def frcnn(kind, runs):
    if kind == "ir":
        m, names = build_model(320, pretrained=False), ["frcnn_ir_s1", "frcnn_ir_s2", "frcnn_ir_s3", "frcnn_ir_jitter_s1", "frcnn_rgb_sa_s1"]
    else:
        train_frcnn_craft.build_model = lambda s, pretrained=True: build_model(s, pretrained=False)
        m, names = train_frcnn_craft.CRAFTFRCNN(320), ["frcnn_craft_lowaux_s1", "frcnn_craft_lowaux_s2", "frcnn_craft_lowaux_s3"]
    for n in names:
        w = runs / n / "weights/best.pt"
        if w.exists():
            m.load_state_dict(torch.load(w, map_location="cpu")["model"])
            return m, n
    return m, "random"


def models(runs):
    r = "random"
    yield "Faster R-CNN", "IR only", lambda: frcnn("ir", runs)
    yield "Faster R-CNN", "CRAFT", lambda: frcnn("craft", runs)
    yield "YOLOv5su", "IR only", lambda: (CRAFTU(fusion="none"), r)
    yield "YOLOv5su", "MBUDet", lambda: (CRAFTU(gate="scalar"), r)
    yield "YOLOv5su", "CRAFT", lambda: (CRAFTU(), r)
    yield "Swin-T", "IR only", lambda: (CRAFTSwin(fusion="none"), r)
    yield "Swin-T", "CRAFT", lambda: (CRAFTSwin(), r)
    yield "YOLO26s", "IR only", lambda: (CRAFTU26(fusion="none"), r)
    yield "YOLO26s", "CRAFT", lambda: (CRAFTU26(), r)
    yield "RT-DETR-l", "IR only", lambda: (CRAFTRTDETR(fusion="none"), r)
    yield "RT-DETR-l", "CRAFT", lambda: (CRAFTRTDETR(), r)


def load_images(mbu, n=20):
    files = sorted((mbu / "ir/images/test").glob("*.jpg")) if mbu else []
    if not files:
        print("No test images found, using random noise (Faster R-CNN speed would then not be right). Use --mbu.")
        return [torch.rand(6, 512, 640) for _ in range(n)]
    out = []
    for f in files[:: max(1, len(files) // n)][:n]:
        g = mbu / "rgb_sa/images/test" / f.name
        out.append(torch.cat([TF.to_tensor(Image.open(p).convert("RGB")) for p in (f, g)]))
    return out


def gpu_busy():
    try:
        u = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        return u
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbu", default="")
    ap.add_argument("--runs", default=str(ROOT.parent / "runs"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default=str(ROOT.parent / "runs/eval/bench_latency.json"))
    o = ap.parse_args()
    assert torch.cuda.is_available(), "No GPU found"
    dev = torch.device("cuda:0")
    cands = [Path(o.mbu)] if o.mbu else [ROOT.parent.parent / "craft_data/MBU", Path("/home/elsas/mbudet/MBU")]
    mbu = next((c for c in cands if (c / "ir/images/test").exists()), None)
    busy = gpu_busy()
    print(f"GPU: {torch.cuda.get_device_name(0)}   torch {torch.__version__}   use before the test: {busy}")
    big = [x.to(dev) for x in load_images(mbu)]
    small = [F.interpolate(x[None], size=(320, 320), mode="bilinear", align_corners=False) for x in big]
    rows = []
    logging.disable(logging.WARNING)            # hide the layer tables
    for det, name, make in models(Path(o.runs)):
        torch.manual_seed(0)
        try:
            m, w = make()
        except Exception as e:
            print(f"  SKIPPED {det} {name}: {type(e).__name__}: {e}")
            continue
        m = m.float().eval()
        fr = det == "Faster R-CNN"
        pre = (lambda x: [x[:3]]) if fr and name == "IR only" else (lambda x: [x]) if fr else (lambda x: x)
        inputs = [pre(x) for x in (big if fr else small)]
        params = sum(p.numel() for p in m.parameters()) / 1e6
        base = torch.cuda.memory_allocated()    # test images already on the GPU
        m = m.to(dev)
        gflops = None
        with torch.no_grad():
            m(inputs[0])                       # builds anchors etc. before counting
            m.aux = None
            if FlopCounterMode is not None:
                with FlopCounterMode(display=False) as fc:
                    m(inputs[0])
                gflops = fc.get_total_flops() / 1e9
                m.aux = None
                fc = None
            reps = []
            for rep in range(3):
                for i in range(50):
                    m(inputs[i % len(inputs)]); m.aux = None
                if rep == 0:
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                t = []
                for i in range(o.n):
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    m(inputs[i % len(inputs)]); m.aux = None
                    torch.cuda.synchronize(); t.append((time.perf_counter() - t0) * 1000)
                reps.append(t)
        reps.sort(key=statistics.mean)
        t = reps[1]
        r = dict(detector=det, model=name, params_M=round(params, 2), GFLOPs=gflops and round(gflops, 2),
                 latency_ms=round(statistics.mean(t), 2), std_ms=round(statistics.stdev(t), 2),
                 p95_ms=round(sorted(t)[int(.95 * len(t))], 2), FPS=round(1000 / statistics.mean(t), 1),
                 mem_MB=round((torch.cuda.max_memory_allocated() - base) / 2 ** 20, 0), weights=w,
                 repeats_ms=[round(statistics.mean(x), 2) for x in reps])
        rows.append(r)
        print(f"  measured {det} {name}: {r['latency_ms']} ms (repeats {r['repeats_ms']})", flush=True)
        del m, inputs
        gc.collect()
        torch.cuda.empty_cache()
    print(f"\n{'Detector':13s} {'Model':8s} Params(M)  GFLOPs  Latency(ms)     p95    FPS  Mem(MB)  weights")
    for r in rows:
        g = f"{r['GFLOPs']:7.2f}" if r["GFLOPs"] else "    n/a"
        print(f"{r['detector']:13s} {r['model']:8s} {r['params_M']:9.2f} {g}  {r['latency_ms']:6.2f}±{r['std_ms']:<5.2f} "
              f"{r['p95_ms']:6.2f} {r['FPS']:6.1f} {r['mem_MB']:8.0f}  {r['weights']}")
    spread = max(r["repeats_ms"][-1] / r["repeats_ms"][0] for r in rows)
    if spread > 1.15:
        print(f"*** Repeats differ by up to {100 * (spread - 1):.0f}%: the GPU was probably busy. Close other programs, run again.")
    Path(o.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, system=platform.system(), gpu_before=busy,
                   rows=rows), open(o.out, "w"), indent=1)
    print("saved", o.out)


if __name__ == "__main__":
    main()
