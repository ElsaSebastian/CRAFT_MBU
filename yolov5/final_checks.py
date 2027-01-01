"""Last measurements on the trained RT-DETR-l and Swin-T models. No training. Run in the conda env, from the yolov5 folder:
  python final_checks.py               latency of all detectors, then correct / missed / false detections (GPU must be idle)
  python final_checks.py --summary     only print the detection table again
Error analysis, as for the other detectors: threshold of every model = best F1 on VAL; a detection is correct at IoU >= 0.5
(highest confidence first, one per drone). TP / FN = drones found / missed, FP = false boxes, TN = frames without a drone and
without a detection. All values are means over seeds. Finished models are skipped when the script is started again.
"""
import argparse
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--summary", action="store_true")
ap.add_argument("--no-latency", action="store_true")
ap.add_argument("--runs", default=str(ROOT.parent / "runs"))
ap.add_argument("--attrs", default=str(ROOT / "../../craft_data/attrs/test.json"))
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--min-free-gb", type=float, default=6)
opt = ap.parse_args()
RUNS = Path(opt.runs).resolve()
OUT = RUNS / "error_analysis"
S = (1, 2, 3)
GROUPS = {
    "RT-DETR-l IR only": ["rtdetr_ir_rerun_s1", "rtdetr_ir_s2", "rtdetr_ir_s3"],
    "RT-DETR-l IR + jitter": [f"rtdetr_ir_jitter_s{i}" for i in S],
    "RT-DETR-l CRAFT": [f"rtdetr_craft_rerun_s{i}" for i in S],
    "Swin-T IR only": [f"swin_ir_only_s{i}" for i in S],
    "Swin-T IR + jitter": [f"swin_ir_jitter_s{i}" for i in S],
    "Swin-T CRAFT": [f"swin_craft_s{i}" for i in S],
}


def match(pred, gt, thr):
    """pred (n,6) xyxy conf cls, gt (m,5) cls xyxy. Returns found flag per drone and [confidence, correct] per kept box."""
    from utils.metrics import box_iou
    pred = pred[pred[:, 4].argsort(descending=True)]
    pred = pred[pred[:, 4] >= thr]
    found, dets = [False] * len(gt), []
    iou = box_iou(pred[:, :4], gt[:, 1:]).tolist() if len(pred) and len(gt) else [[]] * len(pred)
    for i in range(len(pred)):
        cand = [(v, k) for k, v in enumerate(iou[i]) if v >= 0.5 and not found[k]]
        if cand:
            found[max(cand)[1]] = True
        dets.append([float(pred[i, 4]), bool(cand)])
    return found, dets


def best_f1_threshold(images):
    dets = sorted((x for d in images for x in match(d["pred"], d["gt"], 0.0)[1]), key=lambda x: -x[0])
    n, tp, best = sum(len(d["gt"]) for d in images), 0, (-1.0, 0.0)
    for i, (c, ok) in enumerate(dets):
        tp += ok
        best = max(best, (2 * tp / (i + 1 + n), c))
    return best[1]


def analyse():
    import __main__
    import torch
    import train_rtdetr_craft as T
    from eval_craft_u import predict as predict_yolo
    from eval_mbudet_attributes import score
    from paired_datasets import create_paired_dataloader
    from utils.general import check_dataset
    __main__.CRAFTRTDETR = T.CRAFTRTDETR            # these checkpoints were saved from the training script (__main__)
    device = torch.device("cuda:0")
    data = check_dataset(str(ROOT / "data/mbu_paired.yaml"))
    swap = ("/" + Path(data["path"]).name + "/", "/" + Path(data["rgb_path"]).name + "/")
    loaders = {}
    OUT.mkdir(parents=True, exist_ok=True)
    for group, runs in GROUPS.items():
        for run in runs:
            f, w = OUT / f"{run}.json", RUNS / run / "weights/best.pt"
            if f.exists():
                print(f"{run}: already done, skipping")
                continue
            if not w.exists():
                print(f"*** {run}: {w} not found")
                continue
            model = T.tload(w)["ema"].float().to(device).eval()
            predict = T.predict if group.startswith("RT-DETR") else predict_yolo
            for split in ("val", "test"):
                if split not in loaders:
                    loaders[split] = create_paired_dataloader(
                        data[split], 320, opt.batch_size, 32, hyp=None, rect=True, pad=0.5, workers=2, train=False,
                        rgb_swap=swap, prefix=f"{split}: ")
                loader, ds = loaders[split]
                images = predict(model, loader, device)
                stems = [Path(p).stem for p in ds.img_files]
                assert len(stems) == len(images) and all(s.rsplit("_", 1)[0] == d["seq"] for s, d in zip(stems, images))
                if split == "val":
                    thr = best_f1_threshold(images)
            ap50 = score(images)["AP50"]
            ref = RUNS / "eval" / f"{run}_attributes.json"
            saved = json.loads(ref.read_text())["results"]["Overall"]["AP50"] if ref.exists() else None
            res = {}
            for s, d in zip(stems, images):
                found, dets = match(d["pred"], d["gt"], thr)
                small = [float((b[3] - b[1]) * (b[4] - b[2])) < 32 ** 2 for b in d["gt"]]
                res[s] = dict(found=found, small=small, fp=sum(not ok for _, ok in dets))
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(run=run, thr=thr, AP50=ap50, images=res)))
            tmp.replace(f)
            bad = saved is None or abs(ap50 - saved) > 0.003
            print(f"{run}: threshold {thr:.3f}  AP50 {ap50 * 100:.2f} (saved {'none' if saved is None else f'{saved * 100:.2f}'})"
                  + ("  *** DIFFERENT" if bad else ""), flush=True)
            del model
            torch.cuda.empty_cache()


def summary():
    attrs = json.loads(Path(opt.attrs).read_text())
    hard = lambda s: "TC-HARD" in attrs.get(s.rsplit("_", 1)[0], [])  # noqa: E731
    print(f"\n{'mean over seeds':22s} seeds     TP     FN     FP    TN |  Prec   Rec    F1 | Rec small  Rec TC-HARD")
    missed = {}
    for group, runs in GROUPS.items():
        R = [json.loads((OUT / f"{r}.json").read_text())["images"] for r in runs if (OUT / f"{r}.json").exists()]
        if not R:
            print(f"{group:22s} not done")
            continue
        rows = []
        for I in R:
            g = [(f, sm, hard(s)) for s, d in I.items() for f, sm in zip(d["found"], d["small"])]
            tp, fp = sum(f for f, _, _ in g), sum(d["fp"] for d in I.values())
            rec = lambda x: 100 * sum(x) / max(1, len(x))  # noqa: E731
            p, r = 100 * tp / max(1, tp + fp), 100 * tp / len(g)
            rows.append((tp, len(g) - tp, fp, sum(not d["found"] and not d["fp"] for d in I.values()), p, r,
                         2 * p * r / max(1e-9, p + r), rec([f for f, sm, _ in g if sm]), rec([f for f, _, h in g if h])))
        m = [st.mean(c) for c in zip(*rows)]
        print(f"{group:22s} {len(R):5d} " + " ".join(f"{v:6.0f}" for v in m[:3]) + f" {m[3]:5.1f} | "
              + " ".join(f"{v:5.1f}" for v in m[4:7]) + f" | {m[7]:9.1f}  {m[8]:11.1f}")
        missed[group] = {s for s in R[0] if R[0][s]["found"] and sum(not all(I[s]["found"]) for I in R) * 2 > len(R)}
    print("\nframes missed by most seeds: " + ", ".join(f"{g} {len(v)}" for g, v in missed.items()))
    a, b = missed.get("RT-DETR-l CRAFT"), missed.get("Swin-T CRAFT")
    if a and b:
        print(f"missed by both RT-DETR-l CRAFT and Swin-T CRAFT: {len(a & b)}")
    small = RUNS / "error_analysis" / "missed_frames_rtdetr_swin.json"
    small.write_text(json.dumps({g: sorted(v) for g, v in missed.items()}))
    print("list of missed frames:", small)


def main():
    import torch
    if not torch.cuda.is_available():
        sys.exit("*** No GPU found. Is the conda env active?")
    free = torch.cuda.mem_get_info()[0] / 2 ** 30
    print(f"free GPU memory {free:.1f} GB")
    if free < opt.min_free_gb:
        sys.exit("*** The GPU is busy. Nothing was started.")
    if not Path(opt.attrs).exists():
        sys.exit(f"*** Attribute file not found: {opt.attrs}")
    if not opt.no_latency:
        out = RUNS / "eval/bench_latency_all.json"
        if subprocess.run([sys.executable, "bench_latency.py", "--runs", str(RUNS), "--out", str(out)], cwd=ROOT).returncode:
            print("*** The latency test FAILED, going on with the error analysis")
    analyse()
    summary()
    todo = [r for v in GROUPS.values() for r in v if not (OUT / f"{r}.json").exists()]
    print(f"\n*** NOT FINISHED: {', '.join(todo)}" if todo else "\n=== FINAL CHECKS DONE")


if __name__ == "__main__":
    summary() if opt.summary else main()
