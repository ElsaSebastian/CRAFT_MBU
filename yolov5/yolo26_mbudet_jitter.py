"""MBUDet fusion + IR jitter on YOLO26s, seeds 1-3, each followed by the MBU test. This is the fair control for CRAFT on YOLO26s:
the only difference is the gate (MBUDet: one weight per image, CRAFT: one weight per pixel). Same frozen RGB weights as CRAFT.
Needs the RGB Stage-1 file yolo26s_rgb_sa_s1.pt in the craft_data folder. Run in the conda env, from the yolov5 folder:
  python yolo26_mbudet_jitter.py --smoke      short test (1 epoch, 20 batches, then the test step); the scores are not results
  python yolo26_mbudet_jitter.py              all 3 seeds (start again after a stop: finished seeds are skipped)
  python yolo26_mbudet_jitter.py --summary    only print the results so far
"""
import argparse
import csv
import hashlib
import json
import math
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEYS = (("Overall", "P"), ("Overall", "R"), ("Overall", "AP50"), ("Overall", "AP75"), ("Overall", "AP50_95"),
        ("Small", "AP50"), ("TC-HARD", "AP50"))
SHA = {"rgb": "cf7c05244c56efc38e4cde41c520f270e397c2af734faeb361b38477247f7519",
       "ir": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b"}       # the files used for CRAFT on YOLO26s

ap = argparse.ArgumentParser()
ap.add_argument("--summary", action="store_true")
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--runs", default=str(ROOT.parent / "runs"))
ap.add_argument("--rgb-weights", default=str(ROOT / "../../craft_data/yolo26s_rgb_sa_s1.pt"))
ap.add_argument("--ir-weights", default=str(ROOT / "yolo26s.pt"))
ap.add_argument("--attrs", default=str(ROOT / "../../craft_data/attrs/test.json"))
ap.add_argument("--min-free-gb", type=float, default=6)
opt = ap.parse_args()
RUNS = Path(opt.runs).resolve()
RGB, IR = Path(opt.rgb_weights).resolve(), Path(opt.ir_weights).resolve()
NAMES = [f"yolo26s_mbudet_jitter_s{s}" for s in (1, 2, 3)]


def say(text):
    print(f"=== {time.strftime('%d %b %H:%M')}  {text}", flush=True)


def epochs_of(name):
    f = RUNS / name / "results.csv"
    return list(csv.DictReader(f.open())) if f.exists() else []


def attributes(name):
    return RUNS / "eval" / f"{name}_attributes.json"


def call(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT).returncode


def run(name, seed, epochs, max_batches=0):
    if attributes(name).exists() and not max_batches:
        say(f"{name} already done, skipping")
        return True
    if max_batches or len(epochs_of(name)) < epochs or not (RUNS / name / "weights/best.pt").exists():
        say(f"{name}: training starts")
        rc = call("train_craft_u26.py", "--gate", "scalar", "--ir-jitter", "--ir-weights", IR, "--rgb-weights", RGB, "--epochs",
                  epochs, "--batch-size", opt.batch_size, "--max-batches", max_batches, "--seed", seed, "--project", RUNS, "--name", name, "--exist-ok")
        if rc or len(epochs_of(name)) < epochs:
            say(f"*** {name}: training FAILED (exit {rc})")
            return False
    tmp = RUNS / "eval" / f"tmp_{name}.json"           # renamed into place only after a clean exit
    part = RUNS / "eval" / f"tmp_{name}_attributes.json"
    rc = call("eval_craft_u.py", "--weights", RUNS / name / "weights/best.pt", "--attrs", opt.attrs, "--out", tmp)
    ok = rc == 0 and part.exists()
    tmp.unlink(missing_ok=True)
    if ok:
        part.unlink() if max_batches else part.replace(attributes(name))
    say(f"{name}: finished" if ok else f"*** {name}: the test FAILED")
    return ok


def summary():
    print(f"\n{'run':27s}   P      R    AP50   AP75  AP50:95  Small  TC-HARD | epochs best val0 nan")
    rows = []
    for name in NAMES:
        e = epochs_of(name)
        if not attributes(name).exists():
            print(f"{name:27s} " + (f"not finished ({len(e)} epochs)" if e else "not started"))
            continue
        r = json.loads(attributes(name).read_text())["results"]
        v = [r[k][m] * 100 for k, m in KEYS]
        rows.append(v)
        health = ""
        if e:
            fit = [float(x["fitness"]) for x in e]
            health = (f"{len(e):6d} {e[fit.index(max(fit))]['epoch']:>4s} {sum(float(x['val_AP50']) == 0 for x in e):4d} "
                      f"{sum(not math.isfinite(float(x['total'])) for x in e):3d}")
        print(f"{name:27s} " + "  ".join(f"{x:5.2f}" for x in v) + " | " + health)
    if len(rows) > 1:
        print(f"{'   mean':27s} " + "  ".join(f"{st.mean(c):5.2f}" for c in zip(*rows)))
        print(f"{'   std':27s} " + "  ".join(f"{st.stdev(c):5.2f}" for c in zip(*rows)))


def main():
    import torch
    if not torch.cuda.is_available():
        sys.exit("*** No GPU found. Is the conda env active?")
    free = torch.cuda.mem_get_info()[0] / 2 ** 30
    print(f"free GPU memory {free:.1f} GB")
    if free < opt.min_free_gb:
        sys.exit("*** The GPU is busy. Nothing was started.")
    if not IR.exists():
        call("-c", "from ultralytics import YOLO; YOLO('yolo26s.pt')")
    for f, k in ((RGB, "rgb"), (IR, "ir")):
        if not f.exists():
            sys.exit(f"*** File not found: {f}")
        if hashlib.sha256(f.read_bytes()).hexdigest() != SHA[k]:
            sys.exit(f"*** {f.name} is not the same file as in the CRAFT runs. Nothing was started.")
    if not Path(opt.attrs).exists():
        sys.exit(f"*** Attribute file not found: {opt.attrs}")
    if sys.platform == "win32":             # no automatic sleep while this script runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    (RUNS / "eval").mkdir(parents=True, exist_ok=True)
    if opt.smoke:
        ok = run("smoke_yolo26s_mbudet_jitter", 1, 1, max_batches=20)
        print("\n=== YOLO26S MBUDET TEST OK" if ok else "\n*** The short test FAILED")
        sys.exit(0 if ok else 1)
    failed = [n for s, n in enumerate(NAMES, 1) if not run(n, s, opt.epochs)]
    summary()
    print(f"\n*** NOT FINISHED: {', '.join(failed)}. Start the script again." if failed else "\n=== ALL 3 MBUDET + JITTER RUNS DONE")


if __name__ == "__main__":
    summary() if opt.summary else main()
