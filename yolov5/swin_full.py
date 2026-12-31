"""Full training of the Swin-T backbone + YOLOv5su head: 10 runs one after another, each followed by the MBU test.
  Stage 1 RGB (seed 1), then for seeds 1-3: IR only, IR only + jitter, CRAFT.
Run in the conda env, from the yolov5 folder:
  python swin_full.py              train everything (start it again after a stop: finished runs are skipped,
                                   an unfinished run starts again from epoch 0)
  python swin_full.py --summary    only print the results so far
Summary columns: best = epoch of best.pt, val0 = epochs with validation AP50 = 0, nan = epochs with a non-finite loss.
"""
import argparse
import csv
import json
import math
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KEYS = (("Overall", "AP50"), ("Overall", "AP75"), ("Overall", "AP50_95"), ("Small", "AP50"), ("TC-HARD", "AP50"))
METHODS = ("ir_only", "ir_jitter", "craft")

ap = argparse.ArgumentParser()
ap.add_argument("--summary", action="store_true")
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--max-batches", type=int, default=0, help="only to test this script")
ap.add_argument("--prefix", default="swin")
ap.add_argument("--runs", default=str(ROOT.parent / "runs"))
ap.add_argument("--attrs", default=str(ROOT / "../../craft_data/attrs/test.json"))
ap.add_argument("--min-free-gb", type=float, default=9)
opt = ap.parse_args()
RUNS = Path(opt.runs).resolve()
STAGE1 = f"{opt.prefix}_rgb_sa_s1"


def say(text):
    print(f"=== {time.strftime('%d %b %H:%M')}  {text}", flush=True)


def epochs_of(name):
    f = RUNS / name / "results.csv"
    return list(csv.DictReader(f.open())) if f.exists() else []


def attributes(name):
    return RUNS / "eval" / f"{name}_attributes.json"


def call(*args):
    return subprocess.run([sys.executable, *map(str, args)], cwd=ROOT).returncode


def test(name, stage1=False, out=None):
    """MBU test of best.pt; the result file is renamed into place only after a clean exit."""
    tmp = RUNS / "eval" / f"tmp_{name}.json"
    data = ["--data", ROOT / "data/mbu_rgb_stage1.yaml"] if stage1 else []
    rc = call("eval_craft_u.py", "--weights", RUNS / name / "weights/best.pt", "--attrs", opt.attrs, "--out", tmp, *data)
    part = RUNS / "eval" / f"tmp_{name}_attributes.json"
    if rc == 0 and part.exists():
        part.replace(out or attributes(name))
    tmp.unlink(missing_ok=True)
    return rc == 0


def run(name, flags, seed, stage1=False):
    if attributes(name).exists():
        say(f"{name} already done, skipping")
        return True
    if len(epochs_of(name)) < opt.epochs or not (RUNS / name / "weights/best.pt").exists():
        say(f"{name}: training starts")
        rc = call("train_craft_swin.py", *flags, "--ir-weights", "yolov5su.pt", "--batch-size", opt.batch_size, "--epochs",
                  opt.epochs, "--max-batches", opt.max_batches, "--seed", seed, "--project", RUNS, "--name", name, "--exist-ok")
        if rc or len(epochs_of(name)) < opt.epochs:
            say(f"*** {name}: training FAILED (exit {rc})")
            return False
    if not test(name, stage1):
        say(f"*** {name}: the test FAILED")
        return False
    say(f"{name}: finished")
    return True


def summary():
    print(f"\n{'run':22s}  AP50   AP75  AP50:95  Small  TC-HARD | epochs best val0 nan")
    for g in [[STAGE1]] + [[f"{opt.prefix}_{m}_s{s}" for s in (1, 2, 3)] for m in METHODS]:
        rows = []
        for name in g:
            if not attributes(name).exists():
                e = epochs_of(name)
                print(f"{name:22s}  " + (f"not finished ({len(e)} epochs)" if e else "not started"))
                continue
            r = json.loads(attributes(name).read_text())["results"]
            v = [r[k][m] * 100 if r.get(k) else float("nan") for k, m in KEYS]
            rows.append(v)
            e = epochs_of(name)
            health = "no results.csv"
            if e:
                fit = [float(x["fitness"]) for x in e]
                val0 = sum(float(x["val_AP50"]) == 0 for x in e)
                nan = sum(not math.isfinite(float(x["total"])) for x in e)
                health = f"{len(e):6d} {e[fit.index(max(fit))]['epoch']:>4s} {val0:4d} {nan:3d}"
            print(f"{name:22s} " + "  ".join(f"{x:5.2f}" for x in v) + " | " + health)
        if len(rows) > 1:
            print(f"{'   mean':22s} " + "  ".join(f"{st.mean(c):5.2f}" for c in zip(*rows)))
            print(f"{'   std':22s} " + "  ".join(f"{st.stdev(c):5.2f}" for c in zip(*rows)))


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
    if not (ROOT / "yolov5su.pt").exists():
        call("-c", "from ultralytics import YOLO; YOLO('yolov5su.pt')")
    if sys.platform == "win32":             # no automatic sleep while this script runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    (RUNS / "eval").mkdir(parents=True, exist_ok=True)

    smoke = "smoke_swin_craft"              # find a problem in the test step now, not after hours of training
    if (RUNS / smoke / "weights/best.pt").exists():
        say("checking the test step with the 1-epoch model (the scores are not results)")
        if not test(smoke, out=RUNS / "eval" / "tmp_check.json"):
            sys.exit("*** The test step does not work. No training was started.")
        (RUNS / "eval" / "tmp_check.json").unlink(missing_ok=True)

    failed = []
    if not run(STAGE1, ["--stage1-rgb"], 1, stage1=True):
        sys.exit("*** Stage 1 did not finish, stopping. Start the script again.")
    if float(epochs_of(STAGE1)[-1]["val_AP50"]) == 0 and not opt.max_batches:
        sys.exit("*** Stage 1 collapsed (validation AP50 is 0 at the end). Stopping before the other runs.")
    for s in (1, 2, 3):
        for m, flags in (("ir_only", ["--fusion", "none"]), ("ir_jitter", ["--fusion", "none", "--ir-jitter"]),
                         ("craft", ["--ir-jitter", "--rgb-weights", RUNS / STAGE1 / "weights/best.pt"])):
            name = f"{opt.prefix}_{m}_s{s}"
            if not run(name, flags, s):
                failed.append(name)
    summary()
    print(f"\n*** NOT FINISHED: {', '.join(failed)}. Start the script again." if failed else "\n=== ALL 10 SWIN RUNS DONE")


if __name__ == "__main__":
    summary() if opt.summary else main()
