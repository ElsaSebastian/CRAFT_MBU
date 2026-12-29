"""One-screen summary of all RT-DETR runs: test results, mean +- std over seeds, and training health.
best    epoch of best.pt (highest validation fitness)
val0    epochs with validation AP50 = 0 (broken BatchNorm statistics: such a run is not valid)
nan     epochs in which at least one batch had a non-finite loss (that update is skipped)
Usage: python rtdetr_summary.py [runs folder]
"""
import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "runs"
KEYS = (("Overall", "AP50"), ("Overall", "AP75"), ("Overall", "AP50_95"), ("Small", "AP50"), ("TC-HARD", "AP50"))
GROUPS = (                  # rtdetr_ir_s1 collapsed (val AP 0 from epoch 22) and is replaced by its rerun
    ("rtdetr_rgb_sa_s1",), ("rtdetr_rgb_sa_rerun_s1",),
    ("rtdetr_ir_rerun_s1", "rtdetr_ir_s2", "rtdetr_ir_s3"),
    tuple(f"rtdetr_ir_jitter_s{s}" for s in (1, 2, 3)),
    tuple(f"rtdetr_craft_fp32_s{s}" for s in (1, 2, 3)),
    tuple(f"rtdetr_craft_rerun_s{s}" for s in (1, 2, 3)))

print(f"{'run':22s}  AP50   AP75  AP50:95  Small  TC-HARD | epochs best val0 nan")
for g in GROUPS:
    rows = []
    for name in g:
        f = RUNS / "eval" / f"{name}_attributes.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())["results"]
        v = [r[k][m] * 100 for k, m in KEYS]
        rows.append(v)
        health = "no results.csv"
        c = RUNS / name / "results.csv"
        if c.exists():
            e = list(csv.DictReader(c.open()))
            fit = [float(x["fitness"]) for x in e]
            best = e[fit.index(max(fit))]["epoch"]
            val0 = sum(float(x["val_AP50"]) == 0 for x in e)
            nan = sum(not math.isfinite(float(x["det_total"])) for x in e)
            health = f"{len(e):6d} {best:>4s} {val0:4d} {nan:3d}"
        print(f"{name:22s} " + "  ".join(f"{x:5.2f}" for x in v) + " | " + health)
    if len(rows) > 1:
        print(f"{'   mean':22s} " + "  ".join(f"{st.mean(c):5.2f}" for c in zip(*rows)))
        print(f"{'   std':22s} " + "  ".join(f"{st.stdev(c):5.2f}" for c in zip(*rows)))
