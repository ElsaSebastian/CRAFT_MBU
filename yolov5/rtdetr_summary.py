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
GROUPS = ("rtdetr_rgb_sa", "rtdetr_ir", "rtdetr_ir_jitter", "rtdetr_craft_fp32")

print(f"{'run':22s}  AP50   AP75  AP50:95  Small  TC-HARD | epochs best val0 nan")
for g in GROUPS:
    rows = []
    for s in (1, 2, 3):
        f = RUNS / "eval" / f"{g}_s{s}_attributes.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())["results"]
        v = [r[k][m] * 100 for k, m in KEYS]
        rows.append(v)
        health = "no results.csv"
        c = RUNS / f"{g}_s{s}" / "results.csv"
        if c.exists():
            e = list(csv.DictReader(c.open()))
            fit = [float(x["fitness"]) for x in e]
            best = e[fit.index(max(fit))]["epoch"]
            val0 = sum(float(x["val_AP50"]) == 0 for x in e)
            nan = sum(not math.isfinite(float(x["det_total"])) for x in e)
            health = f"{len(e):6d} {best:>4s} {val0:4d} {nan:3d}"
        print(f"{g + '_s' + str(s):22s} " + "  ".join(f"{x:5.2f}" for x in v) + " | " + health)
    if len(rows) > 1:
        print(f"{'   mean':22s} " + "  ".join(f"{st.mean(c):5.2f}" for c in zip(*rows)))
        print(f"{'   std':22s} " + "  ".join(f"{st.stdev(c):5.2f}" for c in zip(*rows)))
