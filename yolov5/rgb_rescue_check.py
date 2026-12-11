"""Offline: does the frozen Stage-1 RGB detector see the drones that CRAFT-U E6 misses? (NO training)
Per IR drone with an RGB box: RGB detection hit = IoU>=0.5 (conf>=0.25) with its RGB box, Stage-1 RGB model, img 320."""
import json, sys
from pathlib import Path
import cv2, numpy as np, torch
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from utils.augmentations import letterbox
from utils.general import non_max_suppression, scale_coords
from utils.metrics import box_iou
from check_saliency_align import MBU, W, H, read_lab
dev = torch.device("cuda:0")
m = torch.load("/home/elsas/mbudet/runs/stage1/rgb/weights/best.pt", map_location="cpu")
m = (m.get("ema") or m["model"]).float().to(dev).eval()
rows = json.load(open(ROOT.parent / "runs/eval/diag_offset_e6_rows.json"))
attrs = json.load(open("/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/test.json"))
det = {}
for s in sorted({r["stem"] for r in rows}):
    im0 = cv2.imread(str(MBU / "rgb_sa/images/test" / f"{s}.jpg"))
    im = letterbox(im0, 320, stride=32, auto=False)[0][:, :, ::-1].transpose(2, 0, 1).copy()
    x = torch.from_numpy(im).to(dev).float()[None] / 255
    with torch.no_grad():
        p = non_max_suppression(m(x)[0], 0.25, 0.6)[0]
    scale_coords(x.shape[2:], p[:, :4], im0.shape[:2])
    det[s] = p[:, :4].cpu()
for r in rows:
    if not r["present"]:
        continue
    br = read_lab(MBU / "rgb_sa/labels/test" / f"{r['stem']}.txt")
    b = np.array(r["box"]); k = int(np.argmin(np.abs(br[:, :2] - b[:2]).sum(1)))
    cx, cy, w, h = br[k]
    g = torch.tensor([[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]])
    d = det[r["stem"]]
    r["rgb_hit"] = bool(len(d) and box_iou(g, d).max() >= 0.5)
def pct(sub): return f"n={len(sub)}  RGB detector finds {100*np.mean([r['rgb_hit'] for r in sub]):.1f}%"
P = [r for r in rows if "rgb_hit" in r]
A = lambda r: attrs.get(r["seq"], [])
for name, sub in [("all", P), ("E6 detected", [r for r in P if r["hit"]]), ("E6 missed", [r for r in P if not r["hit"]]),
                  ("E6 missed & TC-HARD", [r for r in P if not r["hit"] and "TC-HARD" in A(r)]),
                  ("TC-HARD", [r for r in P if "TC-HARD" in A(r)])]:
    print(f"{name:22s}", pct(sub))
