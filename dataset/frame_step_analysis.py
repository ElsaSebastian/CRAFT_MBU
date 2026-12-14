"""Frame-step analysis (no training): why does MBUDet take 1 frame every 40, and what step is reasonable?

For every Anti-UAV300 IR video of a split and each step s, the frames 0, s, 2s, ... are what a step-s dataset would
contain. For each neighbouring pair (t, t+s) of such frames we measure
  - image change: mean absolute grey-level difference and Pearson correlation (frames resized to 160x128);
  - drone change (when the drone exists in both): centre displacement in pixels (640x512 frame) and box IoU.
A pair is "near-duplicate" when the drone box overlaps a lot (IoU > 0.5) AND the images are almost identical
(correlation > 0.98). Many near-duplicates = little new information per extra image.

  python frame_step_analysis.py --src <Anti-UAV300 root> --split train --out frame_step_train.json
"""
import argparse, json, os
from multiprocessing import Pool

import cv2
import numpy as np

STEPS = (1, 5, 10, 20, 40, 80, 160)


def box_ok(b):
    return isinstance(b, (list, tuple)) and len(b) == 4 and b[2] > 0 and b[3] > 0


def iou(a, b):
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax1, bx1) - max(a[0], b[0])), max(0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def one_video(d):
    cap = cv2.VideoCapture(os.path.join(d, "infrared.mp4"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (160, 128), interpolation=cv2.INTER_AREA))
    gt = json.load(open(os.path.join(d, "infrared.json")))
    rects, exist = gt["gt_rect"], gt.get("exist", [1] * len(gt["gt_rect"]))
    n = min(len(frames), len(rects))
    F = np.stack(frames[:n]).astype(np.float32)
    out = {}
    for s in STEPS:
        idx = list(range(0, n, s))
        mad, corr, disp, ious, dup = [], [], [], [], []
        for a, b in zip(idx[:-1], idx[1:]):
            x, y = F[a].ravel(), F[b].ravel()
            m = float(np.abs(x - y).mean())
            c = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else 1.0
            mad.append(m); corr.append(c)
            ra, rb = rects[a], rects[b]
            if exist[a] and exist[b] and box_ok(ra) and box_ok(rb):
                ca = (ra[0] + ra[2] / 2, ra[1] + ra[3] / 2); cb = (rb[0] + rb[2] / 2, rb[1] + rb[3] / 2)
                disp.append(float(np.hypot(ca[0] - cb[0], ca[1] - cb[1])))
                ious.append(iou(ra, rb))
                dup.append(ious[-1] > 0.5 and c > 0.98)
        out[s] = dict(n_frames=len(idx), mad=mad, corr=corr, disp=disp, iou=ious, dup=dup)
    return os.path.basename(d), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    vids = sorted(os.path.join(a.src, a.split, v) for v in os.listdir(os.path.join(a.src, a.split)))
    with Pool(a.workers) as p:
        per = dict(p.map(one_video, vids))
    summary = {}
    for s in STEPS:
        cat = lambda k: [v for vid in per.values() for v in vid[s][k]]  # noqa: E731
        disp, ious, dup, corr, mad = cat("disp"), cat("iou"), cat("dup"), cat("corr"), cat("mad")
        summary[s] = dict(
            step=s, seconds=s / 20, images=sum(vid[s]["n_frames"] for vid in per.values()),
            median_disp_px=round(float(np.median(disp)), 2), mean_disp_px=round(float(np.mean(disp)), 2),
            median_iou=round(float(np.median(ious)), 3), pct_iou_gt_0_5=round(100 * float(np.mean(np.array(ious) > 0.5)), 1),
            median_corr=round(float(np.median(corr)), 4), median_mad=round(float(np.median(mad)), 2),
            pct_near_duplicate=round(100 * float(np.mean(dup)), 1), pairs_with_drone=len(disp))
        print(summary[s], flush=True)
    json.dump(dict(split=a.split, n_videos=len(vids), summary=summary), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
