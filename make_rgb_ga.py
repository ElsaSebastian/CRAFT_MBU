"""
E0, geometric pre-alignment (GA): an alternative to SA.

SA resizes the whole 1920x1080 RGB frame to 640x512, i.e. x scale 3.0 and y scale 2.11 RGB px per IR px. The real
camera geometry (fitted on TRAIN labels only) is close to a uniform 2.5 with a shift, so SA leaves a systematic
offset (median ~41 IR px). GA crops from the original RGB frame the region the IR camera sees, according to a global
per-axis linear map fitted on the train split:
    X_rgb = sx * U_ir + tx,   Y_rgb = sy * V_ir + ty        (continuous pixel coordinates, IR frame 640x512)
and resizes it ONCE, straight to the final network size (default 320x256), as the MBUDet paper asks (no double
resize). Parts of the IR view the RGB camera does not cover are filled with grey 114 (YOLOv5 pad value).
RGB labels are mapped into the same IR-frame geometry (normalised to the IR frame); boxes whose centre falls outside
the frame are dropped (the drone is not visible in RGB there), the rest are clipped.

  python make_rgb_ga.py --mbu /home/elsas/mbudet/MBU --out-w 320 --out-h 256
  ->  MBU/rgb_ga/{images,labels}/{train,val,test}/  and  MBU/rgb_ga/ga_params.json
Val/test labels are never used for the fit.
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

IR_W, IR_H, RGB_W, RGB_H = 640, 512, 1920, 1080
PAD = 114


def read_box(f):
    if not os.path.exists(f):
        return None
    v = open(f).read().split()
    return [float(x) for x in v[1:5]] if len(v) >= 5 else None


def fit(mbu):
    """Robust per-axis least squares on train pairs where the drone is labelled in both IR and RGB."""
    P = []
    for f in sorted(glob.glob(os.path.join(mbu, "ir", "labels", "train", "*.txt"))):
        a, b = read_box(f), read_box(f.replace(os.sep + "ir" + os.sep, os.sep + "rgb" + os.sep))
        if a and b:
            P.append(a + b)
    P = np.array(P)
    out = {"n_pairs": len(P)}
    for ax, (ci, L_ir, L_rgb) in {"x": (0, IR_W, RGB_W), "y": (1, IR_H, RGB_H)}.items():
        u, v = P[:, ci] * L_ir, P[:, 4 + ci] * L_rgb
        keep = np.ones(len(u), bool)
        for _ in range(2):                                   # refit without the worst 10 % residuals
            A = np.vstack([u[keep], np.ones(keep.sum())]).T
            (s, t), *_ = np.linalg.lstsq(A, v[keep], rcond=None)
            r = np.abs(v - (s * u + t))
            keep = r <= np.percentile(r, 90)
        out["s" + ax], out["t" + ax] = float(s), float(t)
        out["resid_median_ir_px_" + ax] = float(np.median(r) / s)
    return out


def job(args):
    src, dst, g, ow, oh = args
    if os.path.exists(dst):
        return
    im = cv2.imread(src)
    x0, x1 = g["tx"], g["sx"] * IR_W + g["tx"]
    y0, y1 = g["ty"], g["sy"] * IR_H + g["ty"]
    X0, X1, Y0, Y1 = int(round(x0)), int(round(x1)), int(round(y0)), int(round(y1))
    pl, pt = max(0, -X0), max(0, -Y0)
    pr, pb = max(0, X1 - RGB_W), max(0, Y1 - RGB_H)
    im = cv2.copyMakeBorder(im, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(PAD, PAD, PAD))
    crop = im[Y0 + pt:Y1 + pt, X0 + pl:X1 + pl]
    cv2.imwrite(dst, cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])


def map_label(src, dst, g):
    b = read_box(src)
    lines = []
    if b:
        xc, yc = (b[0] * RGB_W - g["tx"]) / g["sx"] / IR_W, (b[1] * RGB_H - g["ty"]) / g["sy"] / IR_H
        w, h = b[2] * RGB_W / g["sx"] / IR_W, b[3] * RGB_H / g["sy"] / IR_H
        if 0 <= xc <= 1 and 0 <= yc <= 1:
            xa, ya, xb, yb = max(0, xc - w / 2), max(0, yc - h / 2), min(1, xc + w / 2), min(1, yc + h / 2)
            lines.append(f"0 {(xa + xb) / 2:.6f} {(ya + yb) / 2:.6f} {xb - xa:.6f} {yb - ya:.6f}")
    with open(dst, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return bool(b), bool(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbu", default="/home/elsas/mbudet/MBU")
    ap.add_argument("--name", default="rgb_ga")
    ap.add_argument("--out-w", type=int, default=320)
    ap.add_argument("--out-h", type=int, default=256)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    root = os.path.join(a.mbu, a.name)
    g = fit(a.mbu)
    g.update(out_w=a.out_w, out_h=a.out_h)
    os.makedirs(root, exist_ok=True)
    json.dump(g, open(os.path.join(root, "ga_params.json"), "w"), indent=1)
    print("fit (train only):", g)
    jobs, stats = [], {}
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(root, kind, split), exist_ok=True)
        for f in sorted(glob.glob(os.path.join(a.mbu, "ir", "images", split, "*.jpg"))):
            stem = os.path.basename(f)
            src = os.path.join(a.mbu, "rgb", "images", split, stem)
            jobs.append((src, os.path.join(root, "images", split, stem), g, a.out_w, a.out_h))
            lab = stem[:-4] + ".txt"
            had, kept = map_label(os.path.join(a.mbu, "rgb", "labels", split, lab),
                                  os.path.join(root, "labels", split, lab), g)
            s = stats.setdefault(split, [0, 0, 0])
            s[0] += 1; s[1] += had; s[2] += kept
    print("labels (frames, rgb boxes, kept in IR view):", stats)
    with Pool(a.workers) as p:
        p.map(job, jobs, chunksize=32)
    print("wrote", len(jobs), "GA RGB frames at", (a.out_w, a.out_h), "to", root)
