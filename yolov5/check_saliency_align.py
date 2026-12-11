"""Offline feasibility check (NO training): can a saliency map recover the per-drone RGB-IR offset on MBU test?

For each IR drone box that also has an RGB box (true offset t = RGB centre - IR centre, at 640x512 SA geometry):
  zero      : no alignment (offset 0)
  ta_e1     : the trained CRAFT E1 Target Alignment flow at the drone's P3 cell (what the model uses today)
  sal_peak  : peak of the RGB saliency map (box-filtered to the drone size) inside a +-R window around the IR box
  sal_ncc   : normalised cross-correlation of the IR saliency patch with the RGB saliency map inside the window
  raw_ncc   : the same NCC on raw grey levels (cross-modal appearance; expected to fail, a reference)
Saliency = centre-surround local contrast |G(s1) - G(s2)| on grey levels (modality-agnostic: a drone is a small blob that
differs from its surroundings in both IR and RGB, with either sign).
Presence check: does the best NCC score separate drones present in RGB from drones absent in RGB (AUC)?

  python check_saliency_align.py --weights ../runs/craft_e1_pixelgate/weights/best.pt
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.append(p)

MBU = Path("/home/elsas/mbudet/MBU")
W, H = 640, 512


def read_lab(p):
    if not p.exists() or p.stat().st_size == 0:
        return np.zeros((0, 4))
    a = np.loadtxt(p, ndmin=2)[:, 1:5]
    return a * [W, H, W, H]


def saliency(gray, s1=1.0, s2=6.0):
    g = gray.astype(np.float32)
    d = np.abs(cv2.GaussianBlur(g, (0, 0), s1) - cv2.GaussianBlur(g, (0, 0), s2))
    return d / (d.max() + 1e-6)


def window(cx, cy, R):
    x0, x1 = int(max(0, cx - R)), int(min(W, cx + R))
    y0, y1 = int(max(0, cy - R)), int(min(H, cy + R))
    return x0, x1, y0, y1


def ncc_offset(src, dst, box, R):
    """template = src patch around box (at least 24 px), searched in dst inside +-R; returns (dx, dy, score)."""
    cx, cy, w, h = box
    tw, th = int(max(24, 2 * w)) // 2 * 2 + 1, int(max(24, 2 * h)) // 2 * 2 + 1
    tx0, ty0 = int(round(cx - tw / 2)), int(round(cy - th / 2))
    if tx0 < 0 or ty0 < 0 or tx0 + tw > W or ty0 + th > H:
        return None
    tpl = src[ty0:ty0 + th, tx0:tx0 + tw]
    if tpl.std() < 1e-6:
        return None
    x0, x1, y0, y1 = window(cx, cy, R + max(tw, th) / 2)
    reg = dst[y0:y1, x0:x1]
    if reg.shape[0] < th or reg.shape[1] < tw:
        return None
    r = cv2.matchTemplate(reg, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(r)
    return (x0 + loc[0] + tw / 2) - cx, (y0 + loc[1] + th / 2) - cy, mx


def peak_offset(sal, box, R):
    cx, cy, w, h = box
    k = (int(max(3, w)) | 1, int(max(3, h)) | 1)
    s = cv2.blur(sal, k)
    x0, x1, y0, y1 = window(cx, cy, R)
    reg = s[y0:y1, x0:x1]
    iy, ix = np.unravel_index(np.argmax(reg), reg.shape)
    return x0 + ix - cx, y0 + iy - cy, float(reg.max())


@torch.no_grad()
def ta_flows(weights, stems):
    """CRAFT E1 TA flow (px at 640) at each IR drone centre, from the P3 block, test loader geometry (rect, 320)."""
    from paired_datasets import create_paired_dataloader
    from utils.general import check_dataset
    ck = torch.load(weights, map_location="cpu")
    model = (ck.get("ema") or ck["model"]).float().eval()
    data = check_dataset(str(ROOT / "data/mbu_paired.yaml"))
    loader = create_paired_dataloader(data["test"], 320, 16, 32, hyp=None, rect=True, pad=0.5, workers=0,
                                      train=True, rgb_swap=("/ir/", "/rgb_sa/"), prefix="test: ")[0]
    out = {}
    for im, t_ir, t_rgb, paths, shapes in loader:
        im = im.float() / 255
        model(im, val=True)
        phi = model.aux[0][0]                                     # (B,2,h,w) P3, cell units (stride 8)
        _, _, h, w = im.shape
        for si, p in enumerate(paths):
            (h0, w0), ((gy, gx), (padw, padh)) = shapes[si][0], shapes[si][1]
            for row in t_ir[t_ir[:, 0] == si]:
                xc, yc = float(row[2]) * w, float(row[3]) * h
                i, j = min(int(yc / 8), phi.shape[2] - 1), min(int(xc / 8), phi.shape[3] - 1)
                f = phi[si, :, i, j] * 8                          # px in the letterboxed 320 image
                key = (Path(p).stem, round((xc - padw) / gx), round((yc - padh) / gy))
                out[key] = (float(f[0]) / gx, float(f[1]) / gy)  # px at 640x512
        model.aux = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="")
    ap.add_argument("--R", type=int, default=96, help="search radius in px at 640 (TA reach is far smaller)")
    ap.add_argument("--out", default=str(ROOT.parent / "runs/eval/saliency_align_check.json"))
    opt = ap.parse_args()

    stems = sorted(p.stem for p in (MBU / "ir/images/test").glob("*.jpg"))
    ta = ta_flows(opt.weights, stems) if opt.weights else {}
    rows, absent = [], []
    for s in stems:
        bi = read_lab(MBU / "ir/labels/test" / f"{s}.txt")
        br = read_lab(MBU / "rgb_sa/labels/test" / f"{s}.txt")
        if len(bi) == 0:
            continue
        gi = cv2.imread(str(MBU / "ir/images/test" / f"{s}.jpg"), cv2.IMREAD_GRAYSCALE)
        gr = cv2.imread(str(MBU / "rgb_sa/images/test" / f"{s}.jpg"), cv2.IMREAD_GRAYSCALE)
        si, sr = saliency(gi), saliency(gr)
        for b in bi:
            if len(br):
                d = np.abs(br[:, :2] - b[:2])
                ok = (d[:, 0] <= W / 4) & (d[:, 1] <= H / 4)
                k = int(np.argmin(np.where(ok, d.sum(1), np.inf)))
                present = bool(ok[k])
            else:
                present = False
            r = dict(stem=s, w=float(b[2]), h=float(b[3]))
            m = ncc_offset(si, sr, b, opt.R)
            r["ncc_score"] = None if m is None else m[2]
            if not present:
                absent.append(r)
                continue
            t = br[k, :2] - b[:2]
            r["true"] = t.tolist()
            r["zero"] = [0.0, 0.0]
            pk = peak_offset(sr, b, opt.R)
            r["sal_peak"] = [pk[0], pk[1]]
            r["sal_ncc"] = None if m is None else [m[0], m[1]]
            mr = ncc_offset(gi.astype(np.float32), gr.astype(np.float32), b, opt.R)
            r["raw_ncc"] = None if mr is None else [mr[0], mr[1]]
            if ta:
                key = (s, round(b[0] * 1), round(b[1] * 1))
                f = ta.get(key)
                if f is None:   # rounding mismatch: nearest key of this image
                    cand = [(abs(k2[1] - b[0]) + abs(k2[2] - b[1]), v) for k2, v in ta.items() if k2[0] == s]
                    f = min(cand)[1] if cand else None
                r["ta_e1"] = None if f is None else list(f)
            rows.append(r)

    def stats(name, subset):
        e = [np.hypot(*(np.array(r[name]) - r["true"])) for r in subset if r.get(name) is not None]
        e = np.array(e)
        if len(e) == 0:
            return None
        return dict(n=len(e), median=float(np.median(e)), le8=float((e <= 8).mean() * 100),
                    le16=float((e <= 16).mean() * 100), mean=float(e.mean()))

    mag = np.array([np.hypot(*r["true"]) for r in rows])
    big = [r for r, m in zip(rows, mag) if m > 32]
    small = [r for r in rows if r["w"] * r["h"] < (32 * 2) ** 2 / 4]      # < 32x32 at 320 working size
    res = {"n_present": len(rows), "n_absent": len(absent), "true_offset_median_px640": float(np.median(mag)),
           "frac_offset_gt32": float((mag > 32).mean() * 100)}
    for name in ("zero", "ta_e1", "sal_peak", "sal_ncc", "raw_ncc"):
        res[name] = dict(all=stats(name, rows), offset_gt32=stats(name, big), small=stats(name, small))
    pres = np.array([r["ncc_score"] for r in rows if r["ncc_score"] is not None])
    absn = np.array([r["ncc_score"] for r in absent if r["ncc_score"] is not None])
    if len(pres) and len(absn):
        auc = float(((pres[:, None] > absn[None]).mean() + 0.5 * (pres[:, None] == absn[None]).mean()))
        res["presence_auc_ncc"] = auc
        res["ncc_score_present_mean"], res["ncc_score_absent_mean"] = float(pres.mean()), float(absn.mean())
    json.dump(res, open(opt.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
