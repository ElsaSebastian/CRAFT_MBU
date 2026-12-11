"""Offline feasibility check (NO training): can FROZEN SAM features recover the per-drone RGB-IR offset on MBU test,
better than what we already have?

Why: MM-SAM (ICLR'25 sub.) claims SAM's embedding space is shareable across RGB and thermal; SAMIR (arXiv 2509.13629)
uses frozen SAM features for (single-modality) registration. Neither tests MISALIGNED RGB-thermal pairs. This script
measures it directly, before any model is designed.

For each IR drone box that also has an RGB box (true offset t = RGB centre - IR centre, px at 640x512 SA geometry,
exactly as check_saliency_align.py / diag_offset_e6.py):
  zero      : no alignment
  ta_e6     : CRAFT-U E6 Target Alignment error (read from runs/eval/diag_offset_e6_rows.json, not recomputed)
  sal_peak, sal_ncc : saliency baselines (recomputed here with the same functions and R as check_saliency_align.py)
  <enc>_<lvl>: frozen SAM encoder features of IR and RGB; template = IR feature cells over the drone box (at least
              24 px, as sal_ncc); score(d) = mean cosine similarity with the RGB features shifted by d, |d| <= R px;
              arg-max + 1-D parabolic sub-cell refinement.
Encoders (official pre-processing, ImageNet mean/std, grey IR copied to 3 channels as MM-SAM's false colour):
  sam_b    : SAM ViT-B (used by MM-SAM and SAMIR), long side -> 1024, pad bottom; 1 level, stride 16 (= 10 px at 640)
  sam2.1_b : SAM 2.1 Hiera-B+, resize to 1024x1024; FPN levels stride 4, 8, 16 (= 2.5/5/10 px in x at 640)

DECISION RULE (fixed before running): a SAM variant PASSES only if, on EACH of the groups
"missed", "offset>64px" and "small (<32^2)", its median error is lower AND its %<=8px is higher than ALL of
ta_e6, sal_peak and sal_ncc. Otherwise SAM is dropped for alignment.

Self-test (runs first, needs the real weights): IR image vs the same IR image shifted by a known offset; the recovered
offset must match. This checks the pixel <-> feature-cell conversion before the real numbers are trusted.

  cd /home/elsas/craft_mbu/yolov5
  PYTHONPATH=/home/elsas/yolonew_pkgs python check_sam_align.py --enc sam_b sam2.1_b
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent), "/home/elsas/yolonew_pkgs"):
    if p not in sys.path:
        sys.path.append(p)

from check_saliency_align import MBU, H, W, ncc_offset, peak_offset, read_lab, saliency  # noqa: E402

MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
S = 1024


class Encoder:
    """Frozen SAM / SAM2 image encoder -> list of (feature map (C,h,w) L2-normalised per cell, stride, sx, sy)."""

    def __init__(self, name, device, random_init=False):
        from ultralytics.models.sam.build import sam_model_map
        self.name, self.device = name, device
        m = sam_model_map[name + ".pt"](None if random_init else name + ".pt")
        self.v2 = name.startswith("sam2")
        self.enc = m.image_encoder.to(device).eval()
        if self.v2:
            self.sx, self.sy = S / W, S / H                     # official SAM2: plain resize to 1024x1024
        else:
            self.sx = self.sy = S / W                            # official SAM: long side 1024, pad bottom

    def prep(self, img_rgb):
        if self.v2:
            im = cv2.resize(img_rgb, (S, S), interpolation=cv2.INTER_LINEAR)
        else:
            h = int(round(H * self.sy))
            im = np.zeros((S, S, 3), np.float32)
            im[:h] = cv2.resize(img_rgb, (S, h), interpolation=cv2.INTER_LINEAR)
            im[h:] = MEAN                                        # pads to 0 after normalisation, as official SAM
        im = (im.astype(np.float32) - MEAN) / STD
        return torch.from_numpy(im).permute(2, 0, 1)[None].to(self.device)

    @torch.no_grad()
    def __call__(self, img_rgb):
        x = self.prep(img_rgb)
        if self.v2:
            out = self.enc(x)["backbone_fpn"]                    # high -> low resolution
            feats = [(f, S // f.shape[-1]) for f in out]
        else:
            f = self.enc(x)
            feats = [(f, S // f.shape[-1])]
        return [(F.normalize(f[0].float(), dim=0), s) for f, s in feats]


def match(fi, fr, stride, sx, sy, box, R):
    """IR template (cells over the box, >= 24 px) vs RGB features inside +-R px. Returns (dx, dy, score) px at 640."""
    cx, cy, w, h = box
    C, hh, ww = fi.shape
    ci, cj = int(cy * sy // stride), int(cx * sx // stride)
    if not (0 <= ci < hh and 0 <= cj < ww):
        return None
    hx = max(1, int(round(max(24, 2 * w) / 2 * sx / stride)))
    hy = max(1, int(round(max(24, 2 * h) / 2 * sy / stride)))
    rx, ry = int(np.ceil(R * sx / stride)), int(np.ceil(R * sy / stride))
    # template with a validity mask (cells outside the map do not count)
    pad = max(hx, hy) + max(rx, ry) + 1
    fip = F.pad(fi, (pad, pad, pad, pad))
    frp = F.pad(fr, (pad, pad, pad, pad))
    mvalid = F.pad(torch.ones(1, hh, ww, device=fi.device), (pad, pad, pad, pad))
    I, J = ci + pad, cj + pad
    tpl = fip[:, I - hy:I + hy + 1, J - hx:J + hx + 1]
    tm = mvalid[:, I - hy:I + hy + 1, J - hx:J + hx + 1]
    tpl = tpl * tm
    reg = frp[:, I - hy - ry:I + hy + ry + 1, J - hx - rx:J + hx + rx + 1]
    n = tm.sum().clamp(min=1)
    sc = F.conv2d(reg[None], tpl[None])[0, 0] / n                # (2ry+1, 2rx+1) mean cosine similarity
    k = int(torch.argmax(sc))
    iy, ix = divmod(k, sc.shape[1])

    def parab(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d >= 0 else float(0.5 * (a - c) / d)
    sub_x = parab(sc[iy, ix - 1], sc[iy, ix], sc[iy, ix + 1]) if 0 < ix < sc.shape[1] - 1 else 0.0
    sub_y = parab(sc[iy - 1, ix], sc[iy, ix], sc[iy + 1, ix]) if 0 < iy < sc.shape[0] - 1 else 0.0
    dx = (ix - rx + sub_x) * stride / sx
    dy = (iy - ry + sub_y) * stride / sy
    return dx, dy, float(sc[iy, ix])


def load_pair(s):
    ir = cv2.imread(str(MBU / "ir/images/test" / f"{s}.jpg"))
    rgb = cv2.imread(str(MBU / "rgb_sa/images/test" / f"{s}.jpg"))
    assert ir.shape[:2] == (H, W) and rgb.shape[:2] == (H, W), s
    return ir[..., ::-1].copy(), rgb[..., ::-1].copy(), cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY), \
        cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)


def selftest(encs, stems, R, n=30, shift=(23.0, -17.0)):
    """IR vs IR shifted by a known offset (px at 640). Pure geometry check of the cell <-> px conversion."""
    M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])
    res = {}
    for e in encs:
        errs, used = [], 0
        for s in stems:
            if used >= n:
                break
            bi = read_lab(MBU / "ir/labels/test" / f"{s}.txt")
            if not len(bi):
                continue
            ir, _, _, _ = load_pair(s)
            irs = cv2.warpAffine(ir, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
            fa, fb = e(ir), e(irs)
            for li, ((a, st), (b, _)) in enumerate(zip(fa, fb)):
                for box in bi:
                    m = match(a, b, st, e.sx, e.sy, box, R)
                    if m is not None:
                        errs.append((li, float(np.hypot(m[0] - shift[0], m[1] - shift[1]))))
            used += len(bi)
        for li in sorted({l for l, _ in errs}):
            v = np.array([x for l, x in errs if l == li])
            res[f"{e.name}_L{li}"] = dict(n=len(v), median=float(np.median(v)), le2=float((v <= 2).mean() * 100))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc", nargs="+", default=["sam_b", "sam2.1_b"])
    ap.add_argument("--R", type=int, default=96, help="search radius px at 640 (same as check_saliency_align.py)")
    ap.add_argument("--ta_rows", default=str(ROOT.parent / "runs/eval/diag_offset_e6_rows.json"))
    ap.add_argument("--attrs", default="/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/test.json")
    ap.add_argument("--out", default=str(ROOT.parent / "runs/eval/sam_align_check.json"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (dry test)")
    ap.add_argument("--random_init", action="store_true", help="dry test of the code path only, numbers meaningless")
    ap.add_argument("--no_selftest", action="store_true")
    opt = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", dev, flush=True)
    encs = [Encoder(n, dev, opt.random_init) for n in opt.enc]
    names = {e.name: [f"{e.name}_L{i}" for i in range(3 if e.v2 else 1)] for e in encs}

    stems = sorted(p.stem for p in (MBU / "ir/images/test").glob("*.jpg"))
    if opt.limit:
        stems = stems[:opt.limit]
    ta_rows = json.load(open(opt.ta_rows))
    ta_idx = {}
    for r in ta_rows:
        ta_idx.setdefault(r["stem"], []).append(r)
    attrs = json.load(open(opt.attrs))

    st = {} if opt.no_selftest else selftest(encs, stems, opt.R)
    if st:
        print("self-test (known shift 23,-17 px):", json.dumps(st), flush=True)

    rows, t0 = [], time.time()
    for n_img, s in enumerate(stems):
        bi = read_lab(MBU / "ir/labels/test" / f"{s}.txt")
        if not len(bi):
            continue
        br = read_lab(MBU / "rgb_sa/labels/test" / f"{s}.txt")
        ir, rgb, gi, gr = load_pair(s)
        si, sr = saliency(gi), saliency(gr)
        fe = {e.name: (e, e(ir), e(rgb)) for e in encs}
        for b in bi:
            present, k = False, 0
            if len(br):
                d = np.abs(br[:, :2] - b[:2])
                ok = (d[:, 0] <= W / 4) & (d[:, 1] <= H / 4)
                k = int(np.argmin(np.where(ok, d.sum(1), np.inf)))
                present = bool(ok[k])
            # CRAFT-U E6 row of this drone (nearest IR centre in this image)
            cand = ta_idx.get(s, [])
            tr = min(cand, key=lambda r: abs(r["box"][0] - b[0]) + abs(r["box"][1] - b[1])) if cand else None
            r = dict(stem=s, seq=s.rsplit("_", 1)[0], box=b.tolist(), area=float(b[2] * b[3]), present=present,
                     hit=None if tr is None else tr["hit"], ta_e6_err=None if tr is None else tr.get("err"))
            for nm, (e, fa, fb) in fe.items():
                for li, ((a, stv), (c, _)) in enumerate(zip(fa, fb)):
                    m = match(a, c, stv, e.sx, e.sy, b, opt.R)
                    r[f"{nm}_L{li}"] = None if m is None else [m[0], m[1]]
                    r[f"{nm}_L{li}_score"] = None if m is None else m[2]
            if present:
                t = br[k, :2] - b[:2]
                r["true"] = t.tolist()
                pk = peak_offset(sr, b, opt.R)
                r["sal_peak"] = [pk[0], pk[1]]
                mm = ncc_offset(si, sr, b, opt.R)
                r["sal_ncc"] = None if mm is None else [mm[0], mm[1]]
            rows.append(r)
        if n_img % 100 == 0:
            print(f"{n_img}/{len(stems)} images, {time.time() - t0:.0f}s", flush=True)

    json.dump(rows, open(opt.out.replace(".json", "_rows.json"), "w"))

    def err(r, name):
        if "true" not in r:
            return None
        if name == "zero":
            return float(np.hypot(*r["true"]))
        if name == "ta_e6":
            return r["ta_e6_err"]
        v = r.get(name)
        return None if v is None else float(np.hypot(v[0] - r["true"][0], v[1] - r["true"][1]))

    def stats(name, sub):
        e = np.array([x for x in (err(r, name) for r in sub) if x is not None])
        if not len(e):
            return None
        return dict(n=int(len(e)), median=round(float(np.median(e)), 2), le8=round(float((e <= 8).mean() * 100), 1),
                    le16=round(float((e <= 16).mean() * 100), 1), mean=round(float(e.mean()), 2))

    A = lambda r: attrs.get(r["seq"], [])  # noqa: E731
    pres = [r for r in rows if r["present"]]
    groups = {
        "all": pres,
        "TC-HARD": [r for r in pres if "TC-HARD" in A(r)],
        "small (<32^2)": [r for r in pres if r["area"] < 32 ** 2],
        "missed": [r for r in pres if r["hit"] is False],
        "missed & TC-HARD": [r for r in pres if r["hit"] is False and "TC-HARD" in A(r)],
        "offset>64px": [r for r in pres if np.hypot(*r["true"]) > 64],
    }
    methods = ["zero", "ta_e6", "sal_peak", "sal_ncc"] + [x for v in names.values() for x in v]
    res = {"selftest": st, "n_present": len(pres), "n_absent": len(rows) - len(pres), "R": opt.R,
           "random_init": opt.random_init, "limit": opt.limit,
           "groups": {g: {m: stats(m, sub) for m in methods} for g, sub in groups.items()}}

    # presence: does the best SAM match score separate drones present / absent in RGB? (AUC)
    res["presence_auc"] = {}
    for m in [x for v in names.values() for x in v]:
        p = np.array([r[m + "_score"] for r in rows if r["present"] and r.get(m + "_score") is not None])
        a = np.array([r[m + "_score"] for r in rows if not r["present"] and r.get(m + "_score") is not None])
        if len(p) and len(a):
            res["presence_auc"][m] = round(float((p[:, None] > a[None]).mean() + 0.5 * (p[:, None] == a[None]).mean()), 3)

    # decision rule (fixed in advance, see docstring)
    verdict = {}
    for m in [x for v in names.values() for x in v]:
        ok = True
        for g in ("missed", "offset>64px", "small (<32^2)"):
            G = res["groups"][g]
            if G[m] is None:
                ok = False
                continue
            refs = [G[b] for b in ("ta_e6", "sal_peak", "sal_ncc") if G[b] is not None]
            ok &= all(G[m]["median"] < x["median"] and G[m]["le8"] > x["le8"] for x in refs)
        verdict[m] = "PASS" if ok else "FAIL"
    res["verdict"] = verdict
    json.dump(res, open(opt.out, "w"), indent=1)

    for g, d in res["groups"].items():
        print(f"\n== {g}")
        for m, v in d.items():
            if v:
                print(f"  {m:14s} n={v['n']:5d}  median={v['median']:6.2f}px  <=8px={v['le8']:5.1f}%  "
                      f"<=16px={v['le16']:5.1f}%  mean={v['mean']:6.2f}")
    print("\npresence AUC:", res["presence_auc"])
    print("VERDICT:", verdict)
    print("saved:", opt.out)


if __name__ == "__main__":
    main()
