"""Offline check (NO training) of the "SAM masks from GT boxes" idea, on an MBU split (default val; deciding on val keeps test untouched).

Idea under test: prompt SAM with our GT boxes to get drone masks in IR and RGB, and use them as extra training labels.
SAM ViT-B (the model MM-SAM and SAMIR used), official pre-processing (long side 1024, pad bottom, ImageNet mean/std,
grey IR copied to 3 channels), box prompt, multimask_output=False (official box-prompt usage), threshold logits > 0.
SAM 2 is NOT tested here.

For every IR drone that also has an RGB box (same matching as check_saliency_align.py), in EACH modality:
  empty        : mask has no pixel
  area_ratio   : mask area / box area
  outside      : fraction of mask pixels outside the GT box
  bbox_iou     : IoU of the mask's own bounding box with the GT box (how tight / how well it fills the box)
  sam_iou      : SAM's own predicted mask quality score
Offset label:
  box_off      : RGB box centre - IR box centre (our current offset label)
  mask_off     : RGB mask centroid - IR mask centroid
  diff         : |mask_off - box_off| in px at 640
Interpretation fixed before running (thresholds are our choice, stated here):
  masks "usable" in a modality if empty rate < 5 % AND median bbox_iou >= 0.7
  if median diff <= 1 px, masks give essentially the same offset label as the boxes (no new information for alignment);
  if larger, we cannot tell which is right without hand-drawn masks -> look at the saved crops.
Saves 24 overlay crops (8 small, 8 TC-HARD, 8 other; seed 0) for a visual check.

  cd /home/elsas/craft_mbu/yolov5
  PYTHONPATH=/home/elsas/yolonew_pkgs python check_sam_masks.py
"""
import argparse
import json
import random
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

from check_saliency_align import MBU, H, W, read_lab  # noqa: E402

MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
S = 1024
SC = S / W            # 1.6
HS = int(round(H * SC))  # 819 valid rows


class SamBox:
    def __init__(self, device, random_init=False):
        from ultralytics.models.sam.build import build_sam_vit_b
        self.m = build_sam_vit_b(None if random_init else "sam_b.pt").to(device).eval()
        self.dev = device

    @torch.no_grad()
    def __call__(self, img_rgb, boxes_cxcywh):
        """img (H,W,3) uint8 RGB; boxes (N,4) cx,cy,w,h px at 640x512 -> masks (N,H,W) bool, sam_iou (N,)"""
        im = np.zeros((S, S, 3), np.float32)
        im[:HS] = cv2.resize(img_rgb, (S, HS), interpolation=cv2.INTER_LINEAR)
        im[HS:] = MEAN
        x = torch.from_numpy((im - MEAN) / STD).permute(2, 0, 1)[None].to(self.dev)
        emb = self.m.image_encoder(x)
        b = np.asarray(boxes_cxcywh, np.float32)
        xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        bx = torch.from_numpy(xyxy * SC).to(self.dev)
        sp, de = self.m.prompt_encoder(points=None, boxes=bx, masks=None)
        low, iou = self.m.mask_decoder(image_embeddings=emb, image_pe=self.m.prompt_encoder.get_dense_pe(),
                                       sparse_prompt_embeddings=sp, dense_prompt_embeddings=de, multimask_output=False)
        up = F.interpolate(low.float(), (S, S), mode="bilinear", align_corners=False)[:, :, :HS, :]
        up = F.interpolate(up, (H, W), mode="bilinear", align_corners=False)[:, 0]
        return (up > self.m.mask_threshold).cpu().numpy(), iou[:, 0].float().cpu().numpy()


def box_stats(mask, box):
    cx, cy, w, h = box
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return dict(empty=True)
    inside = (xs + 0.5 >= x0) & (xs + 0.5 <= x1) & (ys + 0.5 >= y0) & (ys + 0.5 <= y1)
    mx0, my0, mx1, my1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    iw, ih = max(0, min(x1, mx1) - max(x0, mx0)), max(0, min(y1, my1) - max(y0, my0))
    inter = iw * ih
    union = w * h + (mx1 - mx0) * (my1 - my0) - inter
    return dict(empty=False, area_ratio=float(len(xs) / max(w * h, 1e-6)), outside=float(1 - inside.mean()),
                bbox_iou=float(inter / max(union, 1e-6)), cx=float(xs.mean() + 0.5), cy=float(ys.mean() + 0.5))


def crop_viz(img, mask, box, size=96):
    cx, cy, w, h = box
    r = int(max(size / 2, max(w, h)))
    x0, y0 = int(cx) - r, int(cy) - r
    pad = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_CONSTANT)
    mp = cv2.copyMakeBorder(mask.astype(np.uint8), r, r, r, r, cv2.BORDER_CONSTANT)
    c = pad[y0 + r:y0 + 3 * r, x0 + r:x0 + 3 * r].copy()
    m = mp[y0 + r:y0 + 3 * r, x0 + r:x0 + 3 * r]
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(c, cnts, -1, (0, 255, 0), 1)
    bx0, by0 = int(round(cx - w / 2 - x0)), int(round(cy - h / 2 - y0))
    cv2.rectangle(c, (bx0, by0), (bx0 + int(round(w)), by0 + int(round(h))), (255, 0, 255), 1)
    return cv2.resize(c, (192, 192), interpolation=cv2.INTER_NEAREST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--attrs", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--viz", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--random_init", action="store_true", help="dry test of the code path only, numbers meaningless")
    opt = ap.parse_args()
    sp = opt.split
    opt.attrs = opt.attrs or f"/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/{sp}.json"
    opt.out = opt.out or str(ROOT.parent / f"runs/eval/sam_mask_check_{sp}.json")
    opt.viz = opt.viz or str(ROOT.parent / f"runs/eval/sam_mask_viz_{sp}")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", dev, "split:", sp, flush=True)
    sam = SamBox(dev, opt.random_init)
    attrs = json.load(open(opt.attrs))
    stems = sorted(p.stem for p in (MBU / f"ir/images/{sp}").glob("*.jpg"))
    if opt.limit:
        stems = stems[:opt.limit]

    rows, store, t0 = [], {}, time.time()
    for n_img, s in enumerate(stems):
        bi = read_lab(MBU / f"ir/labels/{sp}" / f"{s}.txt")
        if not len(bi):
            continue
        br = read_lab(MBU / f"rgb_sa/labels/{sp}" / f"{s}.txt")
        ir = cv2.imread(str(MBU / f"ir/images/{sp}" / f"{s}.jpg"))[..., ::-1].copy()
        rgb = cv2.imread(str(MBU / f"rgb_sa/images/{sp}" / f"{s}.jpg"))[..., ::-1].copy()
        mi, si = sam(ir, bi)
        mr, sr = sam(rgb, br) if len(br) else (None, None)
        for j, b in enumerate(bi):
            if not len(br):
                continue
            d = np.abs(br[:, :2] - b[:2])
            ok = (d[:, 0] <= W / 4) & (d[:, 1] <= H / 4)
            k = int(np.argmin(np.where(ok, d.sum(1), np.inf)))
            if not ok[k]:
                continue
            seq = s.rsplit("_", 1)[0]
            r = dict(stem=s, seq=seq, area=float(b[2] * b[3]), tch="TC-HARD" in attrs.get(seq, []),
                     ir=box_stats(mi[j], b), rgb=box_stats(mr[k], br[k]),
                     ir_sam_iou=float(si[j]), rgb_sam_iou=float(sr[k]), box_off=(br[k, :2] - b[:2]).tolist())
            if not r["ir"]["empty"] and not r["rgb"]["empty"]:
                mo = [r["rgb"]["cx"] - r["ir"]["cx"], r["rgb"]["cy"] - r["ir"]["cy"]]
                r["mask_off"] = mo
                r["diff"] = float(np.hypot(mo[0] - r["box_off"][0], mo[1] - r["box_off"][1]))
            store[len(rows)] = (s, j, k)
            rows.append(r)
        if n_img % 100 == 0:
            print(f"{n_img}/{len(stems)} images, {time.time() - t0:.0f}s", flush=True)

    def summ(sub, mod):
        n = len(sub)
        ne = [r[mod] for r in sub if not r[mod]["empty"]]
        if not n:
            return None
        q = lambda k: [x[k] for x in ne]  # noqa: E731
        out = dict(n=n, empty_pct=round(100 * (1 - len(ne) / n), 2))
        if ne:
            out.update(bbox_iou_med=round(float(np.median(q("bbox_iou"))), 3),
                       bbox_iou_lt05_pct=round(float((np.array(q("bbox_iou")) < 0.5).mean() * 100), 1),
                       area_ratio_med=round(float(np.median(q("area_ratio"))), 3),
                       outside_med=round(float(np.median(q("outside"))), 3),
                       outside_gt20_pct=round(float((np.array(q("outside")) > 0.2).mean() * 100), 1),
                       sam_iou_med=round(float(np.median([r[mod + "_sam_iou"] for r in sub])), 3))
        return out

    def dsumm(sub):
        e = np.array([r["diff"] for r in sub if "diff" in r])
        if not len(e):
            return None
        return dict(n=int(len(e)), median=round(float(np.median(e)), 2), p90=round(float(np.percentile(e, 90)), 2),
                    le1_pct=round(float((e <= 1).mean() * 100), 1), le2_pct=round(float((e <= 2).mean() * 100), 1))

    groups = {"all": rows, "small (<32^2)": [r for r in rows if r["area"] < 32 ** 2],
              "TC-HARD": [r for r in rows if r["tch"]], "not small": [r for r in rows if r["area"] >= 32 ** 2]}
    res = {"split": sp, "model": "SAM ViT-B, box prompt, multimask_output=False", "random_init": opt.random_init,
           "limit": opt.limit, "groups": {}}
    for g, sub in groups.items():
        res["groups"][g] = dict(ir=summ(sub, "ir"), rgb=summ(sub, "rgb"), offset_diff=dsumm(sub))
    a = res["groups"]["all"]
    res["usable"] = {m: (a[m] is not None and a[m]["empty_pct"] < 5 and a[m].get("bbox_iou_med", 0) >= 0.7)
                     for m in ("ir", "rgb")}
    od = a["offset_diff"]
    res["offset_label_new_info"] = None if od is None else bool(od["median"] > 1.0)
    json.dump(rows, open(opt.out.replace(".json", "_rows.json"), "w"))
    json.dump(res, open(opt.out, "w"), indent=1)

    # 24 overlay crops: 8 small, 8 TC-HARD, 8 other (seed 0); left IR, right RGB; magenta = GT box, green = SAM mask
    Path(opt.viz).mkdir(parents=True, exist_ok=True)
    rnd = random.Random(0)
    idx_small = [i for i, r in enumerate(rows) if r["area"] < 32 ** 2]
    idx_tch = [i for i, r in enumerate(rows) if r["tch"] and r["area"] >= 32 ** 2]
    idx_oth = [i for i, r in enumerate(rows) if not r["tch"] and r["area"] >= 32 ** 2]
    pick = [("small", i) for i in rnd.sample(idx_small, min(8, len(idx_small)))] + \
           [("tchard", i) for i in rnd.sample(idx_tch, min(8, len(idx_tch)))] + \
           [("other", i) for i in rnd.sample(idx_oth, min(8, len(idx_oth)))]
    for tag, i in pick:
        s, j, k = store[i]
        bi = read_lab(MBU / f"ir/labels/{sp}" / f"{s}.txt")
        br = read_lab(MBU / f"rgb_sa/labels/{sp}" / f"{s}.txt")
        ir = cv2.imread(str(MBU / f"ir/images/{sp}" / f"{s}.jpg"))
        rgb = cv2.imread(str(MBU / f"rgb_sa/images/{sp}" / f"{s}.jpg"))
        mi, _ = sam(ir[..., ::-1].copy(), bi[j:j + 1])
        mr, _ = sam(rgb[..., ::-1].copy(), br[k:k + 1])
        tile = np.concatenate([crop_viz(ir, mi[0], bi[j]), crop_viz(rgb, mr[0], br[k])], 1)
        cv2.imwrite(str(Path(opt.viz) / f"{tag}_{s}_{j}.png"), tile)

    for g, v in res["groups"].items():
        print(f"\n== {g}")
        for m in ("ir", "rgb"):
            print(f"  {m:4s}", v[m])
        print("  offset diff (mask vs box):", v["offset_diff"])
    print("\nusable:", res["usable"], " offset label new info:", res["offset_label_new_info"])
    print("saved:", opt.out, "and", opt.viz)


if __name__ == "__main__":
    main()
