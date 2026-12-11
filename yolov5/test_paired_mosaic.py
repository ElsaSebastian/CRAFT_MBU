"""
Paired-mosaic test for paired_datasets.PairedDataset (run before trusting the offset labels / TA module).

It drives the REAL loader (dataset[i] -> PairedDataset.__getitem__ -> upstream load_mosaic -> random_perspective)
and only observes it through thin wrappers:
  - load_image (subclass, calls super): which source images each modality loads, in which order;
  - utils.datasets.random_perspective (wrapper, calls the original): the pre-affine 640x640 mosaic, the
    affine matrix M (rebuilt from the same random state and checked pixel-exactly against the real output).
The class column of every label is replaced by its source-image index, so after augmentation each IR / RGB box
can be traced back to its source pair.

Checks, per mosaic:
  1. IR and RGB load the same 4 source images in the same quadrant order (and the replayed mosaic centre /
     choices / shuffle match what was loaded).
  2. Same affine M for both modalities; pre-HSV, every pixel outside the warped tiles is gray 114 in both.
  3. Displacement preserved: for a source image k with one IR and one RGB box,
        measured  = centre_RGB_aug - centre_IR_aug
        expected  = A @ (r * (centre_RGB_orig - centre_IR_orig))      A = M[:2,:2], r = load_image resize ratio
     (only boxes not clipped by the mosaic / output border).
Figure, per mosaic: IR mosaic | RGB mosaic | IR/RGB blend (top row), each with the 4 quadrant footprints;
bottom row: the 4 un-augmented source pairs (IR image, green IR box, red RGB box, yellow original offset).

  python test_paired_mosaic.py --n 4 --n-stats 300 --out ../sanity/paired_mosaic.png
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import utils.datasets as UD  # noqa: E402
from paired_datasets import PairedDataset  # noqa: E402
from utils.general import check_dataset  # noqa: E402

REC = {}
_orig_rp = UD.random_perspective


def _rebuild_M(im, degrees=10, translate=.1, scale=.1, shear=10, perspective=0.0, border=(0, 0), **_):
    """Same random draws, same order as utils.augmentations.random_perspective (v6.1)."""
    import math
    height, width = im.shape[0] + border[0] * 2, im.shape[1] + border[1] * 2
    C = np.eye(3); C[0, 2] = -im.shape[1] / 2; C[1, 2] = -im.shape[0] / 2
    P = np.eye(3); P[2, 0] = random.uniform(-perspective, perspective); P[2, 1] = random.uniform(-perspective, perspective)
    R = np.eye(3); a = random.uniform(-degrees, degrees); s = random.uniform(1 - scale, 1 + scale)
    R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)
    S = np.eye(3)
    S[0, 1] = math.tan(random.uniform(-shear, shear) * math.pi / 180)
    S[1, 0] = math.tan(random.uniform(-shear, shear) * math.pi / 180)
    T = np.eye(3)
    T[0, 2] = random.uniform(0.5 - translate, 0.5 + translate) * width
    T[1, 2] = random.uniform(0.5 - translate, 0.5 + translate) * height
    return T @ S @ R @ P @ C, (width, height), s


def _rp_wrapper(im, targets=(), segments=(), **kw):
    st = random.getstate()
    M, dsize, s = _rebuild_M(im, **kw)
    random.setstate(st)
    pre, pre_t = im.copy(), np.array(targets).copy()
    out, out_t = _orig_rp(im, targets, segments, **kw)
    exact = np.array_equal(out, cv2.warpAffine(pre, M[:2], dsize=dsize, borderValue=(114, 114, 114)))
    REC[REC["cur"]].update(pre=pre, pre_t=pre_t, M=M, s=s, out=out.copy(), out_t=np.array(out_t).copy(), M_exact=exact)
    return out, out_t


UD.random_perspective = _rp_wrapper


class Probe(PairedDataset):
    def _geometric(self, index, hyp):
        m = "rgb" if self.img_files is self.mod["rgb"]["img_files"] else "ir"
        REC["cur"] = m
        REC[m] = dict(state=random.getstate(), loads=[])
        return super()._geometric(index, hyp)

    def load_image(self, i):
        out = super().load_image(i)
        if "cur" in REC:
            REC[REC["cur"]]["loads"].append((i, out[1], out[2]))       # index, (h0, w0), (h, w)
        return out


def replay_mosaic(state, ds, index):
    """Re-draw the v6.1 load_mosaic randomness from the saved state: mosaic prob, centre, partners, shuffle."""
    r = random.Random()
    r.setstate(state)
    r.random()                                             # mosaic draw in _geometric
    s = ds.img_size
    yc, xc = (int(r.uniform(-x, 2 * s + x)) for x in ds.mosaic_border)
    idx = [index] + r.choices(ds.indices, k=3)
    r.shuffle(idx)
    return xc, yc, idx


def tile_rects(xc, yc, hws, s):
    """Placed rectangles (x1a, y1a, x2a, y2a) in the 2s x 2s mosaic, as in load_mosaic."""
    out = []
    for i, (h, w) in enumerate(hws):
        if i == 0:
            out.append((max(xc - w, 0), max(yc - h, 0), xc, yc))
        elif i == 1:
            out.append((xc, max(yc - h, 0), min(xc + w, s * 2), yc))
        elif i == 2:
            out.append((max(xc - w, 0), yc, xc, min(s * 2, yc + h)))
        else:
            out.append((xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)))
    return out


def warp_pts(M, pts):
    p = np.c_[pts, np.ones(len(pts))] @ M.T
    return p[:, :2] / p[:, 2:3]


def centres(lab):        # lab: [cls, xc, yc, w, h] normalised (dataset output) -> dict tag -> list of (xc, yc, w, h)
    d = {}
    for c, *b in lab:
        d.setdefault(int(round(c)), []).append(np.array(b))
    return d


def run_one(ds, i, W_orig=640, H_orig=512):
    REC.clear()
    img, t_ir, t_rgb, path, _ = ds[i]
    ir, rgb = REC["ir"], REC["rgb"]
    li, lr = [x[0] for x in ir["loads"]], [x[0] for x in rgb["loads"]]
    xc, yc, idx = replay_mosaic(ir["state"], ds, ds.indices[i])
    s = ds.img_size
    H, W = img.shape[1:]
    res = dict(i=i, same_sources=(li == lr), replay_ok=(idx == li), M_same=np.allclose(ir["M"], rgb["M"]),
               M_exact=(ir["M_exact"] and rgb["M_exact"]), sources=li, xc=xc, yc=yc, M=ir["M"], scale=ir["s"],
               same_hw=[a[2] == b[2] for a, b in zip(ir["loads"], rgb["loads"])])
    # tile footprints in the output image
    rects = tile_rects(xc, yc, [x[2] for x in ir["loads"]], s)
    # border check (pre-HSV): pixels outside every warped tile must be gray 114 in BOTH modalities
    # (an exact-114 IoU is useless here: grayscale IR content pixels of value 114 look like border)
    filled = np.zeros((2 * s, 2 * s), np.uint8)
    for a_, b_, c_, d_ in rects:
        filled[b_:d_, a_:c_] = 255
    fw = cv2.warpAffine(filled, ir["M"][:2], dsize=(W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    border = cv2.erode((fw == 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    res["border_px"] = int(border.sum())
    res["border_ok"] = bool((ir["out"][border] == 114).all() and (rgb["out"][border] == 114).all())
    res["tiles"] = [warp_pts(ir["M"], np.array([[a, b], [c, b], [c, d], [a, d]], float)) for a, b, c, d in rects]
    # displacement check
    A = ir["M"][:2, :2]
    ci = centres(np.c_[t_ir[:, 1].numpy(), t_ir[:, 2:].numpy() * [W, H, W, H]])
    cr = centres(np.c_[t_rgb[:, 1].numpy(), t_rgb[:, 2:].numpy() * [W, H, W, H]])
    rows = []
    for k, (src, (h0, w0), (h, w)) in enumerate(ir["loads"]):
        lab_i, lab_r = ds.mod["ir"]["labels"][src], ds.mod["rgb"]["labels"][src]
        row = dict(quad=["TL", "TR", "BL", "BR"][k], src=src, file=Path(ds.img_files[src]).parent.parent.name
                   if False else Path(ds.img_files[src]).stem, n_ir=len(lab_i), n_rgb=len(lab_r),
                   kept_ir=len(ci.get(src, [])), kept_rgb=len(cr.get(src, [])))
        if len(lab_i) == 1 and len(lab_r) == 1:
            r_ = w / w0
            o_orig = (lab_r[0, 1:3] - lab_i[0, 1:3]) * [W_orig, H_orig]
            row["o_orig"] = o_orig
            row["o_exp"] = A @ (r_ * o_orig)
            wh_i_exp = np.abs(A) @ (r_ * lab_i[0, 3:5] * [W_orig, H_orig])
            wh_r_exp = np.abs(A) @ (r_ * lab_r[0, 3:5] * [W_orig, H_orig])
            if len(ci.get(src, [])) == 1 and len(cr.get(src, [])) == 1:
                bi, br = ci[src][0], cr[src][0]
                row["o_meas"] = br[:2] - bi[:2]
                row["clipped"] = bool(np.abs(bi[2:] - wh_i_exp).max() > 1.0 or np.abs(br[2:] - wh_r_exp).max() > 1.0)
                row["err"] = float(np.linalg.norm(row["o_meas"] - row["o_exp"]))
        rows.append(row)
    res["rows"] = rows
    res["img"], res["ci"], res["cr"] = img, ci, cr
    return res


def plot(results, ds, out):
    n = len(results)
    fig, axs = plt.subplots(2 * n, 4, figsize=(18, 9.5 * n), gridspec_kw=dict(height_ratios=[1.6, 1] * n))
    cols = ["tab:orange", "deepskyblue", "magenta", "yellow"]
    for r, res in enumerate(results):
        im = res["img"]
        ir = im[:3].permute(1, 2, 0).numpy(); rgb = im[3:].permute(1, 2, 0).numpy()
        blend = np.zeros_like(ir); blend[..., 0] = ir.mean(2); blend[..., 1] = rgb.mean(2)
        top = axs[2 * r]
        for a, pic, ttl in ((top[0], ir, "IR mosaic: green = IR GT"), (top[1], rgb, "RGB(SA) mosaic: red = RGB GT"),
                            (top[2], blend, "blend: R = IR, G = RGB")):
            a.imshow(pic)
            for k, poly in enumerate(res["tiles"]):
                a.add_patch(plt.Polygon(poly, fill=False, ec=cols[k], lw=1.5))
                cx, cy = poly.mean(0)
                a.text(np.clip(cx, 5, ir.shape[1] - 25), np.clip(cy, 10, ir.shape[0] - 5),
                       res["rows"][k]["quad"], color=cols[k], fontsize=10, weight="bold")
            for d, col in ((res["ci"], "lime"), (res["cr"], "red")):
                if pic is rgb and col == "lime":
                    continue
                if pic is ir and col == "red":
                    continue
                for tag, bs in d.items():
                    for xc, yc, w, h in bs:
                        a.add_patch(plt.Rectangle((xc - w / 2, yc - h / 2), w, h, fill=False, ec=col, lw=1.2))
            if pic is blend:
                for tag in res["ci"]:
                    if tag in res["cr"]:
                        p, q = res["ci"][tag][0], res["cr"][tag][0]
                        a.add_patch(plt.Rectangle((p[0] - p[2] / 2, p[1] - p[3] / 2), p[2], p[3], fill=False, ec="lime"))
                        a.add_patch(plt.Rectangle((q[0] - q[2] / 2, q[1] - q[3] / 2), q[2], q[3], fill=False, ec="red"))
            a.set_title(ttl, fontsize=10); a.axis("off")
        a = top[3]; a.axis("off")
        txt = [f"mosaic #{res['i']}  centre ({res['xc']},{res['yc']})  affine scale {res['scale']:.2f}",
               f"same 4 sources IR/RGB: {res['same_sources']}   replay matches: {res['replay_ok']}",
               f"same M: {res['M_same']}  M rebuilt pixel-exact: {res['M_exact']}",
               f"border px {res['border_px']}: 114 in both: {res['border_ok']}", ""]
        for row in res["rows"]:
            t = f"{row['quad']} {row['file'][:28]}  IR {row['n_ir']}->{row['kept_ir']}  RGB {row['n_rgb']}->{row['kept_rgb']}"
            if "o_orig" in row:
                t += f"\n    orig ({row['o_orig'][0]:.1f},{row['o_orig'][1]:.1f}) px@640x512"
                t += f"  expected ({row['o_exp'][0]:.1f},{row['o_exp'][1]:.1f})"
            if "o_meas" in row:
                t += f"\n    measured ({row['o_meas'][0]:.1f},{row['o_meas'][1]:.1f})  err {row['err']:.2f}px" \
                     + ("  [clipped]" if row["clipped"] else "")
            txt.append(t)
        a.text(0, 1, "\n".join(txt), va="top", family="monospace", fontsize=8.5)
        bot = axs[2 * r + 1]
        for k, row in enumerate(res["rows"]):
            a = bot[k]
            src = row["src"]
            pic = cv2.cvtColor(cv2.imread(ds.mod["ir"]["img_files"][src]), cv2.COLOR_BGR2RGB)
            H0, W0 = pic.shape[:2]
            a.imshow(pic)
            for lab, col in ((ds.mod["ir"]["labels"][src], "lime"), (ds.mod["rgb"]["labels"][src], "red")):
                for _, xc, yc, w, h in lab:
                    a.add_patch(plt.Rectangle(((xc - w / 2) * W0, (yc - h / 2) * H0), w * W0, h * H0, fill=False, ec=col))
            if "o_orig" in row:
                lab = ds.mod["ir"]["labels"][src][0]
                a.arrow(lab[1] * W0, lab[2] * H0, row["o_orig"][0], row["o_orig"][1], color="yellow", width=1.5,
                        length_includes_head=True)
            a.set_title(f"{row['quad']} source (un-augmented IR 640x512)\n{row['file'][:40]}", fontsize=9,
                        color=cols[k])
            a.axis("off")
    plt.tight_layout()
    plt.savefig(out, dpi=70)
    print("saved", out)


def main(opt):
    random.seed(opt.seed); np.random.seed(opt.seed)
    data = check_dataset(opt.data)
    hyp = yaml.safe_load(open(opt.hyp))
    swap = ("/" + Path(data["path"]).name + "/", "/" + Path(data["rgb_path"]).name + "/")
    ds = Probe(data["train"], rgb_swap=swap, img_size=opt.imgsz, batch_size=16, augment=True, hyp=hyp,
               rect=False, stride=32)
    # tag every label with its source index (class column), both modalities
    for m in ("ir", "rgb"):
        tagged = []
        for k, lab in enumerate(ds.mod[m]["labels"]):
            lab = lab.copy()
            if len(lab):
                lab[:, 0] = k
            tagged.append(lab)
        ds.mod[m]["labels"] = tagged
    ds._use("ir")

    order = list(range(len(ds))); random.shuffle(order)
    show, allres = [], []
    for j, i in enumerate(order[:max(opt.n_stats, opt.n)]):
        res = run_one(ds, i)
        allres.append(res)
        if len(show) < opt.n and sum("o_meas" in r_ for r_ in res["rows"]) >= 2:
            show.append(res)
    for res in allres:
        if len(show) >= opt.n:
            break
        if res not in show:
            show.append(res)

    def frac(key):
        return np.mean([r_[key] for r_ in allres])
    errs = np.array([row["err"] for r_ in allres for row in r_["rows"] if "err" in row and not row["clipped"]])
    errs_c = np.array([row["err"] for r_ in allres for row in r_["rows"] if "err" in row and row["clipped"]])
    mags = np.array([np.linalg.norm(row["o_exp"]) for r_ in allres for row in r_["rows"]
                     if "err" in row and not row["clipped"]])
    print(f"mosaics {len(allres)}")
    print(f"  same 4 sources (IR==RGB)      {frac('same_sources'):.3f}")
    print(f"  replayed centre/partners ok   {frac('replay_ok'):.3f}")
    print(f"  same resize per tile          {np.mean([all(r_['same_hw']) for r_ in allres]):.3f}")
    print(f"  same affine M                 {frac('M_same'):.3f}   M rebuilt pixel-exact {frac('M_exact'):.3f}")
    print(f"  border outside tiles = 114 in IR and RGB  {frac('border_ok'):.3f}  "
          f"(mosaics with a border: {np.mean([r_['border_px'] > 0 for r_ in allres]):.2f})")
    if len(errs):
        print(f"  displacement (unclipped pairs n={len(errs)}): |expected| median {np.median(mags):.1f} px, "
              f"|meas-exp| median {np.median(errs):.3f}  p99 {np.percentile(errs, 99):.3f}  max {errs.max():.3f} px")
    if len(errs_c):
        print(f"  clipped pairs n={len(errs_c)}: |meas-exp| median {np.median(errs_c):.2f}  max {errs_c.max():.2f} px")
    plot(show, ds, opt.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/mbu_paired.yaml"))
    ap.add_argument("--hyp", default=str(ROOT / "data/hyps/hyp.mbu.yaml"))
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--n", type=int, default=4, help="mosaics in the figure")
    ap.add_argument("--n-stats", type=int, default=300, help="mosaics for the numeric checks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT.parent / "sanity/paired_mosaic.png"))
    main(ap.parse_args())
