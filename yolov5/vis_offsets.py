"""
Sanity visualisation of target-offset labels on augmented (mosaic) paired batches, plus the predicted φ.

Per row (one mosaic):
  [IR + IR boxes (green) + RGB boxes (red) + label offset arrow] [RGB + RGB boxes (red) + IR boxes shifted by offset (cyan)]
  [M_e mask on IR]   [predicted φ at P3 (stride 8, in px), |φ| map; masked mean vs label, if --weights]
It also prints a numeric check: for every image with wlabel = 1, the RGB box that best matches IR box + offset
should be close (centre error in px).

  python vis_offsets.py --data ../sanity/paired.yaml --weights ../sanity/runs/stage2_e20/weights/last.pt --out ../sanity/offsets.png
"""
import argparse
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
for p in (ROOT, ROOT.parent):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from paired_datasets import create_paired_dataloader  # noqa: E402
from train_mbudet import build_offset_labels  # noqa: E402
from utils.general import check_dataset  # noqa: E402


def boxes_px(t, b, W, H):
    x = t[t[:, 0] == b, 2:6].cpu().numpy() * [W, H, W, H]
    return x  # xc yc w h


def draw(ax, xywh, color, ls="-", lw=1.2):
    for xc, yc, w, h in xywh:
        ax.add_patch(plt.Rectangle((xc - w / 2, yc - h / 2), w, h, fill=False, ec=color, ls=ls, lw=lw))


def main(opt):
    random.seed(opt.seed); np.random.seed(opt.seed); torch.manual_seed(opt.seed)
    data = check_dataset(opt.data)
    hyp = yaml.safe_load(open(opt.hyp))
    swap = ("/" + Path(data["path"]).name + "/", "/" + Path(data["rgb_path"]).name + "/")
    loader, _ = create_paired_dataloader(data["train"], opt.imgsz, opt.n, 32, hyp=hyp, augment=True, workers=0,
                                         shuffle=True, train=True, rgb_swap=swap)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if opt.weights:
        ck = torch.load(opt.weights, map_location="cpu")
        model = (ck.get("ema") or ck["model"]).float().to(device).eval()

    errs, n_match, rows = [], 0, []
    it = iter(loader)
    while len(rows) < opt.n:
        imgs, t_ir, t_rgb, paths, _ = next(it)
        B, _, H, W = imgs.shape
        levels, wl, off, mask = build_offset_labels(t_ir.to(device), t_rgb.to(device), B, H, W, [8, 16, 32])
        phi = None
        if model is not None:
            with torch.no_grad():
                model(imgs.to(device).float() / 255)
            phi = model.aux[0][0] * 8                                                  # P3 field, feature px -> input px
            phi = F.interpolate(phi, size=(H, W), mode="nearest")
        for b in range(B):
            bi, br = boxes_px(t_ir, b, W, H), boxes_px(t_rgb, b, W, H)
            o = off[b].cpu().numpy()
            if wl[b] > 0:          # numeric check: IR box + offset vs nearest RGB box
                n_match += 1
                for c in bi:
                    if len(br):
                        d = np.linalg.norm(br[:, :2] - (c[:2] + o), axis=1)
                        errs.append(d.min())
            if len(rows) < opt.n and (wl[b] > 0 or not opt.matched_only):
                rows.append((imgs[b], bi, br, o, mask[b, 0].cpu().numpy(), float(wl[b]),
                             None if phi is None else phi[b].cpu().numpy()))
    ncol = 4 if model is not None else 3
    fig, axs = plt.subplots(len(rows), ncol, figsize=(4 * ncol, 4 * len(rows)))
    for r, (im, bi, br, o, m, w, ph) in enumerate(rows):
        ir = im[:3].permute(1, 2, 0).numpy(); rgb = im[3:].permute(1, 2, 0).numpy()
        a = axs[r, 0]; a.imshow(ir); draw(a, bi, "lime"); draw(a, br, "red", "--")
        for c in bi:
            a.arrow(c[0], c[1], o[0], o[1], color="yellow", width=0.6, length_includes_head=True)
        a.set_title(f"IR | label offset ({o[0]:.0f},{o[1]:.0f}) wlabel {w:.0f}", fontsize=9)
        a = axs[r, 1]; a.imshow(rgb); draw(a, br, "red")
        draw(a, [(c[0] + o[0], c[1] + o[1], c[2], c[3]) for c in bi], "cyan", ":")
        a.set_title("RGB (SA) | red RGB box, cyan IR box + offset", fontsize=9)
        a = axs[r, 2]; a.imshow(ir); a.imshow(m, alpha=0.5, cmap="magma"); a.set_title(f"M_e ({int(m.sum())} px)", fontsize=9)
        if ph is not None:
            mag = np.sqrt((ph ** 2).sum(0))
            a = axs[r, 3]; im_ = a.imshow(mag, cmap="viridis"); plt.colorbar(im_, ax=a, fraction=0.046)
            if m.sum() > 0:
                pm = ph[:, m > 0].mean(1)
                a.set_title(f"|φ| P3 px; masked mean ({pm[0]:.1f},{pm[1]:.1f}) vs label ({o[0]:.0f},{o[1]:.0f})", fontsize=8)
            else:
                a.set_title(f"|φ| P3 px (mean {mag.mean():.2f}); no label", fontsize=8)
        for a in axs[r]:
            a.axis("off")
    plt.tight_layout(); plt.savefig(opt.out, dpi=80); print("saved", opt.out)
    e = np.array(errs)
    print(f"matched images {n_match}; IR-box+offset -> nearest RGB-box centre error px: "
          f"median {np.median(e):.2f}, 90% {np.percentile(e, 90):.2f}, max {e.max():.2f}" if len(e) else "no matches")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/mbu_paired.yaml"))
    ap.add_argument("--hyp", default=str(ROOT / "data/hyps/hyp.mbu.yaml"))
    ap.add_argument("--weights", default="")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--matched-only", action="store_true")
    ap.add_argument("--out", default="offsets.png")
    main(ap.parse_args())
