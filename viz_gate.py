"""
Visualise the E1 pixel gate alpha(x, y) on MBU test frames, and summarise it over the whole test split.

alpha is the weight on the (aligned) RGB feature at each feature cell: P3 40x32, P4 20x16, P5 10x8 for a 320x256 input.
alpha near 1 = trust RGB here, near 0 = ignore RGB here.

  python viz_gate.py --weights runs/craft_e1_pixelgate/weights/best.pt --out runs/viz/gate_e1
  -> gate_examples.png (figure), gate_stats.json (test-split summary)
"""
import argparse
import glob
import json
import os
import random
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path[:0] = ["/home/elsas/craft_mbu/yolov5", "/home/elsas/craft_mbu"]

MBU = "/home/elsas/mbudet/MBU"
ATTRS = "/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/test.json"
W_IN, H_IN = 320, 256
LEVELS = ["P3", "P4", "P5"]


def read_box(f):
    if not os.path.exists(f):
        return None
    v = open(f).read().split()
    return [float(x) for x in v[1:5]] if len(v) >= 5 else None


def load_pair(stem):
    ir = cv2.resize(cv2.imread(f"{MBU}/ir/images/test/{stem}.jpg"), (W_IN, H_IN), interpolation=cv2.INTER_AREA)
    rgb = cv2.resize(cv2.imread(f"{MBU}/rgb_sa/images/test/{stem}.jpg"), (W_IN, H_IN), interpolation=cv2.INTER_AREA)
    x = np.concatenate([ir[..., ::-1], rgb[..., ::-1]], 2).transpose(2, 0, 1)      # BGR->RGB, as the loader
    return ir[..., ::-1].copy(), rgb[..., ::-1].copy(), torch.from_numpy(np.ascontiguousarray(x)).float() / 255


def box_px(b):
    xc, yc, w, h = b
    return (xc - w / 2) * W_IN, (yc - h / 2) * H_IN, w * W_IN, h * H_IN


@torch.no_grad()
def gates(model, x, dev):
    model(x.to(dev))
    return [w[:, 0].float().cpu().numpy() for (_, w) in model.aux]     # list over levels of (B, h, w)


def alpha_in_box(a, b):
    """mean alpha over the feature cells covered by the box (normalised xywh)."""
    h, w = a.shape
    x0, y0, bw, bh = box_px(b)
    c0, c1 = int(x0 / W_IN * w), int(np.ceil((x0 + bw) / W_IN * w))
    r0, r1 = int(y0 / H_IN * h), int(np.ceil((y0 + bh) / H_IN * h))
    return float(a[max(0, r0):max(r0 + 1, r1), max(0, c0):max(c0 + 1, c1)].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/elsas/craft_mbu/runs/craft_e1_pixelgate/weights/best.pt")
    ap.add_argument("--out", default="/home/elsas/craft_mbu/runs/viz/gate_e1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.weights, map_location="cpu")
    model = (ck.get("ema") or ck["model"]).float().to(dev).eval()
    seq_attrs = json.load(open(ATTRS))

    # ---------------------------------------------------------------- whole test split: alpha inside the IR box
    stems = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{MBU}/ir/images/test/*.jpg"))
    rows = []
    for i in range(0, len(stems), 32):
        chunk = stems[i:i + 32]
        xs = torch.stack([load_pair(s)[2] for s in chunk])
        G = gates(model, xs, dev)
        for j, s in enumerate(chunk):
            bi = read_box(f"{MBU}/ir/labels/test/{s}.txt")
            if not bi:
                continue
            br = read_box(f"{MBU}/rgb_sa/labels/test/{s}.txt")
            seq = s.rsplit("_", 1)[0]
            rows.append(dict(stem=s, seq=seq, in_rgb=br is not None, tc_hard="TC-HARD" in seq_attrs.get(seq, []),
                             small=bi[2] * 640 * bi[3] * 512 < 32 ** 2,
                             box=[alpha_in_box(G[l][j], bi) for l in range(3)],
                             bg=[float(G[l][j].mean()) for l in range(3)]))
    stats = {}
    for name, sel in [("all", lambda r: True), ("drone also in RGB", lambda r: r["in_rgb"]),
                      ("drone NOT in RGB", lambda r: not r["in_rgb"]), ("TC-HARD", lambda r: r["tc_hard"]),
                      ("not TC-HARD", lambda r: not r["tc_hard"]), ("small", lambda r: r["small"])]:
        rs = [r for r in rows if sel(r)]
        if rs:
            stats[name] = dict(n=len(rs), **{f"alpha_box_{L}": round(float(np.mean([r["box"][l] for r in rs])), 3)
                                             for l, L in enumerate(LEVELS)},
                               **{f"alpha_image_{L}": round(float(np.mean([r["bg"][l] for r in rs])), 3)
                                  for l, L in enumerate(LEVELS)})
    json.dump(stats, open(f"{a.out}/gate_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))

    # ---------------------------------------------------------------- example figure
    random.seed(a.seed)
    pick = []
    for cond, k in [(lambda r: r["tc_hard"] and r["in_rgb"], 2), (lambda r: not r["tc_hard"] and r["in_rgb"]
                                                                 and not r["small"], 1),
                    (lambda r: r["small"] and r["in_rgb"], 1), (lambda r: not r["in_rgb"], 2)]:
        cand = [r for r in rows if cond(r) and r["seq"] not in {p["seq"] for p in pick}]
        pick += random.sample(cand, min(k, len(cand)))
    n = len(pick)
    fig, ax = plt.subplots(n, 5, figsize=(17, 2.9 * n))
    for i, r in enumerate(pick):
        ir, rgb, x = load_pair(r["stem"])
        G = gates(model, x[None], dev)
        bi = read_box(f"{MBU}/ir/labels/test/{r['stem']}.txt")
        br = read_box(f"{MBU}/rgb_sa/labels/test/{r['stem']}.txt")
        tag = ("TC-HARD" if r["tc_hard"] else "normal") + (", small" if r["small"] else "") + \
              ("" if r["in_rgb"] else ", NOT in RGB")
        panels = [(ir, f"IR (GT box)\n{r['stem']}\n[{tag}]"), (rgb, "RGB-SA (RGB GT box)")]
        for l, L in enumerate(LEVELS):
            panels.append((G[l][0], f"alpha {L} {G[l][0].shape[1]}x{G[l][0].shape[0]}\n"
                                    f"mean in IR box = {r['box'][l]:.2f}"))
        for c, (im, title) in enumerate(panels):
            A = ax[i, c]
            if c < 2:
                A.imshow(im)
            else:
                A.imshow(ir, alpha=1.0)
                hm = A.imshow(im, cmap="viridis", vmin=0, vmax=1, alpha=0.6, extent=(0, W_IN, H_IN, 0),
                              interpolation="nearest")
            b = bi if c != 1 else br
            if b:
                x0, y0, w, h = box_px(b)
                A.add_patch(plt.Rectangle((x0, y0), w, h, fill=False, ec="red" if c != 1 else "orange", lw=1.5))
            A.set_title(title, fontsize=8)
            A.axis("off")
    fig.colorbar(hm, ax=ax[:, 2:].ravel().tolist(), shrink=0.6, label="alpha (weight on RGB feature)")
    fig.suptitle("E1 pixel gate: where the model trusts RGB (yellow) vs ignores it (dark)", fontsize=11)
    fig.savefig(f"{a.out}/gate_examples.png", dpi=110, bbox_inches="tight")
    print("saved", f"{a.out}/gate_examples.png")


if __name__ == "__main__":
    main()
