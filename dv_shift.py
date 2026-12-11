"""DV-Shift: DroneVehicle with synthetic RGB-IR misalignment (same idea as the DVMA protocol of JFRDet, arXiv 2608.10680,
here translation only, so every object's true offset is known exactly).

For each pair, the RGB image (and its labels) is translated by (dx, dy) ~ U(-S, S)^2 px at 640x512 (S = 32 by default,
median |shift| ~ 23 px, about the MBU median at its working size). Uncovered pixels are filled with 0 (black, as at
the edge of a sensor's field of view). RGB boxes are shifted and clipped; boxes with < 2 px or < 25 % of their area
left are dropped, so objects pushed out of the RGB view become IR-only objects (as in MBU). IR images and labels are
unchanged (symlinked). The shifts are fixed by --seed and saved to shifts_<split>.csv.

  python dv_shift.py val test train
"""
import argparse
import csv
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

SRC = Path("/home/elsas/datasets/DV")
OUT = Path("/home/elsas/datasets/DVS")
W, H = 640, 512


def shift_one(a):
    split, stem, dx, dy = a
    im = Image.open(SRC / "rgb_sa/images" / split / f"{stem}.jpg")
    out = Image.new("RGB", (W, H), (0, 0, 0))
    out.paste(im, (dx, dy))                                       # content moves by (+dx, +dy): RGB = IR + (dx, dy)
    out.save(OUT / "rgb_sa/images" / split / f"{stem}.jpg", quality=95)
    lines, kept, lost = [], 0, 0
    for ln in open(SRC / "rgb_sa/labels" / split / f"{stem}.txt").read().split("\n"):
        if not ln.strip():
            continue
        c, xc, yc, w, h = ln.split()
        xc, yc, w, h = float(xc) * W + dx, float(yc) * H + dy, float(w) * W, float(h) * H
        x0, x1 = max(xc - w / 2, 0), min(xc + w / 2, W)
        y0, y1 = max(yc - h / 2, 0), min(yc + h / 2, H)
        if x1 - x0 < 2 or y1 - y0 < 2 or (x1 - x0) * (y1 - y0) < 0.25 * w * h:
            lost += 1
            continue
        kept += 1
        lines.append(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
    open(OUT / "rgb_sa/labels" / split / f"{stem}.txt", "w").writelines(lines)
    return kept, lost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="*", default=["val", "test", "train"])
    ap.add_argument("--max-shift", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    opt = ap.parse_args()
    for split in opt.splits:
        for k in ("images", "labels"):
            (OUT / "rgb_sa" / k / split).mkdir(parents=True, exist_ok=True)
            (OUT / "ir" / k).mkdir(parents=True, exist_ok=True)
            link = OUT / "ir" / k / split
            if not link.exists():
                os.symlink(SRC / "ir" / k / split, link)            # IR unchanged
        stems = sorted(p.stem for p in (SRC / "ir/images" / split).glob("*.jpg"))
        rng = random.Random(f"{opt.seed}-{split}")
        S = opt.max_shift
        jobs = [(split, s, rng.randint(-S, S), rng.randint(-S, S)) for s in stems]
        with open(OUT / f"shifts_{split}.csv", "w", newline="") as f:
            csv.writer(f).writerows([("stem", "dx", "dy")] + [(s, dx, dy) for _, s, dx, dy in jobs])
        kept = lost = 0
        with ProcessPoolExecutor(8) as ex:
            for k, l in ex.map(shift_one, jobs, chunksize=64):
                kept += k
                lost += l
        mags = sorted((dx * dx + dy * dy) ** 0.5 for *_, dx, dy in jobs)
        print(f"{split}: {len(jobs)} pairs, median |shift| {mags[len(mags) // 2]:.1f}px, RGB boxes kept {kept}, "
              f"pushed out of RGB view {lost} ({100 * lost / max(kept + lost, 1):.1f}%)", flush=True)
    print("SHIFT DONE")


if __name__ == "__main__":
    main()
