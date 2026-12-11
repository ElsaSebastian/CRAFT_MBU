"""
Rebuild the MBU dataset (MBUDet paper, Sec. 4.1) from Anti-UAV300 (318 RGB-IR video pairs).

Verified against a local Anti-UAV300 copy: taking frame indices 0, 40, 80, ... from every video
reproduces the paper's image counts exactly (train 7530 / val 3122 / test 4294 images).
Target counts match 11 of 12 numbers when keeping boxes with exist == 1 and w, h > 0
(only test-RGB is 2009 vs the paper's 2008).

Steps
  1. masks : write the fixed watermark mask per modality (text + RGB reticle) -> PNGs you can inspect/edit
  2. build : extract frames (every 40th), inpaint watermarks with cv2.inpaint, write YOLO labels

Usage
  python build_mbu.py masks --src <Anti-UAV300 root with train/val/test> --out MBU
  python build_mbu.py build --src <...> --out MBU [--no-inpaint]

Output layout (YOLOv5-style; one folder per modality, same file names so pairs line up):
  MBU/{rgb,ir}/images/{train,val,test}/<seq>_<frame:04d>.jpg
  MBU/{rgb,ir}/labels/{train,val,test}/<seq>_<frame:04d>.txt   (class xc yc w h, normalised; empty = no target)
  MBU/masks/{rgb,ir}_watermark.png
"""
import argparse, glob, json, os
import cv2
import numpy as np

STEP = 40                     # paper: 1 frame every 40 frames (20 fps video -> 1 frame / 2 s)
SPLITS = ("train", "val", "test")
MODS = {"rgb": ("visible", 1920, 1080), "ir": ("infrared", 640, 512)}


def seqs(src, split):
    return sorted(d for d in glob.glob(os.path.join(src, split, "*")) if os.path.isdir(d))


# ---------------------------------------------------------------- watermark masks
# Overlay geometry measured on Anti-UAV300 (identical in all 318 videos; extents taken as the max over
# 159 sequences so that longer azimuth/pitch values are still covered). Rectangles = (x0, y0, x1, y1).
RECTS = {
    "rgb": [(0, 12, 255, 64),        # 前端 可见光 (camera label)
            (1500, 16, 1920, 62),    # timestamp
            (0, 100, 460, 152),      # 方位 / 俯仰 (azimuth / pitch)
            (10, 998, 180, 1050)],   # occasional bottom-left tag, e.g. 民航飞机 (present in some sequences only)
    "ir":  [(0, 0, 640, 5),          # junk pixels on the top rows
            (0, 0, 3, 512),          # left edge column
            (0, 8, 115, 42),         # 前端 红外
            (0, 55, 245, 89),        # 方位 / 俯仰
            (430, 10, 640, 40)],     # timestamp
}
# RGB reticle: (x0, y0, x1, y1) line segments, drawn 5 px thick
RETICLE = [(960, 216, 960, 323), (960, 757, 960, 863), (384, 540, 576, 540), (1344, 540, 1536, 540),
           (576, 324, 768, 324), (576, 324, 576, 432), (1152, 324, 1344, 324), (1344, 324, 1344, 432),
           (576, 756, 768, 756), (576, 648, 576, 756), (1152, 756, 1344, 756), (1344, 648, 1344, 756)]


def watermark_mask(mod):
    """Fixed watermark mask in the style of paper Fig. 8: filled text rectangles (+ RGB reticle lines)."""
    _, W, H = MODS[mod]
    m = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in RECTS[mod]:
        cv2.rectangle(m, (x0, y0), (x1 - 1, y1 - 1), 255, -1)
    if mod == "rgb":
        for x0, y0, x1, y1 in RETICLE:
            cv2.line(m, (x0, y0), (x1, y1), 255, 5)
    return m


# ---------------------------------------------------------------- labels
def yolo_line(exist, box, W, H):
    """Anti-UAV gt_rect is [x, y, w, h] (top-left, pixels). Absent targets use [] or [0,0,0,0]."""
    if exist != 1 or len(box) != 4 or box[2] <= 0 or box[3] <= 0:
        return ""
    x, y, w, h = map(float, box)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return ""
    return f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n"


def build(src, out, inpaint=True, radius=5):
    masks = {}
    for mod in MODS:
        p = os.path.join(out, "masks", f"{mod}_watermark.png")
        masks[mod] = cv2.imread(p, 0) if inpaint else None
        if inpaint and masks[mod] is None:
            raise SystemExit(f"missing {p}; run the 'masks' step first")
    stats = {}
    for split in SPLITS:
        n_img, n_t = 0, {m: 0 for m in MODS}
        for d in seqs(src, split):
            seq = os.path.basename(d)
            for mod, (name, W, H) in MODS.items():
                ann = json.load(open(os.path.join(d, name + ".json")))
                img_dir = os.path.join(out, mod, "images", split); os.makedirs(img_dir, exist_ok=True)
                lbl_dir = os.path.join(out, mod, "labels", split); os.makedirs(lbl_dir, exist_ok=True)
                cap, i = cv2.VideoCapture(os.path.join(d, name + ".mp4")), 0
                n = len(ann["exist"])
                while True:
                    ok, f = cap.read()
                    if not ok or i >= n:
                        break
                    if i % STEP == 0:
                        if inpaint:   # paper: watermark mask + cv2.inpaint (method/radius not stated)
                            f = cv2.inpaint(f, masks[mod], radius, cv2.INPAINT_TELEA)
                        stem = f"{seq}_{i:04d}"
                        cv2.imwrite(os.path.join(img_dir, stem + ".jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        line = yolo_line(ann["exist"][i], ann["gt_rect"][i], W, H)
                        open(os.path.join(lbl_dir, stem + ".txt"), "w").write(line)
                        n_t[mod] += bool(line)
                        if mod == "rgb":
                            n_img += 2
                    i += 1
        stats[split] = (n_img, n_t)
        print(f"{split}: images={n_img} targets={sum(n_t.values())} (rgb {n_t['rgb']}, ir {n_t['ir']})")
    print("paper: train 7530/7309 (3578,3731) | val 3122/2983 (1462,1521) | test 4294/4127 (2008,2119)")
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["masks", "build"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="MBU")
    ap.add_argument("--no-inpaint", action="store_true")
    a = ap.parse_args()
    if a.step == "masks":
        os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
        for mod in MODS:
            m = watermark_mask(mod)
            cv2.imwrite(os.path.join(a.out, "masks", f"{mod}_watermark.png"), m)
            print(mod, "mask pixels:", int((m > 0).sum()))
    else:
        build(a.src, a.out, inpaint=not a.no_inpaint)
