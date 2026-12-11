"""Convert DroneVehicle (VisDrone) to the MBU paired layout used by CRAFT.

Source: /home/elsas/datasets/DroneVehicle/{train,val,test}/{X}img (RGB), {X}imgr (IR), {X}label (RGB xml), {X}labelr (IR xml)
Out:    /home/elsas/datasets/DV/ir/{images,labels}/{split}/NNNNN.{jpg,txt}
        /home/elsas/datasets/DV/rgb_sa/{images,labels}/{split}/NNNNN.{jpg,txt}
Steps:  crop the 100-px white border (840x712 -> 640x512, both modalities, the standard pre-processing);
        oriented polygon -> axis-aligned box (min/max of the 4 corners), shift by -100, clip to the image;
        drop boxes < 2 px wide/high after clipping; YOLO txt (cls xc yc w h, normalised).
Classes (DroneVehicle order): 0 car, 1 truck, 2 bus, 3 van, 4 freight car ('feright car' / 'feright_car' / ... spellings).
"""
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

SRC = Path("/home/elsas/datasets/DroneVehicle")
OUT = Path("/home/elsas/datasets/DV")
B = 100
W, H = 640, 512
NAMES = ["car", "truck", "bus", "van", "freight car"]


def cls_id(name):
    n = name.strip().lower().replace("_", " ")
    if n in ("car",):
        return 0
    if n.startswith("truck") or n == "truvk":
        return 1
    if n.startswith("bus"):
        return 2
    if n.startswith("van"):
        return 3
    if "fre" in n or "feright" in n:
        return 4
    return None


def boxes(xml):
    out, bad = [], []
    if not xml.exists():
        return out, bad
    for o in ET.parse(xml).getroot().iter("object"):
        name = o.findtext("name", "")
        c = cls_id(name)
        if c is None:
            bad.append(name)
            continue
        pg = o.find("polygon")
        if pg is not None:
            xs = [float(pg.findtext(f"x{i}")) for i in range(1, 5)]
            ys = [float(pg.findtext(f"y{i}")) for i in range(1, 5)]
        else:   # a few files use bndbox / point lists
            bb = o.find("bndbox")
            if bb is None:
                pts = o.find("point")
                bad.append(name + "?geom")
                continue
            xs = [float(bb.findtext("xmin")), float(bb.findtext("xmax"))]
            ys = [float(bb.findtext("ymin")), float(bb.findtext("ymax"))]
        x0, x1 = max(min(xs) - B, 0), min(max(xs) - B, W)
        y0, y1 = max(min(ys) - B, 0), min(max(ys) - B, H)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        out.append((c, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H))
    return out, bad


def one(args):
    split, stem = args
    res = {}
    try:                                    # one source image is corrupt in the HF zip (train 04991): skip that pair
        for d in (f"{split}imgr", f"{split}img"):
            Image.open(SRC / split / d / f"{stem}.jpg").load()
    except Exception as e:
        print("SKIP", split, stem, e, flush=True)
        return {}
    for mod, img_d, lab_d in (("ir", f"{split}imgr", f"{split}labelr"), ("rgb_sa", f"{split}img", f"{split}label")):
        im = Image.open(SRC / split / img_d / f"{stem}.jpg").convert("RGB")
        assert im.size == (W + 2 * B, H + 2 * B), (split, stem, mod, im.size)
        im.crop((B, B, B + W, B + H)).save(OUT / mod / "images" / split / f"{stem}.jpg", quality=95)
        bx, bad = boxes(SRC / split / lab_d / f"{stem}.xml")
        with open(OUT / mod / "labels" / split / f"{stem}.txt", "w") as f:
            f.writelines(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in bx)
        res[mod] = (Counter(c for c, *_ in bx), bad)
    return res


def main():
    splits = sys.argv[1:] or ["val", "test", "train"]
    for split in splits:
        for mod in ("ir", "rgb_sa"):
            for k in ("images", "labels"):
                (OUT / mod / k / split).mkdir(parents=True, exist_ok=True)
        stems = sorted(p.stem for p in (SRC / split / f"{split}imgr").glob("*.jpg"))
        cnt = {"ir": Counter(), "rgb_sa": Counter()}
        bad = Counter()
        with ProcessPoolExecutor(8) as ex:
            for r in ex.map(one, [(split, s) for s in stems], chunksize=64):
                for mod, (c, b) in r.items():
                    cnt[mod].update(c)
                    bad.update(b)
        print(split, len(stems), "pairs |", {m: [cnt[m][i] for i in range(5)] for m in cnt}, "| unknown:", dict(bad),
              flush=True)
    print("CONVERT DONE")


if __name__ == "__main__":
    main()
