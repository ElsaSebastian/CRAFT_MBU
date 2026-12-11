"""
SA (size alignment, paper Fig. 3): resize every RGB frame straight to the IR size (640x512, no letterbox).
Normalised YOLO labels don't change under a direct resize, so they are copied as they are.

  python make_rgb_sa.py --mbu MBU      ->  MBU/rgb_sa/{images,labels}/{train,val,test}/
"""
import argparse, glob, os, shutil
from multiprocessing import Pool

import cv2

IR_W, IR_H = 640, 512


def job(args):
    src, dst = args
    if not os.path.exists(dst):
        im = cv2.imread(src)
        im = cv2.resize(im, (IR_W, IR_H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(dst, im, [cv2.IMWRITE_JPEG_QUALITY, 95])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbu", default="MBU")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    jobs = []
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(a.mbu, "rgb_sa", kind, split), exist_ok=True)
        for f in sorted(glob.glob(os.path.join(a.mbu, "rgb", "images", split, "*.jpg"))):
            jobs.append((f, f.replace(os.sep + "rgb" + os.sep, os.sep + "rgb_sa" + os.sep)))
        for f in glob.glob(os.path.join(a.mbu, "rgb", "labels", split, "*.txt")):
            shutil.copy(f, f.replace(os.sep + "rgb" + os.sep, os.sep + "rgb_sa" + os.sep))
    with Pool(a.workers) as p:
        p.map(job, jobs, chunksize=64)
    print("resized", len(jobs), "RGB frames to", (IR_W, IR_H))
