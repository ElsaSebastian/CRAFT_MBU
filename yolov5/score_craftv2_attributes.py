"""Score dumped CRAFTv2 MBU predictions with the exact MBUDet attribute scorer (score() in
eval_mbudet_attributes.py: YOLOv5 ap_per_class, IoU 0.5:0.95, COCO size bands, attributes per video).

Usage (mbudet env, from /home/elsas/mbudet/yolov5):
    python score_craftv2_attributes.py --preds /home/elsas/msdn/craft_v2/runs/eval_mbu_run01/preds_test.pt \
        --out ../runs/eval/craftv2_mbu_run01_attributes.json
"""
import argparse
import json

import torch

from eval_mbudet_attributes import ATTRS, SIZES, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--attrs", default="/home/elsas/Anti-UAV/mamba/anti-uav-dataset-300/label_new/test.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = torch.load(a.preds, map_location="cpu")
    images = d["images"]
    seq_attrs = json.load(open(a.attrs))
    res = {"Overall": score(images)}
    for name, band in SIZES.items():
        res[name] = score(images, band)
    for at in ATTRS:
        res[at] = score([x for x in images if at in seq_attrs.get(x["seq"], [])])
    for k, v in res.items():
        if v:
            print(f"{k:<8} imgs {v['n_images']:5d} drones {v['n_drones']:5d}  AP50 {v['AP50']*100:5.1f}  "
                  f"AP75 {v['AP75']*100:5.1f}  AP50:95 {v['AP50_95']*100:5.1f}  P {v['P']*100:5.1f}  R {v['R']*100:5.1f}")
    json.dump(dict(results=res, checkpoint=d["checkpoint"], epoch=d["epoch"]), open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
