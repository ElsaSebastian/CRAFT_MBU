"""
Evaluate on the MBU IR test split (IR labels), img 320: P, R, F1, AP50, AP50-95.
Uses v6.1 val.run with its defaults (conf 0.001, NMS IoU 0.6). For one class, P/R are taken at the max-F1
confidence (ap_per_class), so F1 = 2PR/(P+R).

  MBUDet (paired):        python eval_mbudet.py --weights runs/stage2/mbudet/weights/best.pt
  plain YOLOv5 baseline:  python eval_mbudet.py --yolo --data data/mbu_ir.yaml --weights runs/baseline/ir/weights/best.pt
"""
import argparse
import json
import sys
from pathlib import Path

import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
for p in (ROOT, ROOT.parent):
    if str(p) not in sys.path:
        sys.path.append(str(p))

import val  # noqa: E402
from paired_datasets import create_paired_dataloader  # noqa: E402
from utils.general import check_dataset, colorstr  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402


def main(opt):
    data = check_dataset(opt.data)
    if opt.yolo:
        res, _, _ = val.run(data, weights=opt.weights, batch_size=opt.batch_size, imgsz=opt.imgsz, task=opt.task,
                            workers=opt.workers, device=opt.device, project=opt.project, name=opt.name, exist_ok=True, plots=False)
    else:
        device = select_device(opt.device, batch_size=opt.batch_size)
        ck = torch.load(opt.weights, map_location="cpu")
        model = (ck.get("ema") or ck["model"]).float().to(device).eval()
        swap = ("/" + Path(data["path"]).name + "/", "/" + Path(data["rgb_path"]).name + "/")
        loader = create_paired_dataloader(data[opt.task], opt.imgsz, opt.batch_size, int(model.stride.max()),
                                          hyp=None, rect=True, pad=0.5, workers=opt.workers, train=False,
                                          rgb_swap=swap, prefix=colorstr(f"{opt.task}: "))[0]
        save_dir = Path(opt.project) / opt.name
        save_dir.mkdir(parents=True, exist_ok=True)
        res, _, _ = val.run(data, batch_size=opt.batch_size, imgsz=opt.imgsz, model=model, dataloader=loader,
                            save_dir=save_dir, plots=False, verbose=True)
    p, r, ap50, ap = res[:4]
    f1 = 2 * p * r / (p + r + 1e-16)
    out = {"weights": str(opt.weights), "split": opt.task, "P": p, "R": r, "F1": f1, "AP50": ap50, "AP50-95": ap}
    print(colorstr("bold", "RESULT ") + "  ".join(f"{k} {100 * v:.1f}" for k, v in out.items() if k in
                                                ("P", "R", "F1", "AP50", "AP50-95")),
          "| paper MBUDet: P 97.3 R 87.0 F1 91.8 AP50 90.1 (lam 1/1); 97.5/87.0/92.0/90.4 (lam_field 0.1)")
    if opt.out:
        json.dump(out, open(opt.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default=str(ROOT / "data/mbu_paired.yaml"))
    ap.add_argument("--task", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)  # /dev/shm is 192 MB here
    ap.add_argument("--device", default="")
    ap.add_argument("--yolo", action="store_true", help="plain single-modality YOLOv5 checkpoint")
    ap.add_argument("--project", default=str(ROOT / "runs/eval"))
    ap.add_argument("--name", default="exp")
    ap.add_argument("--out", default="", help="write metrics json here")
    main(ap.parse_args())
