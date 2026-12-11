"""Offline check (NO training) of the DENSE SCM (SaliencyPrior) used by SPOT-Align, on MBU test, test-loader geometry
(rect, 320). For each IR drone with a matched RGB box: error of the prior ds at the drone's stride-4 cell vs the true
offset (RGB centre - IR centre), reported in px at 640x512. Presence AUC of c for drones without an RGB match.
Compare with check_saliency_align.py: zero 44.8 px, trained TA (E1) 6.2 px, per-box saliency peak 4.5 px.
  python check_scm_dense.py [--conf-off]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT.parent)):
    if p not in sys.path:
        sys.path.append(p)
from craft_modules import SaliencyPrior  # noqa: E402
from paired_datasets import create_paired_dataloader  # noqa: E402
from utils.general import check_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--D", type=int, default=12)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--c0", type=float, default=0.5)
    ap.add_argument("--task", default="test", choices=["val", "test"])
    ap.add_argument("--out", default=str(ROOT.parent / "runs/eval/scm_dense_check.json"))
    opt = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sp = SaliencyPrior(opt.k, opt.D, opt.tau, opt.c0).to(dev)
    data = check_dataset(str(ROOT / "data/mbu_paired.yaml"))
    loader = create_paired_dataloader(data[opt.task], 320, 16, 32, hyp=None, rect=True, pad=0.5, workers=2,
                                      train=True, rgb_swap=("/ir/", "/rgb_sa/"), prefix="test: ")[0]
    err_raw, err_conf, err_small, c_pres, c_abs, mags = [], [], [], [], [], []
    for im, t_ir, t_rgb, paths, shapes in loader:
        im = im.to(dev).float() / 255
        sp(im)
        ds, c = sp.last                                   # (B,2,h4,w4) input px (conf-scaled), (B,1,h4,w4)
        _, _, H, W = im.shape
        for si in range(im.shape[0]):
            gx = shapes[si][1][0][1]                     # letterbox gain (320 / 640 = 0.5)
            bi = t_ir[t_ir[:, 0] == si, 2:6].numpy() * [W, H, W, H]
            br = t_rgb[t_rgb[:, 0] == si, 2:6].numpy() * [W, H, W, H]
            for b in bi:
                i, j = min(int(b[1] / 4), c.shape[2] - 1), min(int(b[0] / 4), c.shape[3] - 1)
                cv = float(c[si, 0, i, j])
                present = False
                if len(br):
                    d = np.abs(br[:, :2] - b[:2])
                    ok = (d[:, 0] <= W / 4) & (d[:, 1] <= H / 4)
                    k = int(np.argmin(np.where(ok, d.sum(1), np.inf)))
                    present = bool(ok[k])
                if not present:
                    c_abs.append(cv)
                    continue
                c_pres.append(cv)
                t = (br[k, :2] - b[:2]) / gx                    # px at 640
                f = ds[si, :, i, j].cpu().numpy() / gx
                conf = 1 / (1 + np.exp(-(cv - opt.c0) / 0.05))
                fr = f / max(conf, 1e-6)                        # undo the conf scaling = raw soft-argmax
                mags.append(float(np.hypot(*t)))
                err_conf.append(float(np.hypot(*(f - t))))
                err_raw.append(float(np.hypot(*(fr - t))))
                if b[2] * b[3] / gx / gx < 32 ** 2:
                    err_small.append(float(np.hypot(*(f - t))))
    pa, ab = np.array(c_pres), np.array(c_abs)
    auc = float((pa[:, None] > ab[None]).mean() + 0.5 * (pa[:, None] == ab[None]).mean()) if len(ab) else None
    st = lambda e: dict(n=len(e), median=float(np.median(e)), le8=float((np.array(e) <= 8).mean() * 100))  # noqa
    res = dict(opt=vars(opt), n_present=len(pa), n_absent=len(ab), true_median=float(np.median(mags)),
               prior_conf=st(err_conf), prior_raw=st(err_raw), prior_conf_small=st(err_small), presence_auc_c=auc,
               c_present_mean=float(pa.mean()), c_absent_mean=float(ab.mean()) if len(ab) else None)
    json.dump(res, open(opt.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
