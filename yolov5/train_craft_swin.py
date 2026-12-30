"""
Train CRAFT-Swin (models/craft_swin.py: Swin-T backbone + YOLOv5su neck/head).
The training loop is train_craft_u.py itself (same data, losses, jitter, schedule, EMA, best.pt rule); two things differ:
  1. the model class,
  2. the ImageNet Swin-T body gets a smaller learning rate: lr0 * --backbone-lr-mult (0.002 * 0.05 = 1e-4, the usual
     AdamW lr for Swin detectors; 0.002 is far too high for it).

  Stage 1 (RGB, once):  --stage1-rgb                                             --name swin_rgb_sa_s1
  IR only:              --fusion none                                            --name swin_ir_only_s1
  IR + jitter:          --fusion none --ir-jitter                                --name swin_ir_jitter_s1
  CRAFT:                --ir-jitter --rgb-weights .../swin_rgb_sa_s1/weights/best.pt  --name swin_craft_s1
Test: eval_craft_u.py (Stage 1: add --data data/mbu_rgb_stage1.yaml, which --stage1-rgb writes).
"""
import argparse
import sys

import yaml

import train_craft_u as T
from models.craft_swin import CRAFTSwin

_base_optimizer = T.build_optimizer


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.05)
    ap.add_argument("--stage1-rgb", action="store_true")
    extra, rest = ap.parse_known_args()
    if extra.stage1_rgb:
        if any(a.split("=")[0] in ("--ir-jitter", "--fusion") for a in rest):
            ap.error("--stage1-rgb sets the fusion itself and never uses IR jitter")
        rest += ["--fusion", "none"]
    sys.argv = [sys.argv[0]] + rest
    opt = T.parse_opt()
    if opt.fusion != "none" and not any(a.startswith("--rgb-weights") for a in rest):
        ap.error("CRAFT needs --rgb-weights (Stage-1 Swin-T best.pt)")
    if extra.stage1_rgb:            # same data yaml with RGB as the detector input; the IR image is loaded but not used
        d = yaml.safe_load(open(opt.data))
        d["path"], d["rgb_path"] = d["rgb_path"], d["path"]
        opt.data = str(T.ROOT / "data/mbu_rgb_stage1.yaml")
        yaml.safe_dump(d, open(opt.data, "w"), sort_keys=False)
    opt.backbone_lr_mult, opt.stage1_rgb = extra.backbone_lr_mult, extra.stage1_rgb      # saved in opt.yaml

    def build_optimizer(model, lr, momentum, decay):
        o = _base_optimizer(model, lr, momentum, decay)
        body = {id(p) for p in model.swin_ir.body.parameters()} | {id(p) for p in model.swin_ir.norms[2].parameters()}
        for g in list(o.param_groups):
            slow = [p for p in g["params"] if id(p) in body]
            g["params"] = [p for p in g["params"] if id(p) not in body]
            if slow:
                o.add_param_group({**{k: v for k, v in g.items() if k != "params"}, "params": slow,
                                   "lr": lr * extra.backbone_lr_mult, "param_group": g["param_group"] + "_swin"})
        T.LOGGER.info("lr groups: " + ", ".join(f"{g['param_group']} {len(g['params'])}x{g['lr']:.2g}" for g in o.param_groups))
        return o

    T.CRAFTU, T.build_optimizer = CRAFTSwin, build_optimizer
    T.train(opt)


if __name__ == "__main__":
    main()
