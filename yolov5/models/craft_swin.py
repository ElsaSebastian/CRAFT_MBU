"""
CRAFT-Swin: CRAFT with a Swin-T (transformer) backbone and the YOLOv5su neck + head.
Question it answers: does CRAFT's gain also hold on a transformer backbone?

Compared with CRAFTU (models/craft_u.py) ONLY the backbone changes:
  YOLOv5su layers 0-8 -> torchvision Swin-T (ImageNet-1K weights), stages 2/3/4 = strides 8/16/32, 192/384/768 channels,
  each followed by LayerNorm and a 1x1 Conv to 128/256/512, the channel sizes the YOLOv5su neck expects.
  SPPF (layer 9), neck and Detect head keep their COCO weights; CRAFTBlock, its places (P3, P4, P5 after SPPF) and all
  losses are the same.
RGB branch = same Swin-T + 1x1 convs + SPPF from the Stage-1 RGB run (this model, fusion='none', RGB images), frozen.
Input x (B, 6, H, W) = [IR | RGB] in [0, 1]; ImageNet mean/std are applied inside the backbone.
"""
from copy import deepcopy

import torch
import torch.nn as nn
from torchvision.models import Swin_T_Weights, swin_t
from ultralytics.nn.modules import Conv

from models.craft_u import CRAFTU, CRAFTBlock, DetectionModel

P3, P4, P5 = 4, 6, 9                    # layer numbers of the YOLOv5su backbone outputs


class SwinT(nn.Module):
    def __init__(self, out=(128, 256, 512), pretrained=False):
        super().__init__()
        m = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1 if pretrained else None)
        self.body = m.features            # 0 patch embed, 1 stage1, 2 merge, 3 stage2, 4 merge, 5 stage3, 6 merge, 7 stage4
        self.taps = (3, 5, 7)
        self.norms = nn.ModuleList([nn.LayerNorm(192), nn.LayerNorm(384), m.norm])
        self.proj = nn.ModuleList(Conv(c, o, 1) for c, o in zip((192, 384, 768), out))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        out = []
        for i, layer in enumerate(self.body):
            x = layer(x)                                                # (B, H, W, C)
            if i in self.taps:
                k = len(out)
                out.append(self.proj[k](self.norms[k](x).permute(0, 3, 1, 2)))
        return out


class CRAFTSwin(CRAFTU):
    def __init__(self, cfg_u="yolov5su.yaml", cfg_rgb=None, nc=1, gate="pixel", fusion="mff", spot=False):
        nn.Module.__init__(self)
        assert not spot, "SPOT is not ported to Swin"
        self.ir = DetectionModel(cfg_u, nc=nc, verbose=False)
        for i in range(P5):                                             # layers 0-8 are replaced by Swin-T
            old, new = self.ir.model[i], nn.Identity()
            new.i, new.f, new.type = old.i, old.f, "removed"
            self.ir.model[i] = new
        self.swin_ir = SwinT(pretrained=True)
        self.tmm_layers = (P3, P4, P5)
        self.fusion, self.gate = fusion, gate
        self.rgb_frozen = False
        self.aux = self.coarse_flow = self.spot = None
        if fusion != "none":
            self.rgb = nn.ModuleDict({"swin": SwinT(), "sppf": deepcopy(self.ir.model[P5])})   # filled from Stage 1
            self.tmm = nn.ModuleList(CRAFTBlock(c, gate=gate, fusion="mff") for c in (128, 256, 512))
        self.stride = self.ir.stride
        self.names = {0: "uav"}

    def load_rgb_backbone(self, ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu")
        sd = (ck.get("ema") or ck["model"]).float().state_dict()
        pre = {"swin_ir.": "swin.", f"ir.model.{P5}.": "sppf."}
        new = {b + k[len(a):]: v for k, v in sd.items() for a, b in pre.items() if k.startswith(a)}
        self.rgb.load_state_dict(new, strict=True)
        return len(new)

    def _run_rgb(self, x):
        p3, p4, p5 = self.rgb["swin"](x)
        return [p3, p4, self.rgb["sppf"](p5)]

    def forward(self, x):
        """Training: Detect's dict of raw outputs. Eval: (y (B, 4+nc, N), raw). Same as CRAFTU."""
        p3, p4, p5 = self.swin_ir(x[:, :3])
        feats = [p3, p4, self.ir.model[P5](p5)]
        aux = []
        if self.fusion != "none":
            with torch.set_grad_enabled(torch.is_grad_enabled() and not self.rgb_frozen):
                f_rgb = self._run_rgb(x[:, 3:])
            for k, block in enumerate(self.tmm):
                feats[k], phi, w = block(f_rgb[k], feats[k])
                aux.append((phi, w))
        y = [None] * (P5 + 1)
        y[P3], y[P4], y[P5] = feats
        x = feats[2]
        for m in self.ir.model[P5 + 1:]:                                # neck + head, unchanged
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.ir.save else None)
        self.aux = aux
        return x
