"""
CRAFT model on YOLOv5 v6.1: the MBUDet dual-backbone model with the fusion blocks swapped for CRAFTBlock.
gate='scalar' reproduces MBUDet exactly; gate='pixel' is experiment E1.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]          # /home/elsas/craft_mbu (holds craft_modules.py)
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from craft_modules import CoarseP5, CRAFTBlock, Scale  # noqa: E402

from models.mbudet import MBUDet, TMM_LAYERS  # noqa: E402


class CRAFT(MBUDet):
    def __init__(self, cfg="yolov5s.yaml", nc=1, anchors=None, tmm_layers=TMM_LAYERS, gate="pixel", coarse=False, align="warp", fusion="mff"):
        super().__init__(cfg, nc=nc, anchors=anchors, tmm_layers=tmm_layers)
        chs = [self._out_ch(self.ir.model[i]) for i in self.tmm_layers]
        self.gate = gate
        self.tmm = nn.ModuleList(CRAFTBlock(c, gate=gate, align=align, fusion=fusion) for c in chs)
        self.use_coarse = coarse
        self.coarse_flow = None
        if coarse:   # E4
            self.coarse = CoarseP5(chs[-1])
            self.gamma = Scale()

    def forward(self, x, augment=False, profile=False, visualize=False, val=False):
        if not getattr(self, "use_coarse", False):   # old checkpoints (E1, E2) have no such attribute
            return super().forward(x)
        # E4 coarse-to-fine. The fused features only feed the neck (never the IR backbone), so the whole IR
        # backbone runs first, the P5 attention gives a coarse flow, then fusion runs at P5, P4, P3 with it.
        x_ir, x_rgb = x[:, :3], x[:, 3:]
        if self.rgb_frozen:
            with torch.no_grad():
                f_rgb = self._run_rgb(x_rgb)
        else:
            f_rgb = self._run_rgb(x_rgb)
        y, f_ir, aux = [], {}, []
        x = x_ir
        last = max(self.tmm_layers)
        for m in self.ir.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if (m.i in self.ir.save or m.i in self.tmm_layers) else None)
            if m.i in self.tmm_layers:
                f_ir[m.i] = x
            if m.i == last:
                flow5 = self.coarse(f_rgb[last], x)                  # P5 pixels
                self.coarse_flow = flow5
                for k, i in enumerate(self.tmm_layers):
                    f = f_ir[i]
                    r = f.shape[-1] / x.shape[-1]                     # P5 px -> this level's px
                    init = self.gamma(F.interpolate(flow5, size=f.shape[-2:], mode="bilinear",
                                                    align_corners=False) * r)
                    fused, phi, w = self.tmm[k](f_rgb[i], f, init)
                    aux.append((phi, w))
                    y[i] = fused
                x = y[last]
        self.aux = aux
        return x
