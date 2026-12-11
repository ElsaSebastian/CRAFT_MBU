"""
MBUDet dual-backbone model on YOLOv5 v6.1 (new file; models/yolo.py is untouched).

Paper Fig. 3, as checked:
  - The two YOLOv5s backbones (layers 0-9) run fully separately. Nothing fused is fed back into the IR backbone.
  - At the outputs of backbone layers 4 / 6 / 9 (P3/8 128 ch, P4/16 256 ch, P5/32 512 ch for "s"), TMM(f_RGB, f_IR)
    gives f_fusion. It replaces the IR feature as the neck input (layers 10..24 see the fused P3/P4/P5).
  - The RGB backbone is loaded from Stage 1 ("Train RGB Detection", RGB labels at Size(H_IR, W_IR)) and frozen.
    Its BN layers are kept in eval mode (ASSUMPTION; the paper only says "Freeze Params").
Input: x (B, 6, H, W) = [IR (3) | RGB (3)], both already at the same letterboxed size.
"""
import sys
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]          # /home/elsas/mbudet (holds mbudet_modules.py)
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
from mbudet_modules import TMM  # noqa: E402

from models.yolo import Model  # noqa: E402

TMM_LAYERS = (4, 6, 9)


class MBUDet(nn.Module):
    def __init__(self, cfg="yolov5s.yaml", nc=1, anchors=None, tmm_layers=TMM_LAYERS):
        super().__init__()
        self.ir = Model(cfg, ch=3, nc=nc, anchors=anchors)                       # full YOLOv5s: IR backbone + neck + head
        rgb = Model(cfg, ch=3, nc=nc, anchors=anchors)
        self.rgb = nn.ModuleList(list(rgb.model)[:max(tmm_layers) + 1])        # RGB backbone only (layers 0-9)
        self.tmm_layers = tuple(tmm_layers)
        chs = [self._out_ch(self.ir.model[i]) for i in self.tmm_layers]
        self.tmm = nn.ModuleList(TMM(c) for c in chs)
        self.yaml = deepcopy(self.ir.yaml)
        self.stride = self.ir.stride
        self.names = self.ir.names
        self.rgb_frozen = False
        self.aux = None

    @staticmethod
    def _out_ch(m):
        for name in ("cv3", "cv2"):          # C3 -> cv3 (output conv), SPPF -> cv2
            if hasattr(m, name):
                return getattr(m, name).conv.out_channels
        return m.conv.out_channels

    # YOLOv5 utilities (ComputeLoss, check_anchors, val.run, EMA) look up `model.model[-1]`
    @property
    def model(self):
        return self.ir.model

    # ------------------------------------------------------------------ RGB branch (Stage 1 backbone)
    def load_rgb_backbone(self, ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu")
        sd = (ck.get("ema") or ck["model"]).float().state_dict()
        n = len(self.rgb)
        new = {k[len("model."):]: v for k, v in sd.items()
               if k.startswith("model.") and int(k.split(".")[1]) < n}
        missing, unexpected = self.rgb.load_state_dict(new, strict=True), None
        return len(new)

    def freeze_rgb(self):
        for p in self.rgb.parameters():
            p.requires_grad_(False)
        self.rgb_frozen = True
        self.rgb.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.rgb_frozen:
            self.rgb.eval()          # frozen BN: running stats from Stage 1 are kept
        return self

    # ------------------------------------------------------------------ forward
    def _run_rgb(self, x):
        y, feats = [], {}
        for i, m in enumerate(self.rgb):
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x)
            if i in self.tmm_layers:
                feats[i] = x
        return feats

    def forward(self, x, augment=False, profile=False, visualize=False, val=False):
        x_ir, x_rgb = x[:, :3], x[:, 3:]
        if self.rgb_frozen:
            with torch.no_grad():
                f_rgb = self._run_rgb(x_rgb)
        else:
            f_rgb = self._run_rgb(x_rgb)
        y, aux = [], []
        x = x_ir
        last_tmm = max(self.tmm_layers)
        for m in self.ir.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if m.i in self.tmm_layers:
                k = self.tmm_layers.index(m.i)
                fused, phi, w = self.tmm[k](f_rgb[m.i], x)
                aux.append((phi, w))
                y.append(fused)                     # the neck reads the fused feature through y[i] ...
                if m.i == last_tmm:
                    x = fused                       # ... and through -1 right after layer 9 (layer 10 = neck)
                # layers 4 and 6: x stays the raw IR feature, so the IR backbone (layers 5, 7) is not fed back
            else:
                y.append(x if m.i in self.ir.save else None)
        self.aux = aux                              # [(phi_P3, w_P3), (phi_P4, w_P4), (phi_P5, w_P5)]
        return x


if __name__ == "__main__":
    from utils.torch_utils import model_info
    m = MBUDet(Path(__file__).parent / "yolov5s.yaml", nc=1)
    model_info(m, img_size=320)
    m.eval()
    out = m(torch.zeros(1, 6, 320, 320))
    print("inference out", out[0].shape, [p.shape for p in out[1]])
    print("aux", [(tuple(p.shape), tuple(w.shape)) for p, w in m.aux])
