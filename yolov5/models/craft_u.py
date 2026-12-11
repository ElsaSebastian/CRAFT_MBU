"""
CRAFT-U: CRAFT on the Ultralytics YOLOv5su detector (the "new recipe" port).

IR branch  = Ultralytics DetectionModel('yolov5su.yaml'): YOLOv5s backbone + neck (same layers 0-9 as YOLOv5 v6.1:
             C3 at 4 and 6, SPPF at 9) with the anchor-free YOLOv8 Detect head (DFL). COCO weights from yolov5su.pt.
RGB branch = unchanged: YOLOv5 v6.1 YOLOv5s backbone (layers 0-9) from Stage 1, frozen.
Fusion     = the same CRAFTBlock (TA -> pixel gate -> MFF) at layers 4 / 6 / 9; fusion='none' gives the IR-only baseline.
Input x (B, 6, H, W) = [IR | RGB].
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]          # /home/elsas/craft_mbu
for p in (str(ROOT), "/home/elsas/yolonew_pkgs"):
    if p not in sys.path:
        sys.path.append(p)
from craft_modules import CRAFTBlock, SaliencyPrior  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402

from models.yolo import Model as V5Model  # noqa: E402

TMM_LAYERS = (4, 6, 9)


class CRAFTU(nn.Module):
    def __init__(self, cfg_u="yolov5su.yaml", cfg_rgb=str(Path(__file__).parent / "yolov5s.yaml"), nc=1, gate="pixel", fusion="mff",
                 tmm_layers=TMM_LAYERS, spot=False):
        super().__init__()
        self.ir = DetectionModel(cfg_u, nc=nc, verbose=False)
        self.tmm_layers = tuple(tmm_layers)
        self.fusion = fusion
        self.gate = gate
        self.rgb_frozen = False
        self.aux = None
        self.coarse_flow = None
        if fusion != "none":
            rgb = V5Model(cfg_rgb, ch=3, nc=nc)
            self.rgb = nn.ModuleList(list(rgb.model)[:max(tmm_layers) + 1])
            chs = [self._out_ch(self.ir.model[i]) for i in self.tmm_layers]
            chs_rgb = [self._out_ch(self.rgb[i]) for i in self.tmm_layers]
            assert chs == chs_rgb, (chs, chs_rgb)
            self.tmm = nn.ModuleList(CRAFTBlock(c, gate=gate, fusion="mff", spot=spot) for c in chs)
        self.spot = SaliencyPrior() if (spot and fusion != "none") else None   # SPOT-Align prior (no weights)
        self.stride = self.ir.stride
        self.names = {0: "uav"}

    @staticmethod
    def _out_ch(m):
        for name in ("cv3", "cv2"):          # C3 -> cv3, SPPF -> cv2
            if hasattr(m, name):
                return getattr(m, name).conv.out_channels
        return m.conv.out_channels

    @property
    def model(self):                         # loss / utilities look up model.model[-1] (Detect)
        return self.ir.model

    # ------------------------------------------------------------------ weights
    def load_ir_coco(self, pt="yolov5su.pt"):
        """COCO-pretrained yolov5su weights; tensors whose shape differs (the nc=80 class conv) are skipped."""
        ck = torch.load(pt, map_location="cpu")
        src = (ck.get("ema") or ck["model"]).float().state_dict()
        dst = self.ir.state_dict()
        ok = {k: v for k, v in src.items() if k in dst and v.shape == dst[k].shape}
        self.ir.load_state_dict(ok, strict=False)
        return len(ok), len(dst)

    def load_rgb_backbone(self, ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu")
        sd = (ck.get("ema") or ck["model"]).float().state_dict()
        n = len(self.rgb)
        new = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.") and int(k.split(".")[1]) < n}
        self.rgb.load_state_dict(new, strict=True)
        return len(new)

    def freeze_rgb(self):
        for p in self.rgb.parameters():
            p.requires_grad_(False)
        self.rgb_frozen = True
        self.rgb.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.rgb_frozen:
            self.rgb.eval()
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

    def forward(self, x):
        """Training: Detect's dict of raw outputs (for v8DetectionLoss). Eval: (y (B, 4+nc, N), raw)."""
        x_ir = x[:, :3]
        f_rgb = None
        if self.fusion != "none":
            if self.rgb_frozen:
                with torch.no_grad():
                    f_rgb = self._run_rgb(x[:, 3:])
            else:
                f_rgb = self._run_rgb(x[:, 3:])
        prior = self.spot(x) if getattr(self, "spot", None) is not None else None   # [(flow, c)] per level
        y, aux = [], []
        x = x_ir
        last_tmm = max(self.tmm_layers)
        for m in self.ir.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if f_rgb is not None and m.i in self.tmm_layers:
                k = self.tmm_layers.index(m.i)
                if prior is not None:
                    flow0, c = prior[k]
                    fused, phi, w = self.tmm[k](f_rgb[m.i], x, flow0.to(x.dtype), c)
                else:
                    fused, phi, w = self.tmm[k](f_rgb[m.i], x)
                aux.append((phi, w))
                y.append(fused)                 # the neck reads the fused feature ...
                if m.i == last_tmm:
                    x = fused                   # ... and through -1 right after layer 9
            else:
                y.append(x if m.i in self.ir.save else None)
        self.aux = aux
        return x
