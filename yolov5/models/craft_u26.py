"""
CRAFT-26: CRAFT on the Ultralytics YOLO26s detector (backbone-generality check, "is CRAFT's gain tied to YOLOv5s?").

IR branch  = Ultralytics DetectionModel('yolo26s.yaml'): YOLO26s backbone + neck + end-to-end (NMS-free) Detect head,
             COCO weights from yolo26s.pt.
RGB branch = YOLO26s backbone layers 0-10, taken from the RGB-only YOLO26s detector trained on MBU rgb_sa
             (runs/yolonew/yolo26s_rgb_sa_s1, the Stage-1 equivalent), frozen.
Fusion     = the SAME CRAFTBlock (TA -> pixel gate -> MFF) at the P3 / P4 / P5 backbone outputs of YOLO26:
             layer 4 (C3k2, P3/8), layer 6 (C3k2, P4/16), layer 10 (C2PSA, P5/32). The neck reads the fused features.
             (YOLOv5su used layers 4 / 6 / 9; YOLO26 adds C2PSA as layer 10, so P5 is taken after it.)
Forward is inherited unchanged from CRAFTU. fusion='none' gives the IR-only check.
"""
import torch
import torch.nn as nn

from models.craft_u import CRAFTU, CRAFTBlock, DetectionModel

TMM_LAYERS_26 = (4, 6, 10)


class CRAFTU26(CRAFTU):
    def __init__(self, cfg_u="yolo26s.yaml", nc=1, gate="pixel", fusion="mff", tmm_layers=TMM_LAYERS_26):
        nn.Module.__init__(self)
        self.ir = DetectionModel(cfg_u, nc=nc, verbose=False)
        self.tmm_layers = tuple(tmm_layers)
        self.fusion = fusion
        self.gate = gate
        self.rgb_frozen = False
        self.aux = None
        self.coarse_flow = None
        self.spot = None
        if fusion != "none":
            rgb = DetectionModel(cfg_u, nc=nc, verbose=False)          # same architecture as the IR branch
            self.rgb = nn.ModuleList(list(rgb.model)[:max(tmm_layers) + 1])
            chs = [self._out_ch(self.ir.model[i]) for i in self.tmm_layers]
            chs_rgb = [self._out_ch(self.rgb[i]) for i in self.tmm_layers]
            assert chs == chs_rgb, (chs, chs_rgb)
            self.tmm = nn.ModuleList(CRAFTBlock(c, gate=gate, fusion="mff") for c in chs)
        self.stride = self.ir.stride
        self.names = {0: "uav"}

    @staticmethod
    def _out_ch(m):
        return m.cv2.conv.out_channels if hasattr(m, "cv2") else m.conv.out_channels   # C3k2 / C2PSA -> cv2

    def load_rgb_backbone(self, ckpt_path):
        """Backbone layers 0..max(tmm) from an Ultralytics RGB-only checkpoint (keys model.<i>.*)."""
        ck = torch.load(ckpt_path, map_location="cpu")
        sd = (ck.get("ema") or ck["model"]).float().state_dict()
        n = len(self.rgb)
        new = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.") and int(k.split(".")[1]) < n}
        self.rgb.load_state_dict(new, strict=True)
        return len(new)
