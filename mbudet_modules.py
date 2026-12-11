"""
MBUDet core modules: an unofficial re-implementation from the paper text.
Ye et al., Information Fusion 127 (2026) 103756.

Contents
  - Target offset label generation (Gaussian heatmap -> template matching -> mask expansion)
  - TA (offset network + warp), MWC (modal weight), MFF (spatial-attention fusion)
  - TMM wrapper and the two auxiliary losses

Integrate into YOLOv5 v6.1: run two YOLOv5s backbones (RGB, IR), apply a TMM at the
outputs of backbone layers 4/6/9 (C = 128/256/512 for "s"), and feed f_fusion to the neck
instead of the IR feature. Items marked ASSUMPTION are not specified by the paper.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# 1. Target offset label generation  (Sec. 3.3.1, Eq. 3-11)
# --------------------------------------------------------------------------------------
def gaussian_heatmap(boxes_xywh, H, W, device="cpu", separable=False):
    """boxes_xywh: (N,4) tensor in pixels (xc, yc, w, h) at network-input resolution.
    Returns an (H, W) heatmap in [0, 1], nonzero only inside each box (Eq. 3)."""
    hm = torch.zeros(H, W, device=device)
    if boxes_xywh is None or len(boxes_xywh) == 0:
        return hm
    ys = torch.arange(H, device=device, dtype=torch.float32).view(H, 1)
    xs = torch.arange(W, device=device, dtype=torch.float32).view(1, W)
    for xc, yc, bw, bh in boxes_xywh.tolist():
        sx, sy = max(bw / 6.0, 1e-3), max(bh / 6.0, 1e-3)          # Eq. 4
        dx2, dy2 = (xs - xc) ** 2, (ys - yc) ** 2
        if separable:   # CenterNet-style alternative
            g = torch.exp(-(dx2 / (2 * sx ** 2) + dy2 / (2 * sy ** 2)))
        else:           # literal Eq. 3: exp(-((x-xc)^2+(y-yc)^2) / (2sx^2+2sy^2))
            g = torch.exp(-(dx2 + dy2) / (2 * sx ** 2 + 2 * sy ** 2))
        inside = ((xs - xc).abs() <= bw / 2) & ((ys - yc).abs() <= bh / 2)
        hm = torch.maximum(hm, g * inside)
    return hm


def shift_map(x, dx, dy):
    """out(y, x) = in(y + dy, x + dx), zero fill. Works on (..., H, W) tensors with integer shifts."""
    H, W = x.shape[-2:]
    out = torch.zeros_like(x)
    ys0, ys1 = max(0, -dy), min(H, H - dy)
    xs0, xs1 = max(0, -dx), min(W, W - dx)
    if ys1 > ys0 and xs1 > xs0:
        out[..., ys0:ys1, xs0:xs1] = x[..., ys0 + dy:ys1 + dy, xs0 + dx:xs1 + dx]
    return out


@torch.no_grad()
def target_offset_label(boxes_ir, boxes_rgb, H, W, dilate_k=5, device="cpu"):
    """Per image (after mosaic). Returns:
        offset (dx, dy) ints, pixels, meaning RGB position = IR position + offset
        mask   (1, H, W) M_e
        field  (2, H, W) Field Label = offset * M_e
        wlabel scalar 0/1 (modal weight label, Sec. 3.4.1)
    dilate_k: ASSUMPTION (the kernel size is not given in the paper)."""
    y_ir = gaussian_heatmap(boxes_ir, H, W, device)
    y_rgb = gaussian_heatmap(boxes_rgb, H, W, device)
    ph, pw = H // 4, W // 4                                           # Eq. 6
    M = F.pad(y_rgb[None, None], (pw, pw, ph, ph))                    # Eq. 5, 1.5H x 1.5W
    R = F.conv2d(M, y_ir[None, None])[0, 0]                           # Eq. 7, ~0.5H x 0.5W
    if R.max() <= 0:   # target missing in one or both modalities
        return (0, 0), torch.zeros(1, H, W, device=device), torch.zeros(2, H, W, device=device), 0.0
    idx = int(R.argmax())
    i, j = divmod(idx, R.shape[1])                                    # Eq. 8
    dy, dx = i - ph, j - pw
    i_off = shift_map(y_rgb, dx, dy)                                  # Eq. 9 (RGB target moved onto IR)
    m = ((i_off * y_ir) > 0).float()[None, None]
    m = F.max_pool2d(m, dilate_k, stride=1, padding=dilate_k // 2)[0]  # Eq. 10, dilation
    field = torch.tensor([dx, dy], device=device, dtype=torch.float32).view(2, 1, 1) * m  # Eq. 11
    return (dx, dy), m, field, float(m.sum() > 0)


def labels_for_level(mask, offset, stride):
    """ASSUMPTION: map the full-res label to a feature level of the given stride (offset in feature pixels).
    mask: (B,1,H,W); offset: (B,2) pixels. Returns mask_s (B,1,h,w), field_s (B,2,h,w)."""
    m = F.max_pool2d(mask, stride, stride)
    return m, (offset.float() / stride).view(-1, 2, 1, 1) * m


# --------------------------------------------------------------------------------------
# 2. Warp (bilinear) with a per-pixel field
# --------------------------------------------------------------------------------------
def warp(feat, flow):
    """feat (B,C,H,W), flow (B,2,H,W) = (dx, dy) in pixels; out(p) = feat(p + flow(p))."""
    B, _, H, W = feat.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=feat.device), torch.arange(W, device=feat.device), indexing="ij")
    gx = (xs[None].float() + flow[:, 0]) / max(W - 1, 1) * 2 - 1
    gy = (ys[None].float() + flow[:, 1]) / max(H - 1, 1) * 2 - 1
    grid = torch.stack((gx, gy), dim=-1).to(feat.dtype)   # HPC edit: FP16 validation needs matching dtypes
    return F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


# --------------------------------------------------------------------------------------
# 3. Modules
# --------------------------------------------------------------------------------------
class TargetAlignment(nn.Module):           # Eq. 12-13
    def __init__(self, c, mid=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2 * c, mid, 1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, 2, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)  # ASSUMPTION: start from an identity warp
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f_rgb, f_ir):
        phi = self.net(torch.cat([f_rgb, f_ir], 1))
        return warp(f_rgb, phi), phi


class ModalWeight(nn.Module):               # Eq. 15-16
    def __init__(self, c, mid=32, use_sigmoid=False):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2 * c, mid, 1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid, 1, 1))
        self.use_sigmoid = use_sigmoid       # the paper has no sigmoid

    def forward(self, f_rgb_hat, f_ir):
        w = self.net(torch.cat([f_rgb_hat, f_ir], 1))        # (B,1,1,1)
        if self.use_sigmoid:
            w = w.sigmoid()
        return w * f_rgb_hat, w


class ModalFeatureFusion(nn.Module):        # Eq. 18-19
    def __init__(self, c, k=7):              # ASSUMPTION: k=7 (CBAM)
        super().__init__()
        self.att = nn.Conv2d(4, 1, k, padding=k // 2)
        self.out = nn.Conv2d(2 * c, c, 1)

    @staticmethod
    def _mm(x):
        return torch.cat([x.max(1, keepdim=True)[0], x.mean(1, keepdim=True)], 1)

    def forward(self, f_rgb_tilde, f_ir):
        a = torch.sigmoid(self.att(torch.cat([self._mm(f_rgb_tilde), self._mm(f_ir)], 1)))
        return self.out(torch.cat([a * f_ir, f_rgb_tilde], 1))


class TMM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ta, self.mwc, self.mff = TargetAlignment(c), ModalWeight(c), ModalFeatureFusion(c)

    def forward(self, f_rgb, f_ir):
        f_hat, phi = self.ta(f_rgb, f_ir)
        f_tilde, w = self.mwc(f_hat, f_ir)
        return self.mff(f_tilde, f_ir), phi, w


# --------------------------------------------------------------------------------------
# 4. Losses  (Eq. 14, 17, 20)
# --------------------------------------------------------------------------------------
def field_loss(phi, field_label, mask):
    """phi, field_label: (B,2,h,w); mask: (B,1,h,w)."""
    return ((field_label - phi * mask) ** 2).sum() / mask.sum().clamp(min=1.0)


def weight_loss(w, wlabel):
    """w: (B,1,1,1); wlabel: (B,) in {0,1}."""
    return ((wlabel.view(-1) - w.view(-1)) ** 2).mean()


# total = L_yolo(IR labels) + lam_field * sum_levels field_loss + lam_weight * sum_levels weight_loss
# Paper default: lam = 1/1; best (Table 4): lam_field = 0.1, lam_weight = 1.


if __name__ == "__main__":   # smoke test
    H = W = 320
    ir = torch.tensor([[100., 80., 20., 12.]])
    rgb = torch.tensor([[112., 95., 22., 14.]])     # same target shifted by about (+12, +15)
    off, m, field, wl = target_offset_label(ir, rgb, H, W)
    print("offset", off, "mask px", int(m.sum()), "wlabel", wl)
    tmm = TMM(128)
    f_rgb, f_ir = torch.randn(2, 128, 40, 40), torch.randn(2, 128, 40, 40)
    fused, phi, w = tmm(f_rgb, f_ir)
    ms, fs = labels_for_level(m[None].repeat(2, 1, 1, 1), torch.tensor([off, off]), 8)
    print(fused.shape, phi.shape, w.shape, float(field_loss(phi, fs, ms)),
          float(weight_loss(w, torch.tensor([wl, wl]))))
