"""
CRAFT: Coarse-to-fine Reliability-Aware Fusion with offseT supervision.
Built on our MBUDet re-implementation (mbudet_modules.py); every change is switchable so each experiment
differs from MBUDet in one thing only.

E1 (this file): pixel-wise reliability gate.
  MBUDet's MWC gives one scalar weight per image (B,1,1,1). The gate here gives a weight per feature pixel
  alpha(x, y) in (0, 1), so RGB can be trusted where IR is weak (e.g. thermal crossover) and ignored elsewhere.
  Supervision: inside the IR drone box (at each feature level), alpha should be 1 if the drone is also present
  in RGB (MBUDet's wlabel) and 0 if it is not. Outside the IR box, alpha is free (no loss).
"""
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from mbudet_modules import ModalFeatureFusion, ModalWeight, TargetAlignment, warp


class PixelGate(nn.Module):
    """Same layer sizes as MBUDet's MWC, but without the global average pool; sigmoid output."""

    def __init__(self, c, mid=32, extra=0):
        super().__init__()
        self.extra = extra                    # SPOT: +1 input channel = saliency match score c
        self.net = nn.Sequential(
            nn.Conv2d(2 * c + extra, mid, 1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, 1, 3, padding=1))
        nn.init.zeros_(self.net[-1].weight)   # start at alpha = 0.5 everywhere
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, f_rgb_hat, f_ir, score=None):
        x = [f_rgb_hat, f_ir]
        if getattr(self, "extra", 0):
            x.append(score.to(f_ir.dtype))
        a = torch.sigmoid(self.net(torch.cat(x, 1)))   # (B,1,h,w)
        return a * f_rgb_hat, a


class DeformAlign(nn.Module):
    """E3: TA with a modulated deformable conv instead of a single bilinear warp.
    The same TA net still predicts the supervised flow phi (2 ch, field loss unchanged). A second small head predicts
    per-kernel-point residual offsets (2x9) and a modulation mask (9). The RGB feature is sampled at 9 points around
    p + phi(p) by a depthwise 3x3 deformable conv. Initialised so that it equals the plain warp at the start
    (centre tap 1, others 0; residuals 0; mask 1)."""

    def __init__(self, c, mid=32):
        super().__init__()
        self.c = c
        self.net = TargetAlignment(c, mid).net                        # phi head, same as MBUDet TA
        self.res = nn.Sequential(nn.Conv2d(2 * c, mid, 1), nn.ReLU(inplace=True), nn.Conv2d(mid, 27, 3, padding=1))
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)
        w = torch.zeros(c, 1, 3, 3)
        w[:, 0, 1, 1] = 1.0
        self.weight = nn.Parameter(w)                                 # depthwise kernel

    def forward(self, f_rgb, f_ir, init=None):
        from torchvision.ops import deform_conv2d
        x = torch.cat([f_rgb if init is None else warp(f_rgb, init), f_ir], 1)
        phi = self.net(x) + (0 if init is None else init)
        r = self.res(x).float()
        off, m = r[:, :18], 2 * torch.sigmoid(r[:, 18:])
        B, _, h, w = phi.shape
        # torchvision layout: (dy, dx) per kernel point; phi is (dx, dy)
        base = torch.stack([phi[:, 1], phi[:, 0]], 1).float().repeat(1, 9, 1, 1)
        out = deform_conv2d(f_rgb.float(), base + off, self.weight.float(), padding=1, mask=m)
        return out.to(f_rgb.dtype), phi


class GATv2Pix(nn.Module):
    """E7: one GATv2 layer (Brody et al. 2022) on a 3-node graph [RGB, IR, hub] at EVERY feature pixel.
    e_ij = a^T LeakyReLU(W_l h_i + W_r h_j), softmax over j, message = sum_j att_ij W_r h_j; multi-head; residual.
    (CRAFT v2's layer had no nonlinearity, so its h_i term cancelled in the softmax; this is the proper GATv2.)
    The output projection starts at zero, so each layer starts as the identity."""

    def __init__(self, c, heads=4):
        super().__init__()
        self.h, self.d = heads, c // heads
        self.wl, self.wr = nn.Linear(c, c), nn.Linear(c, c)
        self.a = nn.Linear(self.d, heads, bias=False)           # its .weight (heads, d) is the attention vector
        self.out = nn.Linear(c, c)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):                                       # x (M, N, C), M = B*H*W pixels, N = 3 nodes
        M, N, C = x.shape
        l = self.wl(x).view(M, N, self.h, self.d)
        r = self.wr(x).view(M, N, self.h, self.d)
        e = (nn.functional.leaky_relu(l[:, :, None] + r[:, None, :], 0.2) * self.a.weight).sum(-1)   # (M,i,j,h)
        att = e.softmax(2)
        o = torch.einsum("mijh,mjhd->mihd", att, r).reshape(M, N, C)
        return x + self.out(o)


class HubFuse(nn.Module):
    """E7: CRAFT v2's HGAFuse (hub-and-spoke) in place of PixelGate + MFF.
    hub = conv1x1([RGB_aligned, IR]); 2 GATv2 layers over [RGB, IR, hub] per pixel;
    alpha = sigmoid(conv1x1(hub_out)) (supervised exactly like the E1 gate);
    fused = alpha * RGB_out + (1 - alpha) * IR_out + hub_out   (CRAFT v2's formula)."""

    def __init__(self, c, layers=2):
        super().__init__()
        self.hub = nn.Conv2d(2 * c, c, 1)
        self.gat = nn.ModuleList(GATv2Pix(c) for _ in range(layers))
        self.gate = nn.Conv2d(c, 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, f_rgb_hat, f_ir):
        B, C, H, W = f_ir.shape
        hub = self.hub(torch.cat([f_rgb_hat, f_ir], 1))
        x = torch.stack([f_rgb_hat, f_ir, hub], 1).permute(0, 3, 4, 1, 2).reshape(B * H * W, 3, C)
        for g in self.gat:
            x = g(x)
        x = x.view(B, H, W, 3, C).permute(0, 3, 4, 1, 2)          # (B,3,C,H,W)
        rgb_o, ir_o, hub_o = x[:, 0], x[:, 1], x[:, 2]
        a = torch.sigmoid(self.gate(hub_o))
        return a * rgb_o + (1 - a) * ir_o + hub_o, a


class CRAFTBlock(nn.Module):
    """TA -> (scalar MWC | pixel gate) -> MFF. With gate='scalar' this is exactly MBUDet's TMM."""

    def __init__(self, c, gate="pixel", align="warp", fusion="mff", spot=False):
        super().__init__()
        self.gate_type = gate
        self.align = align
        self.fusion = fusion
        self.ta = DeformAlign(c) if align == "deform" else TargetAlignment(c)
        if fusion == "hub":     # E7: the hub gate replaces both the pixel gate and MFF
            self.hub = HubFuse(c)
        else:
            self.mwc = PixelGate(c, extra=1 if spot else 0) if gate == "pixel" else ModalWeight(c)
            self.mff = ModalFeatureFusion(c)

    def forward(self, f_rgb, f_ir, init=None, score=None):
        orc = getattr(self, "oracle", None)   # oracle test: dict(flow=(mask, field)) and/or dict(gate=(mask, target))
        if orc is not None and "flow" in orc and init is None and getattr(self, "align", "warp") == "warp":
            # ORACLE ALIGNMENT: inside the drone regions the TA flow is replaced by the true (label) offset.
            # The predicted flow is still returned, so the field loss keeps training TA as usual.
            phi = self.ta.net(torch.cat([f_rgb, f_ir], 1))
            m, fld = orc["flow"]
            m, fld = m.to(phi.dtype), fld.to(phi.dtype)
            f_hat = warp(f_rgb, m * fld + (1 - m) * phi)
            f_tilde, w = self.mwc(f_hat, f_ir)
            if "gate" in orc:
                f_tilde, w = self._oracle_gate(f_hat, w, orc)
            return self.mff(f_tilde, f_ir), phi, w
        if getattr(self, "align", "warp") == "deform":
            f_hat, phi = self.ta(f_rgb, f_ir, init)
        elif init is None:
            f_hat, phi = self.ta(f_rgb, f_ir)
        else:   # E4: TA predicts a residual on top of the coarse flow from P5; one bilinear sample of the total flow
            phi = init + self.ta.net(torch.cat([warp(f_rgb, init), f_ir], 1))
            f_hat = warp(f_rgb, phi)
        if getattr(self, "fusion", "mff") == "hub":
            fused, w = self.hub(f_hat, f_ir)
            return fused, phi, w
        f_tilde, w = self.mwc(f_hat, f_ir, score) if score is not None else self.mwc(f_hat, f_ir)
        if orc is not None and "gate" in orc:
            f_tilde, w = self._oracle_gate(f_hat, w, orc)
        return self.mff(f_tilde, f_ir), phi, w

    @staticmethod
    def _oracle_gate(f_hat, w, orc):
        # ORACLE GATE: on IR-box cells alpha is the true Gate Label (1 = drone also in RGB, 0 = not); elsewhere the
        # predicted alpha. The predicted alpha is returned, so the gate loss keeps training the gate as usual.
        m, t = orc["gate"]
        m, t = m.to(w.dtype), t.to(w.dtype)
        a = m * t + (1 - m) * w
        return a * f_hat, w


class Scale(nn.Module):
    """A learnable scalar (stored as .weight so the v6.1 optimizer grouping picks it up), zero at start."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return self.weight * x


class CoarseP5(nn.Module):
    """E4: global IR->RGB cross-attention at P5 (about 10x10 = 100 tokens at 320 px).
    For every IR cell, softmax over ALL RGB cells; coarse flow = expected RGB position - IR position (P5 pixels).
    So it can reach any offset, unlike TA's 7x7 conv window (about +-24 input px at P3).
    Supervised directly with the P5 field label; the finer levels use gamma * upsampled flow as their start."""

    def __init__(self, c, d=64):
        super().__init__()
        self.q, self.k = nn.Conv2d(c, d, 1), nn.Conv2d(c, d, 1)
        self.scale = d ** -0.5

    def forward(self, f_rgb, f_ir):
        B, _, h, w = f_ir.shape
        q = self.q(f_ir).flatten(2).transpose(1, 2).float()                 # (B, hw, d)
        k = self.k(f_rgb).flatten(2).float()                                # (B, d, hw)
        att = torch.softmax(q @ k * self.scale, -1)                         # (B, hw_ir, hw_rgb)
        ys, xs = torch.meshgrid(torch.arange(h, device=f_ir.device), torch.arange(w, device=f_ir.device),
                                indexing="ij")
        pos = torch.stack([xs.flatten(), ys.flatten()], -1).float()         # (hw, 2) as (x, y)
        flow = att @ pos - pos                                              # (B, hw, 2)
        return flow.transpose(1, 2).reshape(B, 2, h, w).to(f_ir.dtype)


class SaliencyPrior(nn.Module):
    """SPOT-Align: SPM + SCM. No learned weights.
    SPM: grey image -> |G(s1) * I - G(s2) * I| / max (centre-surround saliency, sign-free), sigmas scaled to the input
         size (s1 = 1, s2 = 6 px at 640 wide, as in check_saliency_align.py).
    SCM: both maps avg-pooled to stride 4; dense local NCC of a k x k IR template against RGB windows shifted by
         d in [-D, D]^2 cells; soft-argmax gives the offset prior ds (input px, RGB = IR + ds); c = max NCC.
    Returns per level (stride s): flow prior in feature cells (B,2,h,w) and score c (B,1,h,w).
    conf: the prior is scaled by sigmoid((c - c0) / 0.05), so low-match places (no blob / absent in RGB) get ~0."""

    def __init__(self, k=11, D=12, tau=0.05, c0=0.5, ref_w=640):   # k, tau chosen on MBU val (check_scm_dense.py)
        super().__init__()
        self.k, self.D, self.tau, self.c0, self.ref_w = k, D, tau, c0, ref_w

    @staticmethod
    def _blur(x, sigma):
        r = max(1, int(math.ceil(3 * sigma)))
        t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
        g = torch.exp(-t ** 2 / (2 * sigma ** 2))
        g = g / g.sum()
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
        return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), g.view(1, 1, -1, 1))

    def saliency(self, img):
        g = img.mean(1, keepdim=True)
        sc = img.shape[-1] / self.ref_w
        d = (self._blur(g, 1.0 * sc) - self._blur(g, 6.0 * sc)).abs()
        return d / (d.amax((2, 3), keepdim=True) + 1e-6)

    def _scm(self, si, sr):
        """si, sr: (b,1,h,w) stride-4 saliency maps -> ds (b,2,h,w) input px (raw soft-argmax), c (b,1,h,w)."""
        b, _, h, w = si.shape
        k, D = self.k, self.D
        box = lambda z: F.avg_pool2d(z, k, 1, k // 2, count_include_pad=False)  # noqa: E731
        mt, mr = box(si), box(sr)
        vt, vr = (box(si * si) - mt * mt).clamp(min=0), (box(sr * sr) - mr * mr).clamp(min=0)
        n = 2 * D + 1
        unf = lambda z: F.unfold(F.pad(z, (D, D, D, D)), n).view(b, n * n, h, w)  # noqa: E731
        ncc = box((si * unf(sr)).view(b * n * n, 1, h, w)).view(b, n * n, h, w)  # cross term at p + d
        ncc = ncc - mt * unf(mr)
        den = vt * unf(vr)
        ncc = torch.where(den > 1e-8, ncc / torch.sqrt(den + 1e-8), torch.zeros_like(ncc)).clamp_(-1, 1)
        del den
        dy, dx = torch.meshgrid(torch.arange(-D, D + 1, device=si.device), torch.arange(-D, D + 1, device=si.device),
                                indexing="ij")
        dd = torch.stack([dx.flatten(), dy.flatten()], 0).float() * 4  # (2, n*n) input px, d row-major (dy, dx)
        c = ncc.amax(1, keepdim=True)
        p = torch.softmax(ncc / self.tau, 1)
        return torch.einsum("bdhw,cd->bchw", p, dd), c

    @torch.no_grad()
    def forward(self, x, strides=(8, 16, 32), chunk=2):
        with torch.cuda.amp.autocast(enabled=False):
            x = x.float()
            si = F.avg_pool2d(self.saliency(x[:, :3]), 4)
            sr = F.avg_pool2d(self.saliency(x[:, 3:6]), 4)
            outs = [self._scm(si[i:i + chunk], sr[i:i + chunk]) for i in range(0, x.shape[0], chunk)]
            ds, c = torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])
            ds = ds * torch.sigmoid((c - self.c0) / 0.05)
            self.last = (ds, c)
            out = []
            for s in strides:
                f = s // 4
                out.append((F.avg_pool2d(ds, f) / s, F.max_pool2d(c, f)))
            return out


@torch.no_grad()
def ir_jitter(imgs, t_ir, p_global=0.5, p_box=0.3, inner_frac=1.0, soft=False):
    """E6: thermal-crossover style augmentation on the IR half of the batch (in place; imgs in [0,1], (B,6,H,W)).
    global (prob p_global per image): contrast pulled towards the image mean by c ~ U(0.4, 1), plus Gaussian noise
        sigma ~ U(0, 0.04). (Brightness is already covered by the loader's HSV-V jitter.)
    box (prob p_box per IR drone): the drone pixels are blended towards the mean of a ring around the box by
        k ~ U(0.3, 0.8), i.e. the drone gets nearly the same temperature as its background, as in TC-HARD.
    inner < 1 (E6c): only the central `inner` fraction of the box (per side) is blended, so the drone's outline and
        the box edges stay sharp for box regression; the ring mean is still taken around the full box.
    soft (E6e): instead of a hard rectangle, the blend weight is k * a Gaussian centred on the box (sigma = box
        size / 3 per axis), applied over the box plus its ring, so there is no rectangular edge artefact.
    The RGB half and all labels are untouched."""
    B, _, H, W = imgs.shape
    ir = imgs[:, :3]
    for b, _, xc, yc, w, h in t_ir.tolist():
        if random.random() >= p_box:
            continue
        b = int(b)
        x0, x1 = int(max(0, (xc - w / 2) * W)), int(min(W, (xc + w / 2) * W + 1))
        y0, y1 = int(max(0, (yc - h / 2) * H)), int(min(H, (yc + h / 2) * H + 1))
        if x1 - x0 < 1 or y1 - y0 < 1:
            continue
        pw, ph = max(2, (x1 - x0) // 2), max(2, (y1 - y0) // 2)
        X0, X1, Y0, Y1 = max(0, x0 - pw), min(W, x1 + pw), max(0, y0 - ph), min(H, y1 + ph)
        outer = ir[b, :, Y0:Y1, X0:X1]
        inner = ir[b, :, y0:y1, x0:x1]
        n_ring = outer[0].numel() - inner[0].numel()
        if n_ring <= 0:
            continue
        ring_mean = (outer.sum((1, 2)) - inner.sum((1, 2))) / n_ring                 # (3,)
        k = random.uniform(0.3, 0.8)
        if soft:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            sx, sy = max(0.5, (x1 - x0) / 3), max(0.5, (y1 - y0) / 3)
            gx = torch.arange(X0, X1, device=imgs.device, dtype=imgs.dtype) + 0.5 - cx
            gy = torch.arange(Y0, Y1, device=imgs.device, dtype=imgs.dtype) + 0.5 - cy
            wmap = k * torch.exp(-0.5 * ((gy[:, None] / sy) ** 2 + (gx[None] / sx) ** 2))   # (Y1-Y0, X1-X0)
            ir[b, :, Y0:Y1, X0:X1] = outer * (1 - wmap) + ring_mean.view(3, 1, 1) * wmap
            continue
        if inner_frac < 1.0:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            hw, hh = max(0.5, (x1 - x0) * inner_frac / 2), max(0.5, (y1 - y0) * inner_frac / 2)
            x0, x1 = int(round(cx - hw)), max(int(round(cx - hw)) + 1, int(round(cx + hw)))
            y0, y1 = int(round(cy - hh)), max(int(round(cy - hh)) + 1, int(round(cy + hh)))
            inner = ir[b, :, y0:y1, x0:x1]
        ir[b, :, y0:y1, x0:x1] = inner * (1 - k) + ring_mean.view(3, 1, 1) * k
    sel = torch.rand(B, device=imgs.device) < p_global
    if sel.any():
        x = ir[sel]
        c = torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(0.4, 1.0)
        mu = x.mean((1, 2, 3), keepdim=True)
        sig = torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(0, 0.04)
        noise = torch.randn_like(x[:, :1]) * sig                                       # same noise on the 3 grey ch
        ir[sel] = ((x - mu) * c + mu + noise).clamp(0, 1)
    imgs[:, :3] = ir
    return imgs


def gate_loss(alpha, ir_mask, wlabel):
    """alpha: (B,1,h,w); ir_mask: (B,1,h,w) 1 inside IR drone boxes; wlabel: (B,) 0/1 per image, or
    (B,1,h,w) per pixel (E5: per IR box, 1 if that drone is also found in RGB).
    Mean squared error between alpha and wlabel over the IR-box pixels (same form as MBUDet's Eq. 17)."""
    target = wlabel.to(alpha.dtype) if wlabel.dim() == 4 else wlabel.view(-1, 1, 1, 1).to(alpha.dtype).expand_as(alpha)
    return (((alpha - target) ** 2) * ir_mask).sum() / ir_mask.sum().clamp(min=1.0)


if __name__ == "__main__":   # smoke test
    blk = CRAFTBlock(128, gate="pixel")
    f_rgb, f_ir = torch.randn(2, 128, 40, 40), torch.randn(2, 128, 40, 40)
    fused, phi, a = blk(f_rgb, f_ir)
    m = torch.zeros(2, 1, 40, 40); m[:, :, 10:14, 10:14] = 1
    print(fused.shape, phi.shape, a.shape, float(a.mean()), float(gate_loss(a, m, torch.tensor([1., 0.]))))
