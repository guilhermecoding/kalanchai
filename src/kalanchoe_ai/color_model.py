"""Color-Aware Hybrid CNN (MobileNetV3-Small + Differentiable CIELAB/HSV Color Branch).

Explicitly fuses pretrained ImageNet deep visual features (576-D) with illumination-robust
CIELAB (L*, a*, b*, Chroma C*) and HSV floral color descriptors (32-D) to resolve the
Stage-1 failure modes between white, pale/vivid pink-magenta, red, orange, and yellow flowers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class FloralColorDescriptor(nn.Module):
    """Differentiable 32-D CIELAB + HSV descriptor computed on non-background floral pixels."""

    def __init__(
        self,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Un-normalize back to sRGB [0, 1]
        rgb = (x.float() * self.std + self.mean).clamp(0.0, 1.0)
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]

        # Foreground mask: exclude neutral ImageNet-mean masked background pixels (|x| ~ 0)
        fg_mask = (x.float().abs().mean(dim=1) > 0.14).float()
        fg_sum = fg_mask.sum(dim=(1, 2)).clamp(min=1.0)

        # Exact sRGB -> Linear RGB -> CIE XYZ (D65) -> CIELAB
        lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).clamp(min=1e-6) ** 2.4)
        lr, lg, lb = lin[:, 0], lin[:, 1], lin[:, 2]
        X = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047
        Y = (0.2126729 * lr + 0.7151522 * lg + 0.0721750 * lb) / 1.00000
        Z = (0.0193339 * lr + 0.1191920 * lg + 0.9503041 * lb) / 1.08883

        def _lab_f(t: torch.Tensor) -> torch.Tensor:
            return torch.where(t > 0.008856, t.clamp(min=1e-6) ** (1.0 / 3.0), 7.787 * t + 16.0 / 116.0)

        fx, fy, fz = _lab_f(X), _lab_f(Y), _lab_f(Z)
        L = 116.0 * fy - 16.0          # [0, 100]
        a = 500.0 * (fx - fy)          # Green (-) <-> Magenta/Red (+)
        b_ch = 200.0 * (fy - fz)       # Blue (-)  <-> Yellow (+)
        C = torch.sqrt(a * a + b_ch * b_ch + 1e-6)

        # HSV saturation and value
        cmax = torch.maximum(torch.maximum(r, g), b)
        cmin = torch.minimum(torch.minimum(r, g), b)
        sat = (cmax - cmin) / cmax.clamp(min=1e-5)
        val = cmax

        # Non-foliage floral pixel weight (exclude green leaves: a < -8 and b > 6)
        green_mask = ((a <= -8.0) & (b_ch >= 6.0)).float() * fg_mask
        petal_mask = fg_mask * (1.0 - green_mask)
        petal_sum = petal_mask.sum(dim=(1, 2)).clamp(min=1.0)

        def _wmean(t: torch.Tensor, m: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
            return (t * m).sum(dim=(1, 2)) / denom

        def _wstd(t: torch.Tensor, m: torch.Tensor, denom: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
            diff = (t - mu.view(-1, 1, 1)) ** 2
            return torch.sqrt(((diff * m).sum(dim=(1, 2)) / denom).clamp(min=1e-6))

        # 1. Global floral CIELAB + HSV statistics (12 features)
        L_mu = _wmean(L / 100.0, petal_mask, petal_sum)
        a_mu = _wmean(a / 100.0, petal_mask, petal_sum)
        b_mu = _wmean(b_ch / 100.0, petal_mask, petal_sum)
        C_mu = _wmean(C / 100.0, petal_mask, petal_sum)
        L_sd = _wstd(L / 100.0, petal_mask, petal_sum, L_mu)
        a_sd = _wstd(a / 100.0, petal_mask, petal_sum, a_mu)
        b_sd = _wstd(b_ch / 100.0, petal_mask, petal_sum, b_mu)
        C_sd = _wstd(C / 100.0, petal_mask, petal_sum, C_mu)
        S_mu = _wmean(sat, petal_mask, petal_sum)
        V_mu = _wmean(val, petal_mask, petal_sum)
        S_sd = _wstd(sat, petal_mask, petal_sum, S_mu)
        V_sd = _wstd(val, petal_mask, petal_sum, V_mu)

        # 2. CIELAB floral sector fractions (8 features) — crisp separation of white vs pink vs red vs orange vs yellow
        m_pure_white = ((L >= 62.0) & (C <= 13.5) & (a.abs() <= 7.0)).float() * petal_mask
        m_warm_white = ((L >= 60.0) & (C <= 18.0) & (a >= -5.0) & (a <= 6.5) & (b_ch <= 16.0)).float() * petal_mask
        m_pastel_pink = ((a >= 8.5) & (a < 28.0) & (b_ch <= 15.0) & (L >= 45.0)).float() * petal_mask
        m_vivid_pink = ((a >= 24.0) & (b_ch <= 18.0)).float() * petal_mask
        m_red = ((a >= 26.0) & (b_ch > 18.0) & (a >= b_ch * 0.78)).float() * petal_mask
        m_orange = ((a >= 10.0) & (b_ch >= 26.0) & (b_ch > a * 0.90)).float() * petal_mask
        m_yellow = ((a < 14.0) & (b_ch >= 26.0) & (L >= 48.0)).float() * petal_mask

        f_pure_white = m_pure_white.sum(dim=(1, 2)) / petal_sum
        f_warm_white = m_warm_white.sum(dim=(1, 2)) / petal_sum
        f_pastel_pink = m_pastel_pink.sum(dim=(1, 2)) / petal_sum
        f_vivid_pink = m_vivid_pink.sum(dim=(1, 2)) / petal_sum
        f_red = m_red.sum(dim=(1, 2)) / petal_sum
        f_orange = m_orange.sum(dim=(1, 2)) / petal_sum
        f_yellow = m_yellow.sum(dim=(1, 2)) / petal_sum
        f_green = green_mask.sum(dim=(1, 2)) / fg_sum

        # 3. Diagnostic discriminative ratios & sector intensities (12 features)
        f_any_pink = ((m_pastel_pink + m_vivid_pink).clamp(max=1.0)).sum(dim=(1, 2)) / petal_sum
        f_any_white = ((m_pure_white + m_warm_white).clamp(max=1.0)).sum(dim=(1, 2)) / petal_sum
        magenta_vs_red = _wmean(a / (b_ch.abs() + 8.0), petal_mask, petal_sum).clamp(-4.0, 4.0) / 4.0
        white_vs_chroma = _wmean(L / (C + 8.0), petal_mask, petal_sum).clamp(0.0, 10.0) / 10.0
        pink_a_strength = _wmean(a.clamp(min=0.0) / 80.0, (m_pastel_pink + m_vivid_pink).clamp(max=1.0), petal_sum)
        pink_cool_b = _wmean((-b_ch).clamp(min=-20.0, max=60.0) / 60.0, (m_pastel_pink + m_vivid_pink).clamp(max=1.0), petal_sum)
        red_strength = _wmean(a.clamp(min=0.0) / 80.0, m_red, petal_sum)
        orange_strength = _wmean(b_ch.clamp(min=0.0) / 80.0, m_orange, petal_sum)
        yellow_strength = _wmean(b_ch.clamp(min=0.0) / 80.0, m_yellow, petal_sum)
        white_L_strength = _wmean(L / 100.0, (m_pure_white + m_warm_white).clamp(max=1.0), petal_sum)
        high_L_low_S = ((val >= 0.72) & (sat <= 0.18)).float() * petal_mask
        f_high_L_low_S = high_L_low_S.sum(dim=(1, 2)) / petal_sum
        fg_coverage = fg_sum / float(rgb.shape[2] * rgb.shape[3])

        feats = torch.stack(
            [
                L_mu, a_mu, b_mu, C_mu,
                L_sd, a_sd, b_sd, C_sd,
                S_mu, V_mu, S_sd, V_sd,
                f_pure_white, f_warm_white, f_pastel_pink, f_vivid_pink,
                f_red, f_orange, f_yellow, f_green,
                f_any_pink, f_any_white, magenta_vs_red, white_vs_chroma,
                pink_a_strength, pink_cool_b, red_strength, orange_strength,
                yellow_strength, white_L_strength, f_high_L_low_S, fg_coverage,
            ],
            dim=1,
        )
        return feats


class ColorAwareMobileNetV3(nn.Module):
    """Hybrid MobileNetV3-Small + CIELAB/HSV color fusion network for Kalanchoe classification."""

    def __init__(
        self,
        num_classes: int = 5,
        pretrained: bool = True,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.color_desc = FloralColorDescriptor()

        self.visual_proj = nn.Sequential(
            nn.Linear(576, 192),
            nn.LayerNorm(192),
            nn.Hardswish(),
        )
        self.color_proj = nn.Sequential(
            nn.Linear(32, 64),
            nn.LayerNorm(64),
            nn.Hardswish(),
        )
        self.head = nn.Sequential(
            nn.Dropout(p=float(dropout)),
            nn.Linear(256, num_classes),
        )

    def extract_visual_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return 576-D L2-normalized CNN visual embedding for OOD domain checks."""
        feats = self.features(x)
        pooled = torch.flatten(self.avgpool(feats), 1)
        return F.normalize(pooled.float(), p=2, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        visual_raw = torch.flatten(self.avgpool(self.features(x)), 1)
        color_raw = self.color_desc(x)
        fused = torch.cat([self.visual_proj(visual_raw), self.color_proj(color_raw)], dim=1)
        return self.head(fused)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.features.parameters():
            p.requires_grad = bool(trainable)

    def parameter_groups(self, lr_backbone: float, lr_head: float, weight_decay: float) -> list[dict]:
        backbone_ids = {id(p) for p in self.features.parameters()}
        buckets = {(False, True): [], (False, False): [], (True, True): [], (True, False): []}
        for p in self.parameters():
            is_head = id(p) not in backbone_ids
            decay = p.ndim > 1
            buckets[(is_head, decay)].append(p)
        groups = []
        for (is_head, decay), params in buckets.items():
            if not params:
                continue
            groups.append(
                {
                    "name": f"{'head' if is_head else 'backbone'}_{'decay' if decay else 'no_decay'}",
                    "params": params,
                    "lr": float(lr_head if is_head else lr_backbone),
                    "weight_decay": float(weight_decay if decay else 0.0),
                }
            )
        return groups
