# -*- coding: utf-8 -*-
"""E2 deep 1D baselines (design.md §3.1): FCN, ResNet1D, InceptionTime,
PatchTST, TimesNet, plus image-based ViT on the rendered curve (mimics human
reading). All models return (logits, embedding) and are trained per furnace."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import A_MATRIX, CLASS_TO_FACTORS, CLASS_TO_IDX, N_CLASSES, N_OSC, N_TREND


class TempEncoding(nn.Module):
    """Sinusoidal positional encoding over the sequence axis."""

    def __init__(self, dim, n_points=961):
        super().__init__()
        pos = torch.arange(n_points).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe = torch.zeros(1, n_points, dim)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div[: dim // 2])
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, : x.shape[1]]


def conv_bn(cin, cout, k, stride=1):
    return nn.Sequential(nn.Conv1d(cin, cout, k, stride, k // 2, bias=False),
                         nn.BatchNorm1d(cout))


# ------------------------------------------------------------------ FCN
class FCN(nn.Module):
    def __init__(self, in_ch=3, ch=(128, 256, 128), n_cls=N_CLASSES):
        super().__init__()
        layers, c = [], in_ch
        for h in ch:
            layers += [conv_bn(c, h, 8), nn.ReLU()]
            c = h
        self.net = nn.Sequential(*layers)
        self.head = nn.Linear(c, n_cls)

    def forward(self, x):
        z = self.net(x.transpose(1, 2))
        return self.head(z.mean(-1)), z.mean(-1)


# ------------------------------------------------------------------ ResNet1D
class _ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = conv_bn(c, c, 5); self.c2 = conv_bn(c, c, 5)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(x + self.c2(self.act(self.c1(x))))


class ResNet1D(nn.Module):
    def __init__(self, in_ch=3, widths=(64, 128, 128), n_cls=N_CLASSES):
        super().__init__()
        blocks, c = [], in_ch
        for w in widths:
            blocks += [conv_bn(c, w, 7, 2), _ResBlock(w)]
            c = w
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(c, n_cls)

    def forward(self, x):
        z = self.net(x.transpose(1, 2))
        return self.head(z.mean(-1)), z.mean(-1)


# ------------------------------------------------------------------ InceptionTime
class _InceptionModule(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.branches = nn.ModuleList([conv_bn(cin, cout, k) for k in (5, 11, 23)])
        self.pool = nn.Sequential(nn.AvgPool1d(3, 1, 1), conv_bn(cin, cout, 1))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(torch.cat([b(x) for b in self.branches] + [self.pool(x)], 1))


class InceptionTime(nn.Module):
    def __init__(self, in_ch=3, depth=3, ch=32, n_cls=N_CLASSES):
        super().__init__()
        self.net = nn.Sequential(*[_InceptionModule(in_ch if i == 0 else 4 * ch, ch)
                                   for i in range(depth)])
        self.head = nn.Linear(4 * ch, n_cls)

    def forward(self, x):
        z = self.net(x.transpose(1, 2))
        return self.head(z.mean(-1)), z.mean(-1)


# ------------------------------------------------------------------ PatchTST
class PatchTST(nn.Module):
    def __init__(self, in_ch=3, patch=16, stride=8, d=128, heads=8, layers=3,
                 n_cls=N_CLASSES, n_points=961):
        super().__init__()
        self.patch, self.stride = patch, stride
        n_tok = n_points // stride + 1
        self.embed = nn.Linear(patch * in_ch, d)
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True,
                                         norm_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, n_cls)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):                    # (B, L, C)
        L = x.shape[1]
        pad = (self.stride - (L - self.patch) % self.stride) % self.stride
        xp = F.pad(x.transpose(1, 2), (0, pad)).unfold(2, self.patch, self.stride)
        p = xp.permute(0, 2, 1, 3).flatten(2)          # (B, nTok, C*patch)
        z = self.enc(self.embed(p) + self.pos[:, : p.shape[1]])
        return self.head(z.mean(1)), z.mean(1)


# ------------------------------------------------------------------ TimesNet (simplified)
class _TimesBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(c), nn.GELU(),
                                  nn.Conv2d(c, c, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(c), nn.GELU())

    def forward(self, x):                    # (B, C, L)
        B, C, L = x.shape
        spec = torch.fft.rfft(x, dim=2)
        top = spec.abs().mean((0, 1)).argsort(descending=True)[:1]
        period = max(int(L / max(float(top.item()), 1.0)), 2)
        pad = (period - L % period) % period
        xp = torch.cat([x, x[:, :, -pad:]], -1) if pad else x
        xp = xp.reshape(B, C, -1, period).permute(0, 1, 3, 2)
        z = self.conv(xp)
        z = z.permute(0, 1, 3, 2).reshape(B, C, -1)[:, :, :L]
        return x + z


class TimesNet(nn.Module):
    def __init__(self, in_ch=3, c=64, blocks=2, n_cls=N_CLASSES):
        super().__init__()
        self.inp = nn.Conv1d(in_ch, c, 3, 1, 1)
        self.blocks = nn.Sequential(*[_TimesBlock(c) for _ in range(blocks)])
        self.head = nn.Linear(c, n_cls)

    def forward(self, x):
        z = self.blocks(self.inp(x.transpose(1, 2)))
        return self.head(z.mean(-1)), z.mean(-1)


# ------------------------------------------------------------------ ViT on rendered curve image
def render_curve_image(X, size=224, bounds=None):
    """Render the displacement channel to (B, 1, size, size), like a plotted
    curve read by a human. Pure numpy."""
    d = X[:, :, 0]
    if bounds is None:
        lo, hi = np.percentile(d, 1), np.percentile(d, 99)
    else:
        lo, hi = bounds
    rng = hi - lo + 1e-8
    img = np.zeros((len(d), size, size), dtype=np.float32)
    xs = np.clip((np.arange(d.shape[1]) / (d.shape[1] - 1) * (size - 1)).astype(int),
                 0, size - 1)
    for b in range(len(d)):
        ys = np.clip(((1 - (d[b] - lo) / rng) * (size - 1)).astype(int), 0, size - 1)
        img[b, ys, xs] = 1.0
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            y2 = np.clip(ys + dy, 0, size - 1); x2 = np.clip(xs + dx, 0, size - 1)
            img[b, y2, x2] = np.maximum(img[b, y2, x2], 0.7)
    return img[:, None]


class ViTImage(nn.Module):
    """Minimal ViT on 224x224 rendered curve images (patch 16)."""

    def __init__(self, img=224, patch=16, d=192, heads=6, layers=6, n_cls=N_CLASSES):
        super().__init__()
        n_patches = (img // patch) ** 2
        self.embed = nn.Conv2d(1, d, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.zeros(1, n_patches + 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True,
                                         norm_first=True, dropout=0.1)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, n_cls)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):                    # (B, 1, H, W)
        p = self.embed(x).flatten(2).transpose(1, 2)
        z = self.enc(torch.cat([self.cls.expand(len(x), -1, -1), p], 1) + self.pos)
        return self.head(z[:, 0]), z[:, 0]


class STODNet(nn.Module):
    """Standard-guided trend–oscillation network for the primary T1 task."""

    def __init__(self, in_ch=3, d_model=128, n_cls=N_CLASSES):
        super().__init__()
        self.lowpass_logits = nn.Parameter(torch.zeros(1, 1, 61))
        self.trend_convs = nn.ModuleList([
            conv_bn(1, 64, 45),
            conv_bn(1, 64, 135),
        ])
        self.trend_proj = nn.Linear(128, d_model)
        self.trend_pos = TempEncoding(d_model, 16)
        trend_encoder = nn.TransformerEncoderLayer(
            d_model, 4, 4 * d_model, batch_first=True, norm_first=True, dropout=0.1)
        self.trend_encoder = nn.TransformerEncoder(trend_encoder, 2)

        self.osc_convs = nn.ModuleList([
            conv_bn(3, 32, 5),
            conv_bn(3, 32, 15),
            conv_bn(3, 32, 45),
        ])
        self.osc_proj = nn.Linear(96, d_model)
        self.spectral_proj = nn.Sequential(nn.Linear(4, d_model), nn.GELU())
        self.spectral_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.osc_pos = TempEncoding(d_model, 16)
        osc_encoder = nn.TransformerEncoderLayer(
            d_model, 4, 4 * d_model, batch_first=True, norm_first=True, dropout=0.1)
        self.osc_encoder = nn.TransformerEncoder(osc_encoder, 2)
        self.cross_attention = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.furnace_attention = nn.MultiheadAttention(
            2 * d_model, 4, batch_first=True)

        self.trend_head = nn.Linear(d_model, N_TREND)
        self.osc_head = nn.Linear(d_model, N_OSC)
        self.class_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(d_model, n_cls))
        nn.init.normal_(self.spectral_token, std=0.02)

    def _decompose(self, displacement):
        weights = torch.softmax(self.lowpass_logits, dim=-1)
        trend = F.conv1d(F.pad(displacement, (30, 30), mode="replicate"),
                         weights)
        return trend, displacement - trend

    def _spectral_features(self, residual):
        power = torch.fft.rfft(residual.squeeze(1), dim=-1).abs().square()
        freq = torch.fft.rfftfreq(
            residual.shape[-1], d=1.0 / 6.0, device=residual.device)
        bands = ((0.0, 1 / 40), (1 / 40, 1 / 10),
                 (1 / 10, 3 / 8), (3 / 8, float("inf")))
        features = [
            power[:, (freq >= lo) & (freq < hi)].mean(dim=1)
            if ((freq >= lo) & (freq < hi)).any()
            else power.new_zeros(power.shape[0])
            for lo, hi in bands
        ]
        return torch.stack(features, dim=1).log1p()

    def forward(self, x, furnace_pairs=None):
        displacement = x[:, :, :1].transpose(1, 2)
        trend, residual = self._decompose(displacement)

        trend_features = torch.cat(
            [F.gelu(layer(trend)) for layer in self.trend_convs], dim=1)
        trend_tokens = F.adaptive_avg_pool1d(trend_features, 16).transpose(1, 2)
        trend_tokens = self.trend_encoder(
            self.trend_pos(self.trend_proj(trend_tokens)))

        osc_input = torch.cat(
            [residual, x[:, :, 1:3].transpose(1, 2)], dim=1)
        osc_features = torch.cat(
            [F.gelu(layer(osc_input)) for layer in self.osc_convs], dim=1)
        osc_tokens = F.adaptive_avg_pool1d(osc_features, 16).transpose(1, 2)
        osc_tokens = self.osc_pos(self.osc_proj(osc_tokens))
        spectral = self.spectral_proj(self._spectral_features(residual)).unsqueeze(1)
        spectral = spectral + self.spectral_token
        osc_tokens = self.osc_encoder(torch.cat([osc_tokens, spectral], dim=1))

        fused, _ = self.cross_attention(
            trend_tokens, osc_tokens, osc_tokens, need_weights=False)
        trend_embedding = trend_tokens.mean(dim=1)
        osc_embedding = fused.mean(dim=1)
        embedding = torch.cat([trend_embedding, osc_embedding], dim=1)
        if furnace_pairs is not None and furnace_pairs.numel():
            paired = embedding[furnace_pairs]
            context, _ = self.furnace_attention(
                paired, paired, paired, need_weights=False)
            embedding = embedding.index_copy(
                0, furnace_pairs.reshape(-1), (paired + context).reshape(-1, paired.shape[-1]))
        return {
            "logits": self.class_head(embedding),
            "embedding": embedding,
            "trend_logits": self.trend_head(trend_embedding),
            "osc_logits": self.osc_head(osc_embedding),
            "trend": trend.squeeze(1),
        }


MODEL_REGISTRY = {
    "fcn": FCN, "resnet1d": ResNet1D, "inceptiontime": InceptionTime,
    "patchtst": PatchTST, "timesnet": TimesNet,
}


def build_model(name, in_ch=3, n_points=961):
    if name == "stodnet":
        return STODNet(in_ch=in_ch)
    if name == "vit":
        return ViTImage()
    if name == "patchtst":
        return PatchTST(in_ch=in_ch, n_points=n_points)
    return MODEL_REGISTRY[name](in_ch=in_ch)
