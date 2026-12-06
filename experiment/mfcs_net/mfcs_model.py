"""Trend/oscillation dual-stream model for coal volume curves."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class LearnableSmoother(nn.Module):
    """Masked, symmetric, non-negative smoothing kernel with unit sum."""

    def __init__(self, kernel_size=91):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd and at least 3")
        self.kernel_size = kernel_size
        self.half_logits = nn.Parameter(torch.zeros(kernel_size // 2 + 1))

    def forward(self, displacement, mask):
        logits = torch.cat((self.half_logits[:-1], self.half_logits.flip(0)))
        kernel = logits.softmax(dim=0).view(1, 1, -1)
        padding = self.kernel_size // 2
        numerator = F.conv1d(displacement * mask, kernel, padding=padding)
        denominator = F.conv1d(mask, kernel, padding=padding)
        trend = numerator / denominator.clamp_min(1e-6)
        return trend * mask, (displacement - trend) * mask


def sinusoidal_positions(length, width, device, dtype):
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    frequency = torch.exp(
        torch.arange(0, width, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / width)
    )
    result = torch.zeros(length, width, device=device, dtype=torch.float32)
    result[:, 0::2] = torch.sin(position * frequency)
    result[:, 1::2] = torch.cos(position * frequency[:width // 2])
    return result.to(dtype).unsqueeze(0)


class PatchEncoder(nn.Module):
    def __init__(self, patch_size, stride, width, heads, dropout):
        super().__init__()
        self.patch_size, self.stride = patch_size, stride
        self.projection = nn.Linear(3 * patch_size, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 2,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)

    def forward(self, values, mask):
        length = values.shape[-1]
        padding = max(0, self.patch_size - length)
        padding += (-(length + padding - self.patch_size)) % self.stride
        values = F.pad(values, (0, padding))
        mask = F.pad(mask, (0, padding))
        patches = values.unfold(-1, self.patch_size, self.stride)
        patches = patches.permute(0, 2, 1, 3).flatten(2)
        valid = mask.unfold(-1, self.patch_size, self.stride).any(dim=-1).squeeze(1)
        tokens = self.projection(patches)
        tokens = tokens + sinusoidal_positions(
            tokens.shape[1], tokens.shape[2], tokens.device, tokens.dtype)
        tokens = self.encoder(tokens, src_key_padding_mask=~valid)
        return tokens, valid


def masked_mean(tokens, valid):
    weights = valid.unsqueeze(-1).to(tokens.dtype)
    return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


class MFCSNet(nn.Module):
    """Input (B, 3, T); output logits for nine classes and two weak factors."""

    def __init__(self, n_classes=9, n_trend=5, n_oscillation=6,
                 width=64, heads=4, dropout=0.1, cross_attention=True):
        super().__init__()
        if width < 2 or width % heads:
            raise ValueError("width must be at least 2 and divisible by heads")
        self.smoother = LearnableSmoother()
        self.trend_encoder = PatchEncoder(64, 32, width, heads, dropout)
        self.oscillation_encoder = PatchEncoder(24, 12, width, heads, dropout)
        self.cross_attention = cross_attention
        if cross_attention:
            self.trend_to_oscillation = nn.MultiheadAttention(
                width, heads, dropout=dropout, batch_first=True)
            self.oscillation_to_trend = nn.MultiheadAttention(
                width, heads, dropout=dropout, batch_first=True)
            self.trend_norm = nn.LayerNorm(width)
            self.oscillation_norm = nn.LayerNorm(width)
        self.classifier = nn.Sequential(
            nn.LayerNorm(width * 2), nn.Linear(width * 2, width),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(width, n_classes),
        )
        self.trend_head = nn.Linear(width, n_trend)
        self.oscillation_head = nn.Linear(width, n_oscillation)

    def forward(self, curves):
        if curves.ndim != 3 or curves.shape[1] != 3 or curves.shape[-1] < 2:
            raise ValueError("Expected curves with shape (batch, 3, length >= 2)")
        displacement, derivative = curves[:, :1], curves[:, 1:2]
        mask = (curves[:, 2:3] > 0.5).to(curves.dtype)
        if not bool(mask.any(dim=-1).all()):
            raise ValueError("Every curve must contain an observed point")
        trend, oscillation = self.smoother(displacement, mask)
        trend_input = torch.cat((trend, derivative * mask, mask), dim=1)
        oscillation_input = torch.cat((oscillation, derivative * mask, mask), dim=1)
        trend_tokens, trend_valid = self.trend_encoder(trend_input, mask)
        osc_tokens, osc_valid = self.oscillation_encoder(oscillation_input, mask)
        if self.cross_attention:
            trend_update = self.trend_to_oscillation(
                trend_tokens, osc_tokens, osc_tokens,
                key_padding_mask=~osc_valid, need_weights=False)[0]
            osc_update = self.oscillation_to_trend(
                osc_tokens, trend_tokens, trend_tokens,
                key_padding_mask=~trend_valid, need_weights=False)[0]
            trend_tokens = self.trend_norm(trend_tokens + trend_update)
            osc_tokens = self.oscillation_norm(osc_tokens + osc_update)
        trend_embedding = masked_mean(trend_tokens, trend_valid)
        osc_embedding = masked_mean(osc_tokens, osc_valid)
        return {
            "class_logits": self.classifier(
                torch.cat((trend_embedding, osc_embedding), dim=1)),
            "trend_logits": self.trend_head(trend_embedding),
            "oscillation_logits": self.oscillation_head(osc_embedding),
        }
