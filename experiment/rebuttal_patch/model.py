"""Patch-wise masked reconstruction and axial transformer for curve classification."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class AxialBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        def layer():
            return nn.TransformerEncoderLayer(
                d_model=width, nhead=heads, dim_feedforward=width * 2,
                dropout=dropout, activation="gelu", batch_first=True,
                norm_first=True)
        self.time = layer()
        self.channels = layer()

    def forward(self, tokens, valid):
        batch, channels, patches, width = tokens.shape
        x = tokens.reshape(batch * channels, patches, width)
        padding = (~valid).unsqueeze(1).expand(-1, channels, -1).reshape(
            batch * channels, patches)
        x = self.time(x, src_key_padding_mask=padding)
        x = x.reshape(batch, channels, patches, width).permute(0, 2, 1, 3)
        x = self.channels(x.reshape(batch * patches, channels, width))
        x = x.reshape(batch, patches, channels, width).permute(0, 2, 1, 3)
        return x * valid[:, None, :, None]


class PatchCrossTransformer(nn.Module):
    """Input (B, 3, T); one shared masked patch position across all channels."""

    def __init__(self, length=961, patch_size=32, width=64, heads=4,
                 layers=2, dropout=0.1, n_classes=9):
        super().__init__()
        if length < 1 or patch_size < 2 or width < 1 or width % heads or layers < 1:
            raise ValueError("Invalid patch transformer configuration")
        self.length = length
        self.patch_size = patch_size
        self.n_patches = math.ceil(length / patch_size)
        self.width = width
        self.time_projection = nn.Linear(patch_size, width)
        self.frequency_projection = nn.Linear(patch_size // 2 + 1, width)
        self.channel_embedding = nn.Parameter(torch.zeros(1, 3, 1, width))
        self.position_convolution = nn.Conv1d(
            width, width, kernel_size=3, padding=1, groups=width)
        self.blocks = nn.ModuleList(
            [AxialBlock(width, heads, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.reconstruction_head = nn.Linear(width, patch_size)
        self.classifier = nn.Sequential(
            nn.Linear(3 * self.n_patches * width, 128),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(128, n_classes))

    def patchify(self, curves):
        if curves.ndim != 3 or curves.shape[1:] != (3, self.length):
            raise ValueError(f"Expected shape (B, 3, {self.length})")
        mask = (curves[:, 2] > 0.5)
        padding = self.n_patches * self.patch_size - self.length
        observed = F.pad(mask, (0, padding)).reshape(
            len(curves), self.n_patches, self.patch_size)
        if not bool(observed.flatten(1).any(dim=1).all()):
            raise ValueError("Each curve must have observed points")
        values = torch.cat((curves[:, :2] * mask[:, None], mask[:, None]), dim=1)
        patches = F.pad(values, (0, padding)).reshape(
            len(curves), 3, self.n_patches, self.patch_size)
        return patches, observed

    def encode(self, curves, masked=None):
        patches, observed = self.patchify(curves)
        valid = observed.any(dim=-1)
        if masked is None:
            masked = torch.zeros_like(valid)
        if masked.shape != valid.shape or bool((masked & ~valid).any()):
            raise ValueError("Masked positions must be valid patch positions")
        # Mask before FFT and projection so no correlated channel leaks the target.
        visible = patches.masked_fill(masked[:, None, :, None], 0)
        spectrum = torch.log1p(torch.abs(torch.fft.rfft(visible, dim=-1)).square())
        tokens = self.time_projection(visible) + self.frequency_projection(spectrum)
        tokens = tokens.masked_fill(masked[:, None, :, None], 0)
        tokens = (tokens + self.channel_embedding) * valid[:, None, :, None]
        batch, channels, count, width = tokens.shape
        conv_input = tokens.reshape(batch * channels, count, width).transpose(1, 2)
        conv = self.position_convolution(conv_input).transpose(1, 2)
        tokens = (tokens + conv.reshape(batch, channels, count, width))
        tokens = tokens * valid[:, None, :, None]
        for block in self.blocks:
            tokens = block(tokens, valid)
        return self.norm(tokens) * valid[:, None, :, None], patches, observed

    def reconstruct(self, curves, masked):
        tokens, patches, observed = self.encode(curves, masked)
        reconstruction = self.reconstruction_head(tokens[:, :2])
        selected = (masked[:, None, :, None] & observed[:, None, :, :]).expand_as(
            reconstruction)
        if not bool(selected.any()):
            raise ValueError("No observed masked points available for reconstruction")
        loss = (reconstruction - patches[:, :2]).square()[selected].mean()
        return loss

    def forward(self, curves):
        tokens, _, _ = self.encode(curves)
        return self.classifier(tokens.flatten(1))


def random_patch_mask(observed, ratio=0.5):
    if not 0 < ratio < 1:
        raise ValueError("Mask ratio must lie strictly between zero and one")
    valid = observed.any(dim=-1)
    if not bool((valid.sum(dim=1) >= 2).all()):
        raise ValueError("Masked training requires at least two observed patches per curve")
    random_scores = torch.rand(valid.shape, device=valid.device).masked_fill(~valid, 2)
    order = random_scores.argsort(dim=1)
    ranks = order.argsort(dim=1)
    counts = (valid.sum(dim=1).float() * ratio).round().long().clamp_min(1)
    counts = torch.minimum(counts, valid.sum(dim=1) - 1)
    return (ranks < counts[:, None]) & valid
