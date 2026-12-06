#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare a residual-CNN/BiGRU curve encoder with its no-BiGRU ablation."""
import argparse
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from modeltest_utils import (  # noqa: E402
    SEEDS, device_from_arg, load_e2_dataset, run_sequence_candidate,
    validate_seeds,
)
from modeltest_utils import N_CLASSES  # noqa: E402


class _ResidualBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(
                channels, channels, 5, padding=2 * dilation,
                dilation=dilation, groups=channels, bias=False),
            nn.Conv1d(channels, channels, 1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv1d(
                channels, channels, 5, padding=2 * dilation,
                dilation=dilation, groups=channels, bias=False),
            nn.Conv1d(channels, channels, 1, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.activation = nn.GELU()

    def forward(self, values):
        return self.activation(values + self.layers(values))


class ConvBiGRUClassifier(nn.Module):
    """A focused ablation of bidirectional recurrent sequence encoding."""

    def __init__(self, use_bigru=True, n_classes=N_CLASSES):
        super().__init__()
        self.use_bigru = use_bigru
        self.encoder = nn.Sequential(
            nn.Conv1d(3, 64, 9, padding=4, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AvgPool1d(4, stride=4, ceil_mode=True),
            _ResidualBlock(64, 1),
            _ResidualBlock(64, 2),
            _ResidualBlock(64, 4),
        )
        if use_bigru:
            self.sequence_encoder = nn.GRU(
                input_size=64, hidden_size=64, batch_first=True,
                bidirectional=True)
            self.attention = nn.Linear(128, 1)
            self.head = nn.Sequential(
                nn.LayerNorm(128),
                nn.Linear(128, 128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, n_classes),
            )
        else:
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.max_pool = nn.AdaptiveMaxPool1d(1)
            self.head = nn.Sequential(
                nn.LayerNorm(128),
                nn.Linear(128, 128),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(128, n_classes),
            )

    def forward(self, curves):
        encoded = self.encoder(curves)
        if not self.use_bigru:
            pooled = torch.cat(
                (self.pool(encoded).squeeze(-1),
                 self.max_pool(encoded).squeeze(-1)), dim=1)
            return self.head(pooled)
        sequence, _ = self.sequence_encoder(encoded.transpose(1, 2))
        attention = self.attention(sequence).squeeze(-1).softmax(dim=1)
        context = torch.sum(sequence * attention.unsqueeze(-1), dim=1)
        return self.head(context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--variant", choices=("bigru", "no-bigru", "both"), default="both",
        help="Run the BiGRU architecture, its ablation, or both")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    seeds = validate_seeds(parser, args.seeds)
    device = device_from_arg(args.device)
    data, train_indices, test_indices = load_e2_dataset()
    variants = {
        "bigru": ("conv_bigru", True),
        "no-bigru": ("conv_no_bigru", False),
    }
    selected = variants if args.variant == "both" else {
        args.variant: variants[args.variant]
    }
    for _, (model_name, use_bigru) in selected.items():
        print(
            "%s: %d train, %d test; grouped validation; device=%s"
            % (model_name, len(train_indices), len(test_indices), device),
            flush=True)
        run_sequence_candidate(
            data, train_indices, test_indices,
            lambda include=use_bigru: ConvBiGRUClassifier(include),
            args.epochs, seeds, device, model_name)


if __name__ == "__main__":
    main()
