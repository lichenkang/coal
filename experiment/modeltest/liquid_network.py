#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E2-compliant Liquid Time-Constant network candidate."""
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from modeltest_utils import (  # noqa: E402
    SEEDS, device_from_arg, load_e2_dataset, run_sequence_candidate,
    validate_seeds,
)
from modeltest_utils import N_CLASSES  # noqa: E402


class LiquidTimeConstantNetwork(nn.Module):
    """A time-constant recurrent layer over learned local curve features."""

    def __init__(self, n_classes=N_CLASSES, hidden_size=64):
        super().__init__()
        self.input_encoder = nn.Sequential(
            nn.Conv1d(3, hidden_size, kernel_size=9, padding=4, bias=False),
            nn.GroupNorm(8, hidden_size),
            nn.GELU(),
            nn.AvgPool1d(kernel_size=4, stride=4, ceil_mode=True),
        )
        self.input_projection = nn.Linear(hidden_size, hidden_size)
        self.recurrent_projection = nn.Linear(
            hidden_size, hidden_size, bias=False)
        self.log_tau = nn.Parameter(torch.zeros(hidden_size))
        self.delta_minutes = 4.0 / 6.0
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, 128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, n_classes),
        )

    def forward(self, curves):
        sequence = self.input_encoder(curves).transpose(1, 2)
        hidden = sequence.new_zeros((len(sequence), sequence.shape[-1]))
        tau = F.softplus(self.log_tau) + 0.05
        alpha = 1.0 - torch.exp(-self.delta_minutes / tau)
        state_sum = torch.zeros_like(hidden)
        for time_index in range(sequence.shape[1]):
            drive = torch.tanh(
                self.input_projection(sequence[:, time_index])
                + self.recurrent_projection(hidden))
            hidden = hidden + alpha * (drive - hidden)
            state_sum = state_sum + hidden
        pooled = state_sum / sequence.shape[1]
        return self.readout(torch.cat((hidden, pooled), dim=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    seeds = validate_seeds(parser, args.seeds)
    device = device_from_arg(args.device)
    data, train_indices, test_indices = load_e2_dataset()
    print(
        "Liquid Network: %d train, %d test; grouped validation; device=%s"
        % (len(train_indices), len(test_indices), device),
        flush=True)
    run_sequence_candidate(
        data, train_indices, test_indices, LiquidTimeConstantNetwork,
        args.epochs, seeds, device, "liquid_network")


if __name__ == "__main__":
    main()
