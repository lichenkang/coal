#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared CoalCurve-ST sequence, XGBoost, and probability-fusion pipeline."""
import os
import sys

import cupy as cp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))
E2_DIR = os.path.join(os.path.dirname(HERE), "e2")
if E2_DIR not in sys.path:
    sys.path.insert(0, E2_DIR)

from common import N_CLASSES, SEEDS, t1_metrics
from features import extract_features
from training_utils import (
    augment_curves as _augment_curves,
    make_class_weights as _make_class_weights,
    prepare_sequence_inputs, case_batches,
    extract_morphology_features, grouped_train_validation_split,
    seed_everything,
)

SEQUENCE_WEIGHT = 0.95
TREE_WEIGHT = 0.05
MAX_BOOST_ROUNDS = 800
EARLY_STOPPING_ROUNDS = 50


class CoalCurveSequence(nn.Module):
    """The sequence-only encoder used by CoalCurve-ST."""

    def __init__(self, n_classes=N_CLASSES):
        super().__init__()
        self.scale_branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(3, 32, kernel_size, padding=kernel_size // 2,
                          bias=False),
                nn.GroupNorm(8, 32),
                nn.GELU(),
            )
            for kernel_size in (7, 21, 51)
        ])
        self.scale_fusion = nn.Sequential(
            nn.Conv1d(96, 96, 1, bias=False),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.AvgPool1d(4, stride=4, ceil_mode=True),
        )
        self.temporal_blocks = nn.Sequential(
            _ResidualTemporalBlock(96, 1),
            _ResidualTemporalBlock(96, 2),
            _ResidualTemporalBlock(96, 4),
            _ResidualTemporalBlock(96, 8),
        )
        self.sequence_encoder = nn.GRU(
            input_size=96, hidden_size=64, num_layers=1,
            batch_first=True, bidirectional=True,
        )
        self.sequence_projection = nn.Sequential(
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
            nn.Dropout(0.2))
        self.classifier = nn.Sequential(
            nn.Linear(128, 96), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(96, n_classes))

    def embeddings(self, curves):
        encoded_scales = [branch(curves) for branch in self.scale_branches]
        temporal = self.scale_fusion(torch.cat(encoded_scales, dim=1))
        temporal = self.temporal_blocks(temporal).transpose(1, 2)
        sequence, _ = self.sequence_encoder(temporal)
        pooled = torch.cat(
            (sequence.mean(dim=1), sequence.amax(dim=1)), dim=1)
        return self.sequence_projection(pooled)

    def forward(self, curves):
        return self.classifier(self.embeddings(curves))


class _ResidualTemporalBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.block = nn.Sequential(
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
        return self.activation(values + self.block(values))


def extract_tree_features(data):
    """Return the fixed hand-crafted plus morphology descriptor matrix."""
    hand = extract_features(data["X"])
    morphology = extract_morphology_features(data["X"][:, :, 0])
    values = np.concatenate((hand, morphology), axis=1).astype(np.float32)
    if values.shape[1] != 136:
        raise ValueError(
            "CoalCurve-ST requires 136 fixed descriptors, got %d"
            % values.shape[1])
    if not np.isfinite(values).all():
        raise ValueError("CoalCurve-ST tree features contain non-finite values")
    return values


def _xgb_parameters(seed):
    return {
        "tree_method": "hist",
        "device": "cuda",
        "objective": "multi:softprob",
        "num_class": N_CLASSES,
        "max_depth": 5,
        "min_child_weight": 2,
        "eta": 0.04,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "eval_metric": "mlogloss",
        "seed": int(seed),
    }


def _tree_probabilities(features, labels, train_indices, predict_indices,
                        seed, validation_indices=None, rounds=None):
    train = xgb.DMatrix(
        cp.asarray(features[train_indices], dtype=cp.float32),
        label=cp.asarray(labels[train_indices], dtype=cp.float32))
    prediction = xgb.DMatrix(
        cp.asarray(features[predict_indices], dtype=cp.float32))
    if validation_indices is None:
        if rounds is None or rounds < 1:
            raise ValueError("A positive XGBoost round count is required")
        booster = xgb.train(
            _xgb_parameters(seed), train, num_boost_round=int(rounds),
            verbose_eval=False)
        return cp.asnumpy(booster.predict(prediction)), int(rounds), booster
    validation = xgb.DMatrix(
        cp.asarray(features[validation_indices], dtype=cp.float32),
        label=cp.asarray(labels[validation_indices], dtype=cp.float32))
    booster = xgb.train(
        _xgb_parameters(seed), train, num_boost_round=MAX_BOOST_ROUNDS,
        evals=[(validation, "validation")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=False)
    best_rounds = int(booster.best_iteration) + 1
    probabilities = booster.predict(
        prediction, iteration_range=(0, best_rounds))
    return cp.asnumpy(probabilities), best_rounds, booster


def _sequence_probabilities(model, curves, indices, device):
    model.eval()
    output = np.empty((len(indices), N_CLASSES), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            batch = indices[start:start + 128]
            x = torch.as_tensor(curves[batch], device=device)
            output[start:start + len(batch)] = (
                model(x).softmax(dim=1).cpu().numpy())
    return output


def _train_sequence(curves, labels, cases, train_indices,
                    seed, epochs, device, displacement_scale,
                    validation_indices=None):
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = CoalCurveSequence().to(device)
    weights = torch.as_tensor(
        _make_class_weights(labels[train_indices], 0.0),
        dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=7e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1))
    best_score, best_epoch, best_state, stale = -1.0, epochs, None, 0

    for epoch in range(epochs):
        model.train()
        for batch_indices in case_batches(
                train_indices, cases, 32, rng, shuffle=True):
            x = torch.as_tensor(curves[batch_indices], device=device)
            labels_batch = torch.as_tensor(
                labels[batch_indices], dtype=torch.long, device=device)
            noise_bound = 0.5 * 0.0533 / 10.0 / displacement_scale
            x = _augment_curves(x, noise_bound)
            logits = model(x)
            loss = F.cross_entropy(
                logits, labels_batch, weight=weights,
                label_smoothing=0.02)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if validation_indices is None:
            continue
        probabilities = _sequence_probabilities(
            model, curves, validation_indices, device)
        score = t1_metrics(
            labels[validation_indices],
            probabilities.argmax(axis=1)
        )["with_invalid"]["macro_f1"]
        improved = score > best_score
        if improved:
            best_score, best_epoch, stale = float(score), epoch + 1, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= 20:
                break
    if validation_indices is not None:
        if best_state is not None:
            model.load_state_dict(best_state)
        return model, best_epoch, best_score
    return model


def fit_predict_seed(data, train_indices, predict_indices, seed, epochs,
                     device, mode="fusion", raw_tree_features=None,
                     raw_morphology=None, tree_weight=TREE_WEIGHT,
                     select_tree_weight=False):
    """Fit one seed; return sequence, tree, and fused probabilities.

    `mode` is one of `sequence_only`, `xgboost_only`, and `fusion`.
    Validation and final fitting are grouped by SampleNumber. All feature
    scaling is estimated from the corresponding training partition.
    """
    allowed = ("sequence_only", "xgboost_only", "fusion")
    if mode not in allowed:
        raise ValueError("Unknown CoalCurve-ST mode: %s" % mode)
    if raw_tree_features is None and mode != "sequence_only":
        raw_tree_features = extract_tree_features(data)
    if raw_morphology is None:
        if mode == "fusion":
            raw_morphology = extract_morphology_features(data["X"][:, :, 0])
        else:
            raw_morphology = np.zeros((len(data["X"]), 1), dtype=np.float32)

    inner_train, inner_validation = grouped_train_validation_split(
        train_indices, data["groups"], data["y"], seed)
    best_epoch, best_rounds, validation_score = epochs, None, ""
    tree_validation = None
    sequence_validation = None
    if mode != "xgboost_only":
        inner_curves, inner_scale = prepare_sequence_inputs(data, inner_train)
        sequence_model, best_epoch, validation_score = _train_sequence(
            inner_curves, data["y"], data["cases"], inner_train,
            seed, epochs, device, inner_scale,
            validation_indices=inner_validation)
        sequence_validation = _sequence_probabilities(
            sequence_model, inner_curves, inner_validation, device)
    if mode != "sequence_only":
        tree_validation, best_rounds, _ = _tree_probabilities(
            raw_tree_features, data["y"], inner_train, inner_validation,
            seed, validation_indices=inner_validation)

    tree_test = None
    sequence_test = None
    if mode != "xgboost_only":
        train_curves, scale = prepare_sequence_inputs(data, train_indices)
        sequence_model = _train_sequence(
            train_curves, data["y"], data["cases"], train_indices,
            seed, best_epoch, device, scale)
        sequence_test = _sequence_probabilities(
            sequence_model, train_curves, predict_indices, device)
    if mode != "sequence_only":
        tree_test, _, tree_model = _tree_probabilities(
            raw_tree_features, data["y"], train_indices, predict_indices,
            seed, rounds=best_rounds)
    else:
        tree_model = None

    selected_tree_weight = tree_weight
    if mode == "sequence_only":
        fused = sequence_test
    elif mode == "xgboost_only":
        fused = tree_test
    else:
        if select_tree_weight:
            best_score = -1.0
            for candidate_weight in np.linspace(0.0, 1.0, 101):
                candidate = (
                    candidate_weight * tree_validation
                    + (1.0 - candidate_weight) * sequence_validation)
                score = t1_metrics(
                    data["y"][inner_validation],
                    candidate.argmax(axis=1)
                )["with_invalid"]["macro_f1"]
                improved = score > best_score
                if improved:
                    best_score = float(score)
                    selected_tree_weight = float(candidate_weight)
            validation_score = best_score
        if not 0.0 <= selected_tree_weight <= 1.0:
            raise ValueError("tree_weight must be in [0, 1]")
        fused = (
            selected_tree_weight * tree_test
            + (1.0 - selected_tree_weight) * sequence_test)
    return {
        "probabilities": fused,
        "sequence_probabilities": sequence_test,
        "tree_probabilities": tree_test,
        "best_epoch": best_epoch if mode != "xgboost_only" else "",
        "xgboost_rounds": best_rounds if mode != "sequence_only" else "",
        "validation_score": validation_score,
        "tree_weight": selected_tree_weight if mode == "fusion" else "",
        "sequence_model": sequence_model if mode != "xgboost_only" else None,
        "prepared_curves": train_curves if mode != "xgboost_only" else None,
        "tree_model": tree_model,
    }


def fit_predict(data, train_indices, predict_indices, seed, epochs, device,
                mode="fusion", raw_tree_features=None, raw_morphology=None,
                tree_weight=TREE_WEIGHT):
    result = fit_predict_seed(
        data, train_indices, predict_indices, seed, epochs, device, mode,
        raw_tree_features, raw_morphology, tree_weight)
    return result["probabilities"].argmax(axis=1), result


def average_seed_probabilities(probabilities_by_seed, seeds=None):
    seeds = list(seeds or sorted(probabilities_by_seed))
    if not seeds:
        raise ValueError("At least one seed is required")
    shapes = {np.asarray(probabilities_by_seed[seed]).shape for seed in seeds}
    if len(shapes) != 1:
        raise ValueError("Seed probability arrays must have matching shapes")
    return np.mean(
        np.stack([probabilities_by_seed[seed] for seed in seeds]), axis=0)
