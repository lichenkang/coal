#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared data and training utilities for sequence/tree experiments."""
import os
import random
from collections import defaultdict

import numpy as np
import torch
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from common import CACHE_PATH, N_CLASSES, SEEDS
from data import build_cache, load_cache

N_SEGMENTS = 16


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset():
    if not os.path.exists(CACHE_PATH):
        build_cache()
    data = load_cache()
    if len(data["X"]) == 0:
        raise ValueError("The experiment cache contains no usable curves")
    for split in ("train", "test"):
        if not np.any(data["splits"] == split):
            raise ValueError("No usable curves found in the official %s split" % split)
    train_groups = set(data["groups"][data["splits"] == "train"])
    test_groups = set(data["groups"][data["splits"] == "test"])
    if train_groups & test_groups:
        raise ValueError("SampleNumber leakage across official train/test split")
    return data


def grouped_train_validation_split(indices, groups, labels, seed):
    unique_groups = np.unique(groups[indices])
    group_labels = []
    for group in unique_groups:
        group_rows = indices[groups[indices] == group]
        values, counts = np.unique(labels[group_rows], return_counts=True)
        group_labels.append(values[counts.argmax()])
    try:
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=seed)
        folds = list(splitter.split(
            np.zeros((len(unique_groups), 1)), group_labels, groups=unique_groups))
    except ValueError:
        folds = list(GroupKFold(n_splits=5).split(
            np.zeros((len(unique_groups), 1)), group_labels,
            groups=unique_groups))
    fold_index = SEEDS.index(seed) if seed in SEEDS else seed % 5
    train_group_ids, validation_group_ids = folds[fold_index]
    train_groups = unique_groups[train_group_ids]
    validation_groups = unique_groups[validation_group_ids]
    train_indices = indices[np.isin(groups[indices], train_groups)]
    validation_indices = indices[np.isin(groups[indices], validation_groups)]
    if set(groups[train_indices]) & set(groups[validation_indices]):
        raise RuntimeError("SampleNumber leakage in grouped validation split")
    return train_indices, validation_indices


def case_batches(indices, cases, batch_cases, rng, shuffle):
    rows_by_case = defaultdict(list)
    for index in indices:
        rows_by_case[str(cases[index])].append(int(index))
    case_names = list(rows_by_case)
    if shuffle:
        rng.shuffle(case_names)
    for start in range(0, len(case_names), batch_cases):
        yield np.asarray(
            [index for case in case_names[start:start + batch_cases]
             for index in rows_by_case[case]],
            dtype=np.int64,
        )


def _segment_means(values, n_segments=N_SEGMENTS):
    return np.asarray(
        [segment.mean() for segment in np.array_split(values, n_segments)],
        dtype=np.float32)


def extract_morphology_features(curves, axis_spacing=1.0 / 6.0):
    """Extract fixed trend, residual, and spectral descriptors."""
    curves = np.asarray(curves, dtype=np.float32)
    if curves.ndim != 2:
        raise ValueError("Expected displacement curves with shape (N, L)")
    if axis_spacing <= 0:
        raise ValueError("axis_spacing must be positive")
    features = np.empty((len(curves), 4 * N_SEGMENTS + 25), dtype=np.float32)
    window = max(3, int(round(15.0 / axis_spacing)))
    if window % 2 == 0:
        window += 1
    smoother = np.ones(window, dtype=np.float32) / window
    frequencies = np.fft.rfftfreq(curves.shape[1], d=axis_spacing)
    for row, curve in enumerate(curves):
        padded = np.pad(curve, (window // 2, window // 2), mode="edge")
        trend = np.convolve(padded, smoother, mode="valid")
        residual = curve - trend
        trend_gradient = np.gradient(trend, axis_spacing)
        trend_curvature = np.gradient(trend_gradient, axis_spacing)
        spectrum = np.abs(np.fft.rfft(residual)) ** 2
        band_energy = []
        for lower, upper in (
                (0.0, 1 / 40), (1 / 40, 1 / 10),
                (1 / 10, 3 / 8), (3 / 8, np.inf)):
            mask = (frequencies >= lower) & (frequencies < upper)
            band_energy.append(
                float(np.log1p(spectrum[mask].mean())) if mask.any() else 0.0)

        peak_index = int(np.argmax(trend))
        trough_index = int(np.argmin(trend))
        slope = np.diff(trend)
        threshold = max(float(np.std(residual)) * 0.5, 1e-4)
        peak_count = 0
        trough_count = 0
        peak_radius = max(1, int(round(15.0 / axis_spacing)))
        for index in range(1, len(slope)):
            left = max(0, index - peak_radius)
            right = min(len(trend), index + peak_radius + 1)
            if slope[index - 1] > 0 >= slope[index]:
                peak_count += trend[index] - trend[left:right].min() >= threshold
            if slope[index - 1] < 0 <= slope[index]:
                trough_count += trend[left:right].max() - trend[index] >= threshold
        slope_edges = np.linspace(0, len(curve), 9, dtype=int)
        segment_slopes = []
        for start, stop in zip(slope_edges[:-1], slope_edges[1:]):
            segment = trend[start:stop]
            segment_slopes.append(
                float(np.polyfit(
                    np.arange(len(segment)) * axis_spacing, segment, 1)[0])
                if len(segment) > 1 else 0.0)

        features[row] = np.concatenate((
            _segment_means(trend),
            _segment_means(residual),
            _segment_means(np.abs(residual)),
            _segment_means(np.abs(trend_curvature)),
            np.asarray([
                curve[0], curve[-1], trend[0], trend[-1],
                float(trend.max() - trend.min()),
                float(peak_index / max(len(curve) - 1, 1)),
                float(trough_index / max(len(curve) - 1, 1)),
                float(np.sqrt(np.mean(residual ** 2))),
                float(np.mean(np.abs(np.diff(curve)))),
                float(np.mean(np.diff(curve) > 0)),
                float(np.mean(np.diff(curve) < 0)),
                float(peak_count), float(trough_count),
                *segment_slopes, *band_energy,
            ], dtype=np.float32),
        ))
    if not np.isfinite(features).all():
        raise ValueError("Curve descriptors contain non-finite values")
    return features


def fit_robust_scaler(values, axis=0):
    median = np.median(values, axis=axis, keepdims=True)
    q25, q75 = np.percentile(values, [25, 75], axis=axis, keepdims=True)
    scale = q75 - q25
    scale = np.where(scale > 1e-6, scale, 1.0)
    return median.astype(np.float32), scale.astype(np.float32)


def apply_robust_scaler(values, median, scale, clip=10.0):
    normalized = (values - median) / scale
    return np.clip(normalized, -clip, clip).astype(np.float32)


def make_class_weights(labels, power=0.0):
    if power == 0.0:
        return np.ones(N_CLASSES, dtype=np.float32)
    counts = np.bincount(labels, minlength=N_CLASSES).astype(np.float32)
    weights = np.zeros(N_CLASSES, dtype=np.float32)
    present = counts > 0
    weights[present] = counts[present] ** -power
    weights[present] /= weights[present].mean()
    return np.clip(weights, 0.5, 3.0)


def augment_curves(curves, noise_bound):
    batch = curves.clone()
    scale = torch.empty(
        (len(batch), 1, 1), device=batch.device).uniform_(0.9, 1.1)
    batch[:, :1] *= scale
    batch[:, 1:2] *= scale
    offsets = torch.randint(-6, 7, (len(batch), 1), device=batch.device)
    positions = torch.arange(
        batch.shape[-1], device=batch.device).view(1, 1, -1)
    source = (positions - offsets.unsqueeze(1)).clamp(0, batch.shape[-1] - 1)
    batch = torch.gather(batch, 2, source.expand(-1, batch.shape[1], -1))
    batch[:, :1] += torch.empty_like(batch[:, :1]).uniform_(
        -noise_bound, noise_bound)
    return batch


def prepare_sequence_inputs(data, train_indices):
    raw_curves = data["X"].transpose(0, 2, 1).astype(np.float32)
    median, scale = fit_robust_scaler(
        raw_curves[train_indices, :2], axis=(0, 2))
    curves = raw_curves.copy()
    curves[:, :2] = apply_robust_scaler(raw_curves[:, :2], median, scale)
    return curves, float(scale[0, 0, 0])


def prepare_tree_morphology(raw_morphology, train_indices):
    median, scale = fit_robust_scaler(raw_morphology[train_indices], axis=0)
    return apply_robust_scaler(raw_morphology, median, scale)
