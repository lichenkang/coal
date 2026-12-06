#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run E2: benchmark T1 curve classification on the official train/test split.

From the repository root:
    python experiment/e2/run_e2.py

All result files, labels, model names, and console messages are in English.
The script never tunes on or trains with the official test labels.
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
ST_DIR = os.path.join(os.path.dirname(HERE), "CoalCurve-ST")
if ST_DIR not in sys.path:
    sys.path.insert(0, ST_DIR)

from common import (  # noqa: E402
    CACHE_PATH, CLASS_ORDER, CLASS_TO_IDX, GLOBAL_SCALE, N_CLASSES, OUT_DIR, SEEDS,
    bootstrap_ci, class_balanced_weights, mcnemar, t1_metrics,
)
from data import build_cache, load_cache  # noqa: E402
from deep_models import build_model, render_curve_image  # noqa: E402
from dtw import GpuDTW1NN  # noqa: E402
from features import extract_features  # noqa: E402
from rocket import RocketClassifier  # noqa: E402
from training_utils import extract_morphology_features  # noqa: E402


DEEP_MODELS = (
    "fcn", "resnet1d", "inceptiontime", "patchtst", "timesnet",
    "vit", "CoalCurve-ST",
)
CLASSICAL_MODELS = ("random_forest", "svm", "xgboost", "lightgbm")
BASELINE_MODELS = (
    "rule_based",) + CLASSICAL_MODELS + (
    "dtw_1nn", "minirocket", "multirocket_hydra",
) + DEEP_MODELS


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
        raise ValueError("The E2 cache contains no usable curves")
    unknown = set(np.unique(data["y"])) - set(range(N_CLASSES))
    if unknown:
        raise ValueError("Cache contains unknown class indices: %s" % sorted(unknown))
    for split in ("train", "test"):
        if not np.any(data["splits"] == split):
            raise ValueError("No usable curves found in the official %s split" % split)
    train_groups = set(data["groups"][data["splits"] == "train"])
    test_groups = set(data["groups"][data["splits"] == "test"])
    overlap = train_groups & test_groups
    if overlap:
        raise ValueError(
            "SampleNumber leakage across the official train/test split: %d shared groups"
            % len(overlap))
    return data


def grouped_folds(indices, groups, y, seed, n_splits=5):
    """Create a validation fold over unique SampleNumbers, stratified by majority class."""
    unique_groups = np.unique(groups[indices])
    group_labels = []
    for group in unique_groups:
        labels, counts = np.unique(y[indices][groups[indices] == group],
                                   return_counts=True)
        group_labels.append(labels[counts.argmax()])
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                    random_state=seed)
    try:
        folds = list(splitter.split(
            np.zeros((len(unique_groups), 1)), group_labels, groups=unique_groups))
    except ValueError:
        from sklearn.model_selection import GroupKFold
        folds = list(GroupKFold(n_splits=n_splits).split(
            np.zeros((len(unique_groups), 1)), group_labels, groups=unique_groups))
    train_groups, val_groups = folds[SEEDS.index(seed)]
    inner_train_groups = set(unique_groups[train_groups])
    inner_val_groups = set(unique_groups[val_groups])
    train_idx = indices[np.isin(groups[indices], list(inner_train_groups))]
    val_idx = indices[np.isin(groups[indices], list(inner_val_groups))]
    return train_idx, val_idx


def majority_label(values):
    labels, counts = np.unique(values, return_counts=True)
    return int(labels[counts.argmax()])


def rule_based_predict(X):
    """Small GB/T-inspired rule baseline using trend shape and residual oscillation."""
    device = torch.device("cuda")
    d = torch.as_tensor(X[:, :, 0], dtype=torch.float32, device=device) * GLOBAL_SCALE
    d = d.unsqueeze(1)
    trend = F.avg_pool1d(F.pad(d, (30, 30), mode="replicate"), 61, stride=1).squeeze(1)
    residual = d.squeeze(1) - trend
    oscillation = residual.square().mean(1).sqrt()
    local_max = F.max_pool1d(trend.unsqueeze(1), 31, stride=1, padding=15).squeeze(1)
    local_min = -F.max_pool1d(-trend.unsqueeze(1), 31, stride=1, padding=15).squeeze(1)
    prominence = torch.maximum(
        torch.full_like(oscillation, 0.5),
        0.6 * residual.std(dim=1, unbiased=False))
    peak_count = ((trend >= local_max) & ((trend - local_min) >= prominence[:, None])).sum(1)
    valley_count = ((trend <= local_min) & ((local_max - trend) >= prominence[:, None])).sum(1)
    peak_strength = (trend.max(1).values - trend.min(1).values)
    turning_fraction = (torch.diff(trend, dim=1) < 0).float().mean(1)
    x_axis = torch.linspace(-1.0, 1.0, d.shape[-1], device=device)
    centered = trend - trend.mean(1, keepdim=True)
    slope = (centered * x_axis).mean(1) / (x_axis.square().mean() + 1e-12)
    sign_changes = (torch.diff(torch.sign(residual), dim=1) != 0).sum(1)

    predictions = torch.full((len(X),), CLASS_TO_IDX["Smooth descending"],
                             dtype=torch.long, device=device)
    oscillatory = oscillation > 0.12
    peaked = peak_strength > 1.0
    predictions[peaked & oscillatory] = CLASS_TO_IDX["Mountain-zigzag mixed"]
    predictions[peaked & ~oscillatory] = CLASS_TO_IDX["Mountain"]
    oscillatory_only = ~peaked & oscillatory
    predictions[oscillatory_only & (sign_changes >= 160)] = CLASS_TO_IDX["Micro-wave"]
    predictions[oscillatory_only & (sign_changes < 160)
                & ((peak_count + valley_count >= 14) | (turning_fraction > 0.47))
                ] = CLASS_TO_IDX["Zigzag"]
    predictions[oscillatory_only & (sign_changes < 160)
                & (peak_count + valley_count < 14) & (turning_fraction <= 0.47)
                ] = CLASS_TO_IDX["Waveform"]
    smooth_sloping = ~peaked & ~oscillatory & (slope < -0.01) & (turning_fraction > 0.78)
    predictions[smooth_sloping] = CLASS_TO_IDX["Smooth sloping"]
    return predictions.cpu().numpy()


class GpuRandomForest:
    """GPU ExtraTrees-style ensemble of randomly thresholded decision trees."""

    def __init__(self, seed, n_trees=100, max_depth=7):
        self.seed, self.n_trees, self.max_depth = seed, n_trees, max_depth
        self.device = torch.device("cuda")

    def _leaf(self, labels):
        counts = torch.bincount(labels, minlength=N_CLASSES).float()
        return {"probabilities": counts / counts.sum().clamp_min(1)}

    def _build_node(self, X, y, depth, generator):
        if depth >= self.max_depth or len(y) < 8 or torch.unique(y).numel() <= 1:
            return self._leaf(y)
        n_features = X.shape[1]
        feature_count = max(1, int(np.sqrt(n_features)))
        feature_ids = torch.randperm(
            n_features, generator=generator, device=self.device)[:feature_count]
        values = X[:, feature_ids]
        quantiles = torch.linspace(0.1, 0.9, 9, device=self.device)
        thresholds = torch.quantile(values, quantiles, dim=0).T
        left = values.unsqueeze(2) <= thresholds.unsqueeze(0)
        one_hot = F.one_hot(y, N_CLASSES).float()
        left_counts = torch.einsum("nft,nc->ftc", left.float(), one_hot)
        total_counts = one_hot.sum(0)
        right_counts = total_counts[None, None, :] - left_counts
        left_n = left_counts.sum(-1)
        right_n = right_counts.sum(-1)
        left_gini = left_n - left_counts.square().sum(-1) / left_n.clamp_min(1)
        right_gini = right_n - right_counts.square().sum(-1) / right_n.clamp_min(1)
        scores = left_gini + right_gini
        scores[(left_n < 2) | (right_n < 2)] = float("inf")
        flat_index = scores.argmin()
        if not torch.isfinite(scores.flatten()[flat_index]):
            return self._leaf(y)
        feature_position = int(torch.div(flat_index, scores.shape[1], rounding_mode="floor"))
        threshold_position = int(flat_index % scores.shape[1])
        feature = int(feature_ids[feature_position])
        threshold = thresholds[feature_position, threshold_position]
        mask = X[:, feature] <= threshold
        if not mask.any() or mask.all():
            return self._leaf(y)
        return {
            "feature": feature,
            "threshold": threshold,
            "left": self._build_node(X[mask], y[mask], depth + 1, generator),
            "right": self._build_node(X[~mask], y[~mask], depth + 1, generator),
        }

    def fit(self, X, y):
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(y, dtype=torch.long, device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        self.trees_ = []
        for _ in range(self.n_trees):
            sample = torch.randint(len(y), (len(y),), device=self.device,
                                   generator=generator)
            self.trees_.append(self._build_node(X[sample], y[sample], 0, generator))
        return self

    def _predict_node(self, node, X, output, indices):
        if not len(indices):
            return
        if "probabilities" in node:
            output[indices] = node["probabilities"]
            return
        mask = X[indices, node["feature"]] <= node["threshold"]
        self._predict_node(node["left"], X, output, indices[mask])
        self._predict_node(node["right"], X, output, indices[~mask])

    @torch.no_grad()
    def predict(self, X):
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        probabilities = torch.zeros(
            (len(X), N_CLASSES), dtype=torch.float32, device=self.device)
        for tree in self.trees_:
            self._predict_node(tree, X, probabilities,
                               torch.arange(len(X), device=self.device))
        return (probabilities / len(self.trees_)).argmax(1).cpu().numpy()


class GpuRbfSVM:
    """RBF random-feature approximation trained with a multiclass hinge loss."""

    def __init__(self, seed, components=1024, epochs=100):
        self.seed, self.components, self.epochs = seed, components, epochs
        self.device = torch.device("cuda")

    def fit(self, X, y):
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(y, dtype=torch.long, device=self.device)
        self.mean_ = X.mean(0)
        self.scale_ = X.std(0, unbiased=False).clamp_min(1e-6)
        X = (X - self.mean_) / self.scale_
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        self.random_weights_ = torch.randn(
            X.shape[1], self.components, generator=generator,
            device=self.device) / np.sqrt(X.shape[1])
        self.random_bias_ = 2 * torch.pi * torch.rand(
            self.components, generator=generator, device=self.device)
        features = np.sqrt(2 / self.components) * torch.cos(
            X @ self.random_weights_ + self.random_bias_)
        self.linear_ = torch.zeros(
            self.components, N_CLASSES, device=self.device, requires_grad=True)
        self.bias_ = torch.zeros(N_CLASSES, device=self.device, requires_grad=True)
        optimizer = torch.optim.AdamW([self.linear_, self.bias_], lr=0.02)
        class_weights = 1 / torch.bincount(y, minlength=N_CLASSES).clamp_min(1).float()
        sample_weights = class_weights[y]
        for _ in range(self.epochs):
            scores = features @ self.linear_ + self.bias_
            correct = scores.gather(1, y[:, None])
            margins = (1 + scores - correct).clamp_min(0)
            margins.scatter_(1, y[:, None], 0)
            loss = (margins.sum(1) * sample_weights).mean()
            loss = loss + 0.5 * self.linear_.square().sum() / len(y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        return self

    @torch.no_grad()
    def predict(self, X):
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        X = (X - self.mean_) / self.scale_
        features = np.sqrt(2 / self.components) * torch.cos(
            X @ self.random_weights_ + self.random_bias_)
        return (features @ self.linear_ + self.bias_).argmax(1).cpu().numpy()


def make_classical_model(name, seed):
    if name == "random_forest":
        return GpuRandomForest(seed)
    if name == "svm":
        return GpuRbfSVM(seed)
    if name == "xgboost":
        return GpuXGBoostClassifier(seed)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            n_estimators=500, learning_rate=0.05, class_weight="balanced",
            verbosity=-1, n_jobs=-1, random_state=seed, device_type="gpu")
    raise ValueError("Unknown classical model: %s" % name)


class GpuXGBoostClassifier:
    """CUDA XGBoost classifier using CuPy-backed train and prediction matrices."""

    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y):
        import cupy as cp
        import xgboost as xgb

        train = xgb.DMatrix(cp.asarray(X, dtype=cp.float32),
                            label=cp.asarray(y, dtype=cp.float32))
        self.booster_ = xgb.train(
            {
                "tree_method": "hist",
                "device": "cuda",
                "objective": "multi:softprob",
                "num_class": N_CLASSES,
                "max_depth": 6,
                "eta": 0.05,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "eval_metric": "mlogloss",
                "seed": self.seed,
            },
            train, num_boost_round=500)
        return self

    def predict(self, X):
        import cupy as cp
        import xgboost as xgb

        values = self.booster_.predict(
            xgb.DMatrix(cp.asarray(X, dtype=cp.float32)))
        return cp.asnumpy(values.argmax(axis=1))


def available_models(requested):
    import importlib.util

    optional = {
        "xgboost": ("xgboost", "cupy"),
        "lightgbm": ("lightgbm",),
    }
    models, skipped = [], []
    for name in requested:
        dependencies = optional.get(name, ())
        missing = [dep for dep in dependencies
                   if importlib.util.find_spec(dep) is None]
        if missing:
            skipped.append((name, "required GPU package(s) unavailable: "
                            + ", ".join(missing)))
            continue
        if name == "lightgbm":
            from lightgbm import LGBMClassifier
            from lightgbm.basic import LightGBMError
            probe = LGBMClassifier(
                n_estimators=1, device_type="gpu", verbosity=-1, n_jobs=1)
            try:
                probe.fit(np.asarray([[0.0], [1.0]], dtype=np.float32),
                          np.asarray([0, 1]))
            except LightGBMError as exc:
                skipped.append((name, "GPU backend is unavailable: "
                                + str(exc).splitlines()[0]))
                continue
        models.append(name)
    for name, reason in skipped:
        print("Skipping %s: %s" % (name, reason))
    return models


def _case_batches(indices, cases, batch_cases, rng, shuffle):
    rows_by_case = defaultdict(list)
    for idx in indices:
        rows_by_case[str(cases[idx])].append(int(idx))
    case_names = list(rows_by_case)
    if shuffle:
        rng.shuffle(case_names)
    for start in range(0, len(case_names), batch_cases):
        yield np.asarray(
            [idx for case in case_names[start:start + batch_cases]
             for idx in rows_by_case[case]], dtype=int)


def _augment(x):
    scale = torch.empty((len(x), 1, 1), device=x.device).uniform_(0.9, 1.1)
    x = x.clone()
    x[:, :, :2] *= scale
    offsets = torch.randint(-6, 7, (len(x), 1), device=x.device)
    positions = torch.arange(x.shape[1], device=x.device).view(1, -1)
    source = (positions - offsets).clamp(0, x.shape[1] - 1)
    x = torch.gather(x, 1, source.unsqueeze(-1).expand(-1, -1, x.shape[2]))
    scale = torch.empty((len(x), 1), device=x.device).uniform_(0.98, 1.02)
    warped = ((positions - (x.shape[1] - 1) / 2) / scale
              + (x.shape[1] - 1) / 2).clamp(0, x.shape[1] - 1)
    lower = warped.floor().long()
    upper = (lower + 1).clamp_max(x.shape[1] - 1)
    fraction = (warped - lower).unsqueeze(-1)
    x_lower = torch.gather(x, 1, lower.unsqueeze(-1).expand(-1, -1, x.shape[2]))
    x_upper = torch.gather(x, 1, upper.unsqueeze(-1).expand(-1, -1, x.shape[2]))
    x = x_lower * (1 - fraction) + x_upper * fraction
    x[:, :, 0] += torch.empty_like(x[:, :, 0]).uniform_(
        -0.5 * 0.0533 / GLOBAL_SCALE, 0.5 * 0.0533 / GLOBAL_SCALE)
    return x


def _model_input(name, x, image_bounds=None):
    if name != "vit":
        return x
    images = render_curve_image(x.detach().cpu().numpy(), bounds=image_bounds)
    return torch.as_tensor(images, dtype=torch.float32, device=x.device)


def _forward(name, model, x, image_bounds=None, case_names=None, furnaces=None):
    model_input = _model_input(name, x, image_bounds)
    output = model(model_input)
    logits, embedding = output
    return {"logits": logits, "embedding": embedding}


def _evaluate_deep(name, model, X, y, indices, cases, furnaces,
                   device, image_bounds):
    model.eval()
    predictions = np.empty(len(X), dtype=int)
    with torch.no_grad():
        for batch_idx in _case_batches(
                indices, cases, 32, np.random.default_rng(0), shuffle=False):
            x = torch.as_tensor(X[batch_idx], dtype=torch.float32, device=device)
            output = _forward(
                name, model, x, image_bounds, cases[batch_idx], furnaces[batch_idx])
            predictions[batch_idx] = output["logits"].argmax(1).cpu().numpy()
    return t1_metrics(y[indices], predictions[indices])["with_invalid"]["macro_f1"]


def _train_deep(name, X, y, indices, cases, furnaces, device, seed,
                epochs, val_indices=None, class_weights=None):
    seed_everything(seed)
    model = build_model(name, in_ch=X.shape[-1], n_points=X.shape[1]).to(device)
    weights = torch.as_tensor(
        class_weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = _warmup_cosine_scheduler(optimizer, epochs)
    rng = np.random.default_rng(seed)
    image_bounds = None
    if name == "vit":
        train_curve = X[indices, :, 0]
        image_bounds = (
            float(np.percentile(train_curve, 1)),
            float(np.percentile(train_curve, 99)),
        )

    best_score, best_epoch, stale = -1.0, epochs, 0
    best_state = None
    for epoch in range(epochs):
        model.train()
        for batch_idx in _case_batches(indices, cases, 32, rng, shuffle=True):
            x = torch.as_tensor(X[batch_idx], dtype=torch.float32, device=device)
            x = _augment(x)
            target = torch.as_tensor(y[batch_idx], dtype=torch.long, device=device)
            output = _forward(
                name, model, x, image_bounds, cases[batch_idx], furnaces[batch_idx])
            loss = F.cross_entropy(output["logits"], target, weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if val_indices is None:
            continue
        score = _evaluate_deep(
            name, model, X, y, val_indices, cases, furnaces,
            device, image_bounds)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch + 1, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 20:
                break

    if val_indices is not None and best_state is not None:
        model.load_state_dict(best_state)
        return best_epoch
    return model


def _warmup_cosine_scheduler(optimizer, epochs):
    warmup = min(5, epochs)

    def multiplier(epoch):
        if epoch < warmup:
            return float(epoch + 1) / max(warmup, 1)
        progress = (epoch - warmup) / max(epochs - warmup, 1)
        return 0.5 * (1.0 + np.cos(np.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _predict_deep(name, model, X, indices, cases, furnaces, device, train_X):
    model.eval()
    image_bounds = None
    if name == "vit":
        image_bounds = (
            float(np.percentile(train_X[:, :, 0], 1)),
            float(np.percentile(train_X[:, :, 0], 99)),
        )
    predictions = np.empty(len(X), dtype=int)
    with torch.no_grad():
        for batch_idx in _case_batches(
                indices, cases, 32, np.random.default_rng(0), shuffle=False):
            x = torch.as_tensor(X[batch_idx], dtype=torch.float32, device=device)
            output = _forward(
                name, model, x, image_bounds, cases[batch_idx], furnaces[batch_idx])
            predictions[batch_idx] = output["logits"].argmax(1).cpu().numpy()
    return predictions[indices]


def fit_predict_deep(name, data, train_idx, test_idx, seed, epochs, device):
    if name == "CoalCurve-ST":
        from coalcurve_st import fit_predict

        tree_features = data.get("_coalcurve_tree_features")
        if tree_features is None:
            from coalcurve_st import extract_tree_features

            tree_features = extract_tree_features(data)
        prediction, _ = fit_predict(
            data, train_idx, test_idx, seed, epochs, device,
            raw_tree_features=tree_features,
            raw_morphology=data.get("_coalcurve_morphology_features"))
        return prediction
    X, y = data["X"], data["y"]
    groups, cases, furnaces = data["groups"], data["cases"], data["furnaces"]
    inner_train, inner_val = grouped_folds(
        train_idx, groups, y, seed, n_splits=5)
    weights = class_balanced_weights(y[train_idx])
    best_epoch = _train_deep(
        name, X, y, inner_train, cases, furnaces, device, seed,
        epochs, val_indices=inner_val,
        class_weights=class_balanced_weights(y[inner_train]))
    final_model = _train_deep(
        name, X, y, train_idx, cases, furnaces, device, seed,
        best_epoch, class_weights=weights)
    return _predict_deep(
        name, final_model, X, test_idx, cases, furnaces, device, X[train_idx])


def fit_predict_classical(name, data, train_idx, test_idx, seed):
    X, y = data["X"], data["y"]
    if name == "rule_based":
        return rule_based_predict(X[test_idx])
    if name == "dtw_1nn":
        model = GpuDTW1NN().fit(X[train_idx], y[train_idx])
        return model.predict(X[test_idx])
    if name in ("minirocket", "multirocket_hydra"):
        kind = "minirocket" if name == "minirocket" else "multirocket_hydra"
        model = RocketClassifier(kind=kind, seed=seed)
        model.fit(X[train_idx], y[train_idx])
        return model.predict(X[test_idx])

    train_features = extract_features(X[train_idx])
    test_features = extract_features(X[test_idx])
    model = make_classical_model(name, seed)
    model.fit(train_features, y[train_idx])
    return model.predict(test_features)


def aggregate_predictions(predictions):
    stacked = np.stack(predictions, axis=0)
    result = []
    for column in stacked.T:
        result.append(majority_label(column))
    return np.asarray(result, dtype=int)


def _read_csv_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _merge_rows(existing_rows, new_rows, key_fields):
    merged = []
    seen = set()
    for row in existing_rows + new_rows:
        key = tuple(row[field] for field in key_fields)
        if key in seen:
            for idx in range(len(merged) - 1, -1, -1):
                if tuple(merged[idx][field] for field in key_fields) == key:
                    merged[idx] = row
                    break
        else:
            merged.append(row)
            seen.add(key)
    return merged


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("-inf")


def save_results(results, y_test, test_ids, models, seeds, probability_results=None,
                 append_output=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    summary_rows = []
    detail = {}
    aggregate = {}
    for name in models:
        predictions = [results[(name, seed)] for seed in seeds]
        if probability_results and name in probability_results:
            aggregate_pred = np.mean(
                [probability_results[name][seed] for seed in seeds], axis=0
            ).argmax(axis=1)
        else:
            aggregate_pred = aggregate_predictions(predictions)
        aggregate[name] = aggregate_pred
        per_seed = [
            t1_metrics(y_test, pred)["with_invalid"]["macro_f1"]
            for pred in predictions
        ]
        per_seed_without_invalid = [
            t1_metrics(y_test, pred)["without_invalid"]["macro_f1"]
            for pred in predictions
        ]
        ci = bootstrap_ci(y_test, aggregate_pred, seed=0)
        ci_without_invalid = bootstrap_ci(
            y_test, aggregate_pred, seed=0, exclude_invalid=True)
        aggregate_metrics = t1_metrics(y_test, aggregate_pred)
        summary_rows.append({
            "model": name,
            "macro_f1_mean": float(np.mean(per_seed)),
            "macro_f1_std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
            "macro_f1_ci95_low": ci[0],
            "macro_f1_ci95_high": ci[1],
            "macro_f1_without_invalid_mean": float(np.nanmean(per_seed_without_invalid)),
            "macro_f1_without_invalid_std": (
                float(np.nanstd(per_seed_without_invalid, ddof=1))
                if len(per_seed_without_invalid) > 1 else 0.0),
            "macro_f1_without_invalid_ci95_low": ci_without_invalid[0],
            "macro_f1_without_invalid_ci95_high": ci_without_invalid[1],
            "macro_f1_aggregate_prediction":
                aggregate_metrics["with_invalid"]["macro_f1"],
            "macro_f1_without_invalid_aggregate_prediction":
                aggregate_metrics["without_invalid"]["macro_f1"],
            "accuracy": aggregate_metrics["with_invalid"]["accuracy"],
            "balanced_accuracy": aggregate_metrics["with_invalid"]["balanced_acc"],
            "cohen_kappa": aggregate_metrics["with_invalid"]["kappa"],
            "reporting_basis": (
                "Native E2: five-seed mean/std; bootstrap CIs are for the "
                "aggregate prediction"),
        })
        detail[name] = {
            "per_seed_macro_f1": per_seed,
            "per_seed_macro_f1_without_invalid": per_seed_without_invalid,
            "aggregate_per_class_f1": aggregate_metrics["with_invalid"]["per_class_f1"],
            "aggregate_macro_f1":
                aggregate_metrics["with_invalid"]["macro_f1"],
            "aggregate_macro_f1_without_invalid":
                aggregate_metrics["without_invalid"]["macro_f1"],
            "aggregate_accuracy": aggregate_metrics["with_invalid"]["accuracy"],
        }

    summary_rows.sort(key=lambda row: row["macro_f1_mean"], reverse=True)
    baseline_rows = [
        row for row in summary_rows
        if row["model"] != "CoalCurve-ST"]
    best_baseline = baseline_rows[0]["model"] if baseline_rows else None
    comparison_rows = []
    for name in models:
        test = (mcnemar(y_test, aggregate[name], aggregate[best_baseline])
                if best_baseline else
                {"b01": "", "b10": "", "chi2": "", "p": ""})
        comparison_rows.append({
            "model": name,
            "reference_baseline": best_baseline or "",
            **test,
        })
    per_class_rows = []
    for name, values in detail.items():
        for class_name, score in zip(
                CLASS_ORDER, values["aggregate_per_class_f1"]):
            per_class_rows.append({
                "model": name, "class": class_name, "f1": score,
            })
    confusion_rows = []
    for name, pred in aggregate.items():
        confusion = t1_metrics(y_test, pred)["with_invalid"]["confusion"]
        for true_index, true_class in enumerate(CLASS_ORDER):
            row = {"model": name, "true_class": true_class}
            row.update({
                "predicted_" + predicted_class: int(confusion[true_index, pred_index])
                for pred_index, predicted_class in enumerate(CLASS_ORDER)
            })
            confusion_rows.append(row)

    summary_path = os.path.join(OUT_DIR, "table2_main_results.csv")
    per_class_path = os.path.join(OUT_DIR, "table2_per_class_f1.csv")
    mcnemar_path = os.path.join(OUT_DIR, "table2_mcnemar.csv")
    confusion_path = os.path.join(OUT_DIR, "table2_confusion_matrices.csv")
    details_path = os.path.join(OUT_DIR, "table2_details.json")
    prediction_path = os.path.join(OUT_DIR, "table2_test_predictions.csv")

    if append_output:
        summary_existing = _read_csv_rows(summary_path)
        if summary_existing:
            summary_rows = _merge_rows(summary_existing, summary_rows, ("model",))

        per_class_existing = _read_csv_rows(per_class_path)
        if per_class_existing:
            per_class_rows = _merge_rows(
                per_class_existing, per_class_rows, ("model", "class"))

        mcnemar_existing = _read_csv_rows(mcnemar_path)
        if mcnemar_existing:
            comparison_rows = _merge_rows(
                mcnemar_existing, comparison_rows, ("model",))

        confusion_existing = _read_csv_rows(confusion_path)
        if confusion_existing:
            confusion_rows = _merge_rows(
                confusion_existing, confusion_rows, ("model", "true_class"))

        if os.path.exists(details_path):
            with open(details_path, encoding="utf-8") as fh:
                details_existing = json.load(fh)
            details_existing.update(detail)
            detail = details_existing
        summary_rows.sort(key=lambda row: _as_float(row["macro_f1_mean"]),
                          reverse=True)

    with open(summary_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    for filename, rows in (
            ("table2_per_class_f1.csv", per_class_rows),
            ("table2_mcnemar.csv", comparison_rows),
            ("table2_confusion_matrices.csv", confusion_rows)):
        with open(os.path.join(OUT_DIR, filename), "w", newline="",
                  encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with open(details_path, "w", encoding="utf-8") as fh:
        json.dump(detail, fh, indent=2)

    prediction_rows = []
    for i, row_id in enumerate(test_ids):
        row = {"row_id": int(row_id), "true_label": CLASS_ORDER[int(y_test[i])]}
        row.update({name: CLASS_ORDER[int(aggregate[name][i])]
                    for name in models})
        prediction_rows.append(row)

    if append_output and os.path.exists(prediction_path):
        existing_rows = _read_csv_rows(prediction_path)
        existing_model_cols = []
        if existing_rows:
            existing_model_cols = [
                column for column in existing_rows[0].keys()
                if column not in ("row_id", "true_label")]
        merged = {}
        for row in existing_rows:
            row_id = int(row["row_id"])
            merged[row_id] = {"row_id": row_id, "true_label": row["true_label"]}
            for column in existing_model_cols:
                merged[row_id][column] = row.get(column, "")
        for row in prediction_rows:
            row_id = int(row["row_id"])
            merged.setdefault(
                row_id, {"row_id": row_id, "true_label": row["true_label"]})
            merged[row_id]["true_label"] = row["true_label"]
            for name in models:
                merged[row_id][name] = row[name]
        model_columns = existing_model_cols + [
            name for name in models if name not in existing_model_cols]
        ordered_rows = [merged[int(row_id)] for row_id in test_ids]
        with open(prediction_path, "w", newline="", encoding="utf-8") as fh:
            fieldnames = ["row_id", "true_label"] + model_columns
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(ordered_rows)
    else:
        with open(prediction_path, "w", newline="", encoding="utf-8") as fh:
            fieldnames = ["row_id", "true_label"] + list(models)
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(prediction_rows)
    return summary_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=BASELINE_MODELS,
        default=list(BASELINE_MODELS),
        help="Models to run; optional boosting libraries are skipped if unavailable")
    parser.add_argument("--epochs", type=int, default=150,
                        help="Maximum deep-model fine-tuning epochs")
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=list(SEEDS),
        help="Subset of seeds to run (defaults to all five: 42 43 44 45 46)")
    parser.add_argument("--device", default=None,
                        help="Torch device; defaults to CUDA when available")
    parser.add_argument(
        "--append-output", action="store_true",
        help=("Append/merge model outputs into existing table2_* files in "
              "experiment/e2_output instead of overwriting them"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required because E2 is configured to run all models on the GPU")
    if args.device is not None and not args.device.startswith("cuda"):
        parser.error("E2 is configured for GPU-only execution; --device must be CUDA")
    invalid_seeds = sorted(set(args.seeds) - set(SEEDS))
    if invalid_seeds:
        parser.error("Unsupported seed(s): %s. Allowed seeds: %s"
                     % (invalid_seeds, SEEDS))
    selected_seeds = list(dict.fromkeys(args.seeds))
    models = available_models(args.models)
    if not models:
        raise RuntimeError("No requested models can be run")

    print("Loading the official train/test split")
    data = load_dataset()
    train_idx = np.flatnonzero(data["splits"] == "train")
    test_idx = np.flatnonzero(data["splits"] == "test")
    y_test = data["y"][test_idx]
    test_ids = data["ids"][test_idx]
    device = torch.device(args.device or "cuda")
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_device(device_index)
    print("Usable curves: %d train, %d test; device: %s"
          % (len(train_idx), len(test_idx), device))

    results = {}
    probability_results = {}
    if "CoalCurve-ST" in models:
        from coalcurve_st import (
            extract_tree_features, extract_morphology_features,
        )

        data["_coalcurve_tree_features"] = extract_tree_features(data)
        data["_coalcurve_morphology_features"] = (
            extract_morphology_features(data["X"][:, :, 0]))
    for model_name in models:
        print("Running model: %s" % model_name)
        for seed in selected_seeds:
            if model_name == "CoalCurve-ST":
                from coalcurve_st import fit_predict_seed

                fitted = fit_predict_seed(
                    data, train_idx, test_idx, seed, args.epochs, device,
                    raw_tree_features=data["_coalcurve_tree_features"],
                    raw_morphology=data["_coalcurve_morphology_features"])
                probability_results.setdefault(model_name, {})[seed] = (
                    fitted["probabilities"])
                prediction = fitted["probabilities"].argmax(axis=1)
            elif model_name in DEEP_MODELS:
                prediction = fit_predict_deep(
                    model_name, data, train_idx, test_idx, seed, args.epochs,
                    device)
            else:
                prediction = fit_predict_classical(
                    model_name, data, train_idx, test_idx, seed)
            results[(model_name, seed)] = prediction
            score = t1_metrics(y_test, prediction)["with_invalid"]["macro_f1"]
            print("  seed %d: test macro-F1 %.4f" % (seed, score))
            # print("  seed %d: test prediction %s" % (seed, prediction))

    rows = save_results(
        results, y_test, test_ids, models, selected_seeds, probability_results,
        append_output=args.append_output)
    print("E2 results written to %s" % OUT_DIR)
    print("Best model by mean test macro-F1: %s (%.4f)"
          % (rows[0]["model"], float(rows[0]["macro_f1_mean"])))


if __name__ == "__main__":
    main()
