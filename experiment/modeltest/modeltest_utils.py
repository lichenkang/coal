#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared E2-compliant data, training, and reporting helpers for model tests."""
import csv
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
E2_DIR = os.path.join(ROOT, "experiment", "e2")
if E2_DIR not in sys.path:
    sys.path.insert(0, E2_DIR)

from common import (  # noqa: E402
    CLASS_ORDER, N_CLASSES, OUT_DIR, SEEDS, bootstrap_ci, t1_metrics,
)
from training_utils import (  # noqa: E402
    augment_curves, case_batches, grouped_train_validation_split,
    load_dataset, prepare_sequence_inputs, seed_everything,
)

MODELTEST_OUT_DIR = os.environ.get(
    "COAL_MODELTEST_OUT_DIR", os.path.join(HERE, "output"))


def load_e2_dataset():
    data = load_dataset()
    train_indices = np.flatnonzero(data["splits"] == "train")
    test_indices = np.flatnonzero(data["splits"] == "test")
    if len(data["X"]) != 4569 or len(train_indices) != 3769 or len(test_indices) != 800:
        raise ValueError(
            "Expected the complete E2 cohort (4,569 total; 3,769 train; "
            "800 test), received %d total; %d train; %d test"
            % (len(data["X"]), len(train_indices), len(test_indices)))
    return data, train_indices, test_indices


def validate_seeds(parser, seeds):
    invalid = sorted(set(seeds) - set(SEEDS))
    if invalid:
        parser.error("Unsupported seed(s): %s. Allowed seeds: %s"
                     % (invalid, SEEDS))
    return list(dict.fromkeys(seeds))


def device_from_arg(device_arg):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for these model tests")
    if device_arg and not device_arg.startswith("cuda"):
        raise ValueError("--device must select a CUDA device")
    device = torch.device(device_arg or "cuda")
    torch.cuda.set_device(
        device.index if device.index is not None else torch.cuda.current_device())
    return device


def _sequence_predictions(model, curves, indices, cases, device):
    model.eval()
    predictions = np.empty(len(curves), dtype=np.int64)
    with torch.no_grad():
        for batch_indices in case_batches(
                indices, cases, 32, np.random.default_rng(0), shuffle=False):
            x = torch.as_tensor(curves[batch_indices], device=device)
            predictions[batch_indices] = model(x).argmax(1).cpu().numpy()
    return predictions[indices]


def fit_sequence_model(model, curves, labels, cases, train_indices, epochs,
                       seed, device, displacement_scale,
                       validation_indices=None, patience=20):
    """Fit one neural candidate, optionally selecting epochs on grouped validation."""
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    labels_tensor = torch.as_tensor(labels, dtype=torch.long, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=7e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1))
    best_epoch, best_score, stale, best_state = epochs, -1.0, 0, None

    for epoch in range(epochs):
        model.train()
        for batch_indices in case_batches(
                train_indices, cases, 32, rng, shuffle=True):
            x = torch.as_tensor(curves[batch_indices], device=device)
            noise_bound = 0.5 * 0.0533 / 10.0 / displacement_scale
            x = augment_curves(x, noise_bound)
            target = labels_tensor[batch_indices]
            logits = model(x)
            loss = F.cross_entropy(logits, target, label_smoothing=0.02)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if validation_indices is None:
            continue
        validation_predictions = _sequence_predictions(
            model, curves, validation_indices, cases, device)
        score = t1_metrics(
            labels[validation_indices], validation_predictions
        )["with_invalid"]["macro_f1"]
        if score > best_score:
            best_score, best_epoch, stale = float(score), epoch + 1, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= patience:
                break

    if validation_indices is not None and best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_score


def run_sequence_candidate(data, train_indices, test_indices, model_factory,
                           epochs, seeds, device, model_name):
    predictions_by_seed = {}
    output_dir = os.path.join(MODELTEST_OUT_DIR, model_name)
    weight_dir = os.path.join(output_dir, "weights")
    os.makedirs(weight_dir, exist_ok=True)
    for seed in seeds:
        print("Seed %d: grouped training/validation split" % seed, flush=True)
        inner_train, inner_validation = grouped_train_validation_split(
            train_indices, data["groups"], data["y"], seed)
        fold_curves, fold_scale = prepare_sequence_inputs(data, inner_train)
        model, best_epoch, val_score = fit_sequence_model(
            model_factory().to(device), fold_curves, data["y"], data["cases"],
            inner_train, epochs, seed, device, fold_scale,
            validation_indices=inner_validation)

        final_curves, final_scale = prepare_sequence_inputs(data, train_indices)
        final_model, _, _ = fit_sequence_model(
            model_factory().to(device), final_curves, data["y"],
            data["cases"], train_indices, best_epoch, seed, device,
            final_scale)
        predictions = _sequence_predictions(
            final_model, final_curves, test_indices, data["cases"], device)
        score = t1_metrics(
            data["y"][test_indices], predictions
        )["with_invalid"]["macro_f1"]
        print(
            "Seed %d: best_epoch=%d validation_macro_f1=%.4f "
            "test_macro_f1=%.4f" % (seed, best_epoch, val_score, score),
            flush=True)
        predictions_by_seed[seed] = predictions
        torch.save(
            final_model.state_dict(),
            os.path.join(weight_dir, "seed_%d.pt" % seed))
    save_results(
        model_name, predictions_by_seed, data["y"][test_indices],
        data["ids"][test_indices])


def save_results(model_name, predictions_by_seed, y_true, row_ids):
    if not predictions_by_seed:
        raise ValueError("Cannot save results without seed predictions")
    seeds = sorted(predictions_by_seed)
    per_seed_metrics = {
        seed: t1_metrics(y_true, predictions_by_seed[seed])
        for seed in seeds
    }
    aggregate = np.stack(
        [predictions_by_seed[seed] for seed in seeds]).T
    aggregate_predictions = np.asarray([
        np.bincount(row, minlength=N_CLASSES).argmax() for row in aggregate
    ])
    metrics = t1_metrics(y_true, aggregate_predictions)
    ci = bootstrap_ci(y_true, aggregate_predictions, seed=0)
    without_invalid_ci = bootstrap_ci(
        y_true, aggregate_predictions, seed=0, exclude_invalid=True)
    per_seed_f1 = [
        per_seed_metrics[seed]["with_invalid"]["macro_f1"] for seed in seeds
    ]
    per_seed_f1_without_invalid = [
        per_seed_metrics[seed]["without_invalid"]["macro_f1"] for seed in seeds
    ]

    output_dir = os.path.join(MODELTEST_OUT_DIR, model_name)
    os.makedirs(output_dir, exist_ok=True)
    summary = {
        "model": model_name,
        "seeds": seeds,
        "macro_f1_mean": float(np.mean(per_seed_f1)),
        "macro_f1_std": (
            float(np.std(per_seed_f1, ddof=1)) if len(seeds) > 1 else 0.0),
        "macro_f1_ci95_low": ci[0],
        "macro_f1_ci95_high": ci[1],
        "macro_f1_without_invalid_mean": float(
            np.mean(per_seed_f1_without_invalid)),
        "macro_f1_without_invalid_std": (
            float(np.std(per_seed_f1_without_invalid, ddof=1))
            if len(seeds) > 1 else 0.0),
        "macro_f1_without_invalid_ci95_low": without_invalid_ci[0],
        "macro_f1_without_invalid_ci95_high": without_invalid_ci[1],
        "macro_f1_aggregate_prediction":
            metrics["with_invalid"]["macro_f1"],
        "macro_f1_without_invalid_aggregate_prediction":
            metrics["without_invalid"]["macro_f1"],
        "accuracy": metrics["with_invalid"]["accuracy"],
        "balanced_accuracy": metrics["with_invalid"]["balanced_acc"],
        "cohen_kappa": metrics["with_invalid"]["kappa"],
        "reporting_basis": (
            "Five-seed mean/std; bootstrap CIs are for the aggregate "
            "prediction"),
    }
    _write_csv(
        os.path.join(output_dir, "main_results.csv"), [summary],
        list(summary))
    per_seed_rows = []
    for seed in seeds:
        seed_metrics = per_seed_metrics[seed]
        per_seed_rows.append({
            "seed": seed,
            "test_macro_f1":
                seed_metrics["with_invalid"]["macro_f1"],
            "test_macro_f1_without_invalid":
                seed_metrics["without_invalid"]["macro_f1"],
        })
    _write_csv(
        os.path.join(output_dir, "per_seed_results.csv"), per_seed_rows,
        list(per_seed_rows[0]))
    per_class_rows = [{
        "class": class_name,
        "f1": float(score),
    } for class_name, score in zip(
        CLASS_ORDER, metrics["with_invalid"]["per_class_f1"])]
    _write_csv(
        os.path.join(output_dir, "per_class_f1.csv"), per_class_rows,
        ["class", "f1"])
    confusion_rows = []
    confusion = metrics["with_invalid"]["confusion"]
    for true_index, true_class in enumerate(CLASS_ORDER):
        row = {"true_class": true_class}
        row.update({
            "predicted_" + class_name: int(confusion[true_index, pred_index])
            for pred_index, class_name in enumerate(CLASS_ORDER)
        })
        confusion_rows.append(row)
    _write_csv(
        os.path.join(output_dir, "confusion_matrix.csv"), confusion_rows,
        list(confusion_rows[0]))
    with open(os.path.join(output_dir, "details.json"), "w",
              encoding="utf-8") as fh:
        json.dump({
            "model": model_name,
            "per_seed_macro_f1": per_seed_f1,
            "per_seed_macro_f1_without_invalid": per_seed_f1_without_invalid,
            "aggregate_per_class_f1":
                metrics["with_invalid"]["per_class_f1"],
            "aggregate_macro_f1": metrics["with_invalid"]["macro_f1"],
            "aggregate_macro_f1_without_invalid":
                metrics["without_invalid"]["macro_f1"],
            "aggregate_accuracy": metrics["with_invalid"]["accuracy"],
        }, fh, indent=2)
    prediction_rows = []
    for index, row_id in enumerate(row_ids):
        row = {
            "row_id": int(row_id),
            "true_label": CLASS_ORDER[int(y_true[index])],
            "predicted_label": CLASS_ORDER[int(aggregate_predictions[index])],
        }
        row.update({
            "seed_%d_prediction" % seed:
                CLASS_ORDER[int(predictions_by_seed[seed][index])]
            for seed in seeds
        })
        prediction_rows.append(row)
    _write_csv(
        os.path.join(output_dir, "test_predictions.csv"),
        prediction_rows, list(prediction_rows[0]))


def _write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
