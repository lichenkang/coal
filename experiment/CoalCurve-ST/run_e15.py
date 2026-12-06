#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train a leakage-controlled sequence + XGBoost probability ensemble.

The validation-only blend weight is selected from grouped out-of-fold
predictions on the official training split. The official test split is used
only once for final evaluation.
"""
import argparse
import csv
import os
import sys

import cupy as cp
import numpy as np
import torch
import torch.nn.functional as F
import xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))
E2_DIR = os.path.join(os.path.dirname(HERE), "e2")
E8_DIR = os.path.join(os.path.dirname(HERE), "e8")
for path in (HERE, E8_DIR, E2_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from common import CLASS_ORDER, N_CLASSES, SEEDS, bootstrap_ci, t1_metrics
from features import extract_features
from training_utils import (
    augment_curves as _augment_curves,
    make_class_weights as _make_class_weights,
    prepare_sequence_inputs, case_batches,
    grouped_train_validation_split, load_dataset, seed_everything,
)
from coalcurve_st import CoalCurveSequence

RESULT_DIR = HERE
MAX_BOOST_ROUNDS = 800
EARLY_STOPPING_ROUNDS = 50


def _tree_features(data):
    return np.concatenate((
        extract_features(data["X"]),
        extract_morphology_features(data["X"][:, :, 0]),
    ), axis=1).astype(np.float32)


def _xgb_params(seed, max_depth=5):
    return {
        "tree_method": "hist",
        "device": "cuda",
        "objective": "multi:softprob",
        "num_class": N_CLASSES,
        "max_depth": max_depth,
        "min_child_weight": 2,
        "eta": 0.04,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 2.0,
        "eval_metric": "mlogloss",
        "seed": int(seed),
    }


def _xgb_fit_predict(features, labels, train_indices, predict_indices, seed,
                     validation_indices=None, rounds=None):
    train = xgb.DMatrix(
        cp.asarray(features[train_indices], dtype=cp.float32),
        label=cp.asarray(labels[train_indices], dtype=cp.float32))
    predict = xgb.DMatrix(
        cp.asarray(features[predict_indices], dtype=cp.float32))
    if validation_indices is None:
        if rounds is None or rounds < 1:
            raise ValueError("A positive round count is required for final fit")
        model = xgb.train(
            _xgb_params(seed), train, num_boost_round=int(rounds),
            verbose_eval=False)
        probabilities = model.predict(predict)
        return cp.asnumpy(probabilities), int(rounds)

    validation = xgb.DMatrix(
        cp.asarray(features[validation_indices], dtype=cp.float32),
        label=cp.asarray(labels[validation_indices], dtype=cp.float32))
    model = xgb.train(
        _xgb_params(seed), train, num_boost_round=MAX_BOOST_ROUNDS,
        evals=[(validation, "validation")],
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        verbose_eval=False)
    best_rounds = int(model.best_iteration) + 1
    probabilities = model.predict(predict, iteration_range=(0, best_rounds))
    return cp.asnumpy(probabilities), best_rounds


def _sequence_probabilities(model, curves, indices, device):
    model.eval()
    probabilities = np.empty((len(indices), N_CLASSES), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            batch_indices = indices[start:start + 128]
            x = torch.as_tensor(curves[batch_indices], device=device)
            probabilities[start:start + len(batch_indices)] = (
                model(x).softmax(dim=1).cpu().numpy())
    return probabilities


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
            target = torch.as_tensor(
                labels[batch_indices], dtype=torch.long, device=device)
            noise_bound = 0.5 * 0.0533 / 10.0 / displacement_scale
            x = _augment_curves(x, noise_bound)
            logits = model(x)
            loss = F.cross_entropy(
                logits, target, weight=weights, label_smoothing=0.02)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        if validation_indices is None:
            continue
        probabilities = _sequence_probabilities(
            model, curves, validation_indices, device)
        prediction = probabilities.argmax(axis=1)
        score = t1_metrics(
            labels[validation_indices], prediction
        )["with_invalid"]["macro_f1"]
        if score > best_score:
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


def _blend_score(y_true, tree_probs, sequence_probs, tree_weight):
    probabilities = (
        tree_weight * tree_probs + (1.0 - tree_weight) * sequence_probs)
    return t1_metrics(
        y_true, probabilities.argmax(axis=1))["with_invalid"]


def _select_blend(y_true, tree_probs, sequence_probs):
    candidates = []
    for tree_weight in np.linspace(0.0, 1.0, 21):
        metrics = _blend_score(
            y_true, tree_probs, sequence_probs, float(tree_weight))
        candidates.append((
            metrics["macro_f1"], metrics["accuracy"],
            -abs(float(tree_weight) - 0.5), float(tree_weight)))
    return max(candidates)[-1]


def _write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty result table: %s" % path)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not args.seeds or any(seed not in SEEDS for seed in args.seeds):
        parser.error("Seeds must be a non-empty subset of %s" % SEEDS)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for E15")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("E15 requires a CUDA device")
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device())
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)

    os.makedirs(RESULT_DIR, exist_ok=True)
    data = load_dataset()
    train_indices = np.flatnonzero(data["splits"] == "train")
    test_indices = np.flatnonzero(data["splits"] == "test")
    labels = data["y"]
    print("Extracting XGBoost curve descriptors", flush=True)
    tree_features = _tree_features(data)
    validation_labels = []
    validation_tree_probs = []
    validation_sequence_probs = []
    fitted_epochs = {}
    fitted_rounds = {}
    for seed in args.seeds:
        inner_train, inner_validation = grouped_train_validation_split(
            train_indices, data["groups"], labels, seed)
        print(
            "Generating grouped validation predictions for seed %d" % seed,
            flush=True)
        tree_prob, rounds = _xgb_fit_predict(
            tree_features, labels, inner_train, inner_validation, seed,
            validation_indices=inner_validation)
        curves, scale = prepare_sequence_inputs(data, inner_train)
        sequence_model, best_epoch, _ = _train_sequence(
            curves, labels, data["cases"], inner_train, seed,
            args.epochs, device, scale, validation_indices=inner_validation)
        sequence_prob = _sequence_probabilities(
            sequence_model, curves, inner_validation, device)
        validation_labels.append(labels[inner_validation])
        validation_tree_probs.append(tree_prob)
        validation_sequence_probs.append(sequence_prob)
        fitted_epochs[seed] = best_epoch
        fitted_rounds[seed] = rounds
        print(
            "  selected sequence epoch %d; XGBoost rounds %d"
            % (best_epoch, rounds), flush=True)

    y_validation = np.concatenate(validation_labels)
    tree_validation = np.concatenate(validation_tree_probs)
    sequence_validation = np.concatenate(validation_sequence_probs)
    tree_weight = _select_blend(
        y_validation, tree_validation, sequence_validation)
    validation_metrics = _blend_score(
        y_validation, tree_validation, sequence_validation, tree_weight)
    print(
        "Training-fold blend: XGBoost %.2f, sequence %.2f; "
        "validation accuracy %.4f, Macro-F1 %.4f"
        % (tree_weight, 1.0 - tree_weight,
           validation_metrics["accuracy"], validation_metrics["macro_f1"]),
        flush=True)

    tree_test_probs = []
    sequence_test_probs = []
    per_seed = []
    for seed in args.seeds:
        tree_prob, _ = _xgb_fit_predict(
            tree_features, labels, train_indices, test_indices, seed,
            rounds=fitted_rounds[seed])
        curves, scale = prepare_sequence_inputs(data, train_indices)
        sequence_model = _train_sequence(
            curves, labels, data["cases"], train_indices,
            seed, fitted_epochs[seed], device, scale)
        sequence_prob = _sequence_probabilities(
            sequence_model, curves, test_indices, device)
        tree_test_probs.append(tree_prob)
        sequence_test_probs.append(sequence_prob)
        tree_prediction = tree_prob.argmax(axis=1)
        sequence_prediction = sequence_prob.argmax(axis=1)
        y_test = labels[test_indices]
        tree_metrics = t1_metrics(y_test, tree_prediction)["with_invalid"]
        sequence_metrics = t1_metrics(y_test, sequence_prediction)["with_invalid"]
        per_seed.append({
            "seed": seed,
            "sequence_best_epoch": fitted_epochs[seed],
            "xgboost_rounds": fitted_rounds[seed],
            "tree_test_accuracy": tree_metrics["accuracy"],
            "tree_test_macro_f1": tree_metrics["macro_f1"],
            "sequence_test_accuracy": sequence_metrics["accuracy"],
            "sequence_test_macro_f1": sequence_metrics["macro_f1"],
        })
        print(
            "Test seed %d: tree acc %.4f/F1 %.4f; "
            "sequence acc %.4f/F1 %.4f"
            % (seed, tree_metrics["accuracy"], tree_metrics["macro_f1"],
               sequence_metrics["accuracy"], sequence_metrics["macro_f1"]),
            flush=True)

    tree_mean = np.mean(tree_test_probs, axis=0)
    sequence_mean = np.mean(sequence_test_probs, axis=0)
    final_probs = tree_weight * tree_mean + (1.0 - tree_weight) * sequence_mean
    final_prediction = final_probs.argmax(axis=1)
    metrics = t1_metrics(labels[test_indices], final_prediction)["with_invalid"]
    ci = bootstrap_ci(labels[test_indices], final_prediction, seed=0)
    summary = [{
        "model": "grouped_oof_xgboost_sequence_blend",
        "n_test_curves": len(test_indices),
        "tree_weight": tree_weight,
        "sequence_weight": 1.0 - tree_weight,
        "validation_accuracy": validation_metrics["accuracy"],
        "validation_macro_f1": validation_metrics["macro_f1"],
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
        "test_macro_f1_ci95_low": ci[0],
        "test_macro_f1_ci95_high": ci[1],
    }]
    prediction_rows = [{
        "row_id": int(data["ids"][dataset_index]),
        "true_label": CLASS_ORDER[int(labels[dataset_index])],
        "tree_prediction": CLASS_ORDER[int(tree_mean[row].argmax())],
        "sequence_prediction": CLASS_ORDER[int(sequence_mean[row].argmax())],
        "ensemble_prediction": CLASS_ORDER[int(final_prediction[row])],
    } for row, dataset_index in enumerate(test_indices)]
    _write_csv(os.path.join(RESULT_DIR, "table15_main_results.csv"), summary)
    _write_csv(os.path.join(RESULT_DIR, "table15_per_seed.csv"), per_seed)
    _write_csv(
        os.path.join(RESULT_DIR, "table15_test_predictions.csv"),
        prediction_rows)
    print("E15 results written to %s" % RESULT_DIR)


if __name__ == "__main__":
    main()
