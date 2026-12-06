#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run component ablations for CoalCurve-ST.

From the repository root:
    python experiment/e5/run_e5.py

All model selection is confined to SampleNumber-grouped folds of the official
training split. The official test split is used only for final evaluation.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
E2_DIR = os.path.join(os.path.dirname(HERE), "e2")
ST_DIR = os.path.join(os.path.dirname(HERE), "CoalCurve-ST")
for path in (HERE, E2_DIR, ST_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from common import CLASS_ORDER, N_CLASSES, OUT_DIR, SEEDS, bootstrap_ci, t1_metrics
from features import extract_features
from training_utils import extract_morphology_features, load_dataset
from coalcurve_st import extract_tree_features, fit_predict_seed

RESULT_DIR = os.path.join(os.path.dirname(OUT_DIR), "e5_output")
VARIANTS = (
    "CoalCurve-ST",
    "sequence_only",
    "xgboost_only",
    "fixed_weight_fusion",
    "handcrafted_xgboost_only",
)


def _write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty result table: %s" % path)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fit_variant(variant, data, tree_features, raw_morphology,
                 train_indices, test_indices, seed, epochs, device):
    modes = {
        "CoalCurve-ST": ("fusion", True, 0.05),
        "sequence_only": ("sequence_only", False, 0.05),
        "xgboost_only": ("xgboost_only", False, 0.05),
        "fixed_weight_fusion": ("fusion", False, 0.05),
        "handcrafted_xgboost_only": ("xgboost_only", False, 0.05),
    }
    if variant not in modes:
        raise ValueError("Unknown CoalCurve-ST ablation: %s" % variant)
    mode, select_weight, tree_weight = modes[variant]
    descriptors = (
        extract_features(data["X"])
        if variant == "handcrafted_xgboost_only" else tree_features)
    result = fit_predict_seed(
        data, train_indices, test_indices, seed, epochs, device,
        mode=mode,
        raw_tree_features=descriptors,
        raw_morphology=raw_morphology if mode != "xgboost_only" else None,
        tree_weight=tree_weight,
        select_tree_weight=select_weight,
    )
    return result


def _save_results(results, labels, ids, seeds):
    summary = []
    per_seed = []
    per_class = []
    confusion = []
    predictions = []
    for variant, by_seed in results.items():
        probabilities = np.mean(
            np.stack([by_seed[seed]["probabilities"] for seed in seeds]), axis=0)
        ensemble = probabilities.argmax(axis=1)
        ensemble_metrics = t1_metrics(labels, ensemble)["with_invalid"]
        ci = bootstrap_ci(labels, ensemble, seed=0)
        seed_metrics = [
            t1_metrics(labels, by_seed[seed]["probabilities"].argmax(axis=1))
            ["with_invalid"]
            for seed in seeds
        ]
        summary.append({
            "variant": variant,
            "n_test_curves": len(labels),
            "macro_f1_mean": float(np.mean([m["macro_f1"] for m in seed_metrics])),
            "macro_f1_std": float(np.std(
                [m["macro_f1"] for m in seed_metrics], ddof=1))
                if len(seed_metrics) > 1 else 0.0,
            "macro_f1_ensemble_ci95_low": ci[0],
            "macro_f1_ensemble_ci95_high": ci[1],
            "ensemble_macro_f1": ensemble_metrics["macro_f1"],
            "accuracy_mean": float(np.mean([m["accuracy"] for m in seed_metrics])),
            "ensemble_accuracy": ensemble_metrics["accuracy"],
            "selected_tree_weight_mean": (
                float(np.mean([
                    by_seed[seed]["tree_weight"] for seed in seeds]))
                if variant == "CoalCurve-ST" else
                0.05 if variant == "fixed_weight_fusion" else ""),
        })
        for seed, metrics in zip(seeds, seed_metrics):
            fitted = by_seed[seed]
            per_seed.append({
                "variant": variant,
                "seed": seed,
                "best_epoch": fitted["best_epoch"],
                "xgboost_rounds": fitted["xgboost_rounds"],
                "validation_score": fitted["validation_score"],
                "tree_weight": fitted["tree_weight"],
                "test_macro_f1": metrics["macro_f1"],
                "test_accuracy": metrics["accuracy"],
            })
        for class_index, class_name in enumerate(CLASS_ORDER):
            per_class.append({
                "variant": variant,
                "class": class_name,
                "ensemble_f1": ensemble_metrics["per_class_f1"][class_index],
            })
        for true_index, true_class in enumerate(CLASS_ORDER):
            row = {"variant": variant, "true_class": true_class}
            row.update({
                "predicted_" + CLASS_ORDER[predicted_index]: int(
                    ensemble_metrics["confusion"][true_index, predicted_index])
                for predicted_index in range(N_CLASSES)
            })
            confusion.append(row)
        for index, row_id in enumerate(ids):
            row = {
                "variant": variant,
                "row_id": int(row_id),
                "true_label": CLASS_ORDER[int(labels[index])],
                "ensemble_prediction": CLASS_ORDER[int(ensemble[index])],
            }
            row.update({
                "seed_%d" % seed: CLASS_ORDER[int(
                    by_seed[seed]["probabilities"][index].argmax())]
                for seed in seeds
            })
            predictions.append(row)

    os.makedirs(RESULT_DIR, exist_ok=True)
    _write_csv(os.path.join(RESULT_DIR, "table5_main_results.csv"), summary)
    _write_csv(os.path.join(RESULT_DIR, "table5_per_seed.csv"), per_seed)
    _write_csv(os.path.join(RESULT_DIR, "table5_per_class_f1.csv"), per_class)
    _write_csv(
        os.path.join(RESULT_DIR, "table5_confusion_matrices.csv"), confusion)
    _write_csv(
        os.path.join(RESULT_DIR, "table5_test_predictions.csv"), predictions)


def run_e5(epochs, device, seeds, variants):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for E5")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("E5 requires a CUDA device")
    torch.cuda.set_device(
        device.index if device.index is not None else torch.cuda.current_device())
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    data = load_dataset()
    train_indices = np.flatnonzero(data["splits"] == "train")
    test_indices = np.flatnonzero(data["splits"] == "test")
    tree_features = extract_tree_features(data)
    raw_morphology = extract_morphology_features(data["X"][:, :, 0])
    results = {}
    for variant in variants:
        print("Running CoalCurve-ST ablation: %s" % variant, flush=True)
        results[variant] = {}
        for seed in seeds:
            fitted = _fit_variant(
                variant, data, tree_features, raw_morphology,
                train_indices, test_indices, seed, epochs, device)
            results[variant][seed] = {
                key: fitted[key] for key in (
                    "probabilities", "best_epoch", "xgboost_rounds",
                    "validation_score", "tree_weight")
            }
            score = t1_metrics(
                data["y"][test_indices],
                fitted["probabilities"].argmax(axis=1))["with_invalid"]
            print(
                "  seed %d: test accuracy %.4f; test macro-F1 %.4f"
                % (seed, score["accuracy"], score["macro_f1"]), flush=True)
            del fitted
    _save_results(
        results, data["y"][test_indices], data["ids"][test_indices], seeds)
    print("E5 CoalCurve-ST ablation results written to %s" % RESULT_DIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not args.seeds or any(seed not in SEEDS for seed in args.seeds):
        parser.error("Seeds must be a non-empty subset of %s" % SEEDS)
    if len(set(args.variants)) != len(args.variants):
        parser.error("Ablation variants must be unique")
    run_e5(args.epochs, args.device, args.seeds, args.variants)


if __name__ == "__main__":
    main()
