#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run E8 CoalCurve-ST label-efficiency experiments on the official split.

From the repository root:
    python experiment/e8/run_e8.py

The comparison trains the CoalCurve-ST sequence branch, XGBoost branch, and
validation-selected probability fusion with 10%, 25%, 50%, and 100% of the
official training SampleNumber groups. The test split is evaluation-only.
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
E2_DIR = os.path.join(os.path.dirname(HERE), "e2")
ST_DIR = os.path.join(os.path.dirname(HERE), "CoalCurve-ST")
for path in (E2_DIR, ST_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import run_e2 as e2  # noqa: E402
from common import (  # noqa: E402
    CLASS_ORDER, N_CLASSES, OUT_DIR, ROOT, SEEDS, bootstrap_ci, t1_metrics,
)
from training_utils import (  # noqa: E402
    extract_morphology_features, load_dataset,
)
from coalcurve_st import extract_tree_features, fit_predict_seed  # noqa: E402

RESULT_DIR = os.path.join(os.path.dirname(OUT_DIR), "e8_output")
LABEL_FRACTIONS = (0.10, 0.25, 0.50, 1.00)
MODEL_VARIANTS = ("sequence_only", "xgboost_only", "CoalCurve-ST")
BASELINE_CHOICES = tuple(
    name for name in e2.BASELINE_MODELS
    if name not in ("stodnet", "CoalCurve-ST"))


def _write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty result table: %s" % path)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _majority_group_label(indices, groups, labels):
    group_names = np.unique(groups[indices])
    group_labels = {}
    for group in group_names:
        group_indices = indices[groups[indices] == group]
        values, counts = np.unique(labels[group_indices], return_counts=True)
        group_labels[group] = int(values[counts.argmax()])
    return group_names, group_labels


def _sample_group_subset(indices, groups, labels, fraction, seed):
    """Select nested, approximately class-stratified SampleNumber subsets."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError("Label fraction must be in (0, 1]")
    group_names, group_labels = _majority_group_label(indices, groups, labels)
    rng = np.random.default_rng(seed)
    class_queues = []
    for class_index in range(N_CLASSES):
        class_groups = np.asarray([
            group for group in group_names
            if group_labels[group] == class_index
        ])
        if not len(class_groups):
            continue
        class_queues.append(rng.permutation(class_groups).tolist())
    stratified_order = []
    offset = 0
    while any(offset < len(queue) for queue in class_queues):
        for queue in class_queues:
            if offset < len(queue):
                stratified_order.append(queue[offset])
        offset += 1
    target_count = max(1, int(np.ceil(fraction * len(group_names))))
    selected_groups = stratified_order[:target_count]
    selected = indices[np.isin(groups[indices], selected_groups)]
    if not len(selected):
        raise ValueError("Label-fraction sampling selected no training curves")
    return selected


def _resolve_baselines(requested):
    if requested:
        if len(set(requested)) != 2:
            raise ValueError("Choose exactly two distinct E2 baselines")
        return list(requested)
    summary_path = os.path.join(OUT_DIR, "table2_main_results.csv")
    if not os.path.isfile(summary_path):
        raise FileNotFoundError(
            "E2 results are required to select the best baselines; missing: %s. "
            "Alternatively, pass --baselines BASELINE_1 BASELINE_2 explicitly."
            % summary_path)
    candidates = []
    with open(summary_path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("E2 result table contains no rows: %s" % summary_path)
    for row in rows:
        name = row.get("model", "").strip()
        if name not in BASELINE_CHOICES:
            continue
        try:
            score = float(row["macro_f1_mean"])
        except (KeyError, ValueError) as exc:
            raise ValueError(
                "E2 results have an invalid macro_f1_mean for %s in %s"
                % (name, summary_path)
            ) from exc
        if np.isfinite(score):
            candidates.append((score, name))
    selected = [
        name for _, name in sorted(candidates, reverse=True)[:2]
    ]
    if len(selected) != 2:
        raise ValueError(
            "E2 results must contain at least two supported non-STOD baselines")
    return selected


def _fit_predict_variant(variant, data, raw_morphology, train_indices,
                         test_indices, seed, epochs, device, fraction,
                         raw_tree_features):
    mode_by_variant = {
        "sequence_only": "sequence_only",
        "xgboost_only": "xgboost_only",
        "CoalCurve-ST": "fusion",
    }
    if variant not in mode_by_variant:
        raise ValueError("Unknown CoalCurve-ST variant: %s" % variant)
    final_train = _sample_group_subset(
        train_indices, data["groups"], data["y"], fraction, seed)
    result = fit_predict_seed(
        data, final_train, test_indices, seed, epochs, device,
        mode=mode_by_variant[variant],
        raw_tree_features=raw_tree_features,
        raw_morphology=raw_morphology,
        select_tree_weight=(variant == "CoalCurve-ST"))
    return (
        result["probabilities"].argmax(axis=1),
        result["probabilities"],
        result["best_epoch"],
        result["validation_score"],
        result["tree_weight"],
        final_train,
    )


def _fit_predict_baseline(name, data, train_indices, test_indices, seed,
                          epochs, device):
    if name in e2.DEEP_MODELS:
        prediction = e2.fit_predict_deep(
            name, data, train_indices, test_indices, seed, epochs, device)
        return prediction
    return e2.fit_predict_classical(name, data, train_indices, test_indices, seed)


def _save_results(results, y_test, test_ids, seeds, baselines):
    summary_rows = []
    per_seed_rows = []
    prediction_rows = []
    selected_rows = []
    model_names = list(MODEL_VARIANTS) + list(baselines)

    for fraction in LABEL_FRACTIONS:
        fraction_key = int(round(fraction * 100))
        for model_name in model_names:
            by_seed = results[(fraction_key, model_name)]
            seed_predictions = [by_seed[seed]["prediction"] for seed in seeds]
            if model_name in MODEL_VARIANTS:
                aggregate_probabilities = np.mean(np.stack([
                    by_seed[seed]["probabilities"] for seed in seeds]), axis=0)
                aggregate = aggregate_probabilities.argmax(axis=1)
            else:
                aggregate = np.apply_along_axis(
                    lambda values: np.bincount(
                        values, minlength=N_CLASSES).argmax(),
                    0, np.stack(seed_predictions))
            metrics = [
                t1_metrics(y_test, prediction)["with_invalid"]
                for prediction in seed_predictions
            ]
            aggregate_metrics = t1_metrics(
                y_test, aggregate)["with_invalid"]
            ci = bootstrap_ci(y_test, aggregate, seed=0)
            summary_rows.append({
                "label_fraction": fraction,
                "label_fraction_percent": fraction_key,
                "model": model_name,
                "n_labeled_groups_mean": float(np.mean([
                    by_seed[seed]["n_labeled_groups"] for seed in seeds])),
                "n_training_curves_mean": float(np.mean([
                    by_seed[seed]["n_training_curves"] for seed in seeds])),
                "n_test_curves": len(y_test),
                "macro_f1_mean": float(np.mean(
                    [metric["macro_f1"] for metric in metrics])),
                "macro_f1_std": float(np.std(
                    [metric["macro_f1"] for metric in metrics], ddof=1))
                    if len(metrics) > 1 else 0.0,
                "macro_f1_ensemble_ci95_low": ci[0],
                "macro_f1_ensemble_ci95_high": ci[1],
                "ensemble_macro_f1": float(aggregate_metrics["macro_f1"]),
                "accuracy_mean": float(np.mean(
                    [metric["accuracy"] for metric in metrics])),
                "balanced_accuracy_mean": float(np.mean(
                    [metric["balanced_acc"] for metric in metrics])),
                "selected_tree_weight_mean": (
                    float(np.mean([
                        by_seed[seed]["selected_tree_weight"] for seed in seeds]))
                    if model_name == "CoalCurve-ST" else ""),
            })
            for seed, metric in zip(seeds, metrics):
                per_seed_rows.append({
                    "label_fraction": fraction,
                    "model": model_name,
                    "seed": seed,
                    "n_labeled_groups": by_seed[seed]["n_labeled_groups"],
                    "n_training_curves": by_seed[seed]["n_training_curves"],
                    "best_epoch": by_seed[seed].get("best_epoch", ""),
                    "validation_macro_f1": by_seed[seed].get(
                        "validation_macro_f1", ""),
                    "selected_tree_weight": by_seed[seed].get(
                        "selected_tree_weight", ""),
                    "test_macro_f1": metric["macro_f1"],
                    "test_accuracy": metric["accuracy"],
                })
                selected_rows.extend({
                    "label_fraction": fraction,
                    "model": model_name,
                    "seed": seed,
                    "row_id": int(test_ids[index]),
                    "true_label": CLASS_ORDER[int(y_test[index])],
                    "prediction": CLASS_ORDER[int(
                        by_seed[seed]["prediction"][index])],
                } for index in range(len(test_ids)))
            for index, row_id in enumerate(test_ids):
                prediction_rows.append({
                    "label_fraction": fraction,
                    "model": model_name,
                    "row_id": int(row_id),
                    "true_label": CLASS_ORDER[int(y_test[index])],
                    "ensemble_prediction": CLASS_ORDER[int(aggregate[index])],
                })

    os.makedirs(RESULT_DIR, exist_ok=True)
    _write_csv(os.path.join(RESULT_DIR, "table8_main_results.csv"), summary_rows)
    _write_csv(os.path.join(RESULT_DIR, "table8_per_seed.csv"), per_seed_rows)
    _write_csv(
        os.path.join(RESULT_DIR, "table8_test_predictions.csv"), prediction_rows)
    _write_csv(
        os.path.join(RESULT_DIR, "table8_test_predictions_by_seed.csv"),
        selected_rows)
    _plot_results(summary_rows, model_names)


def _plot_results(summary_rows, model_names):
    colors = {
        "CoalCurve-ST": "#0072B2",
        "sequence_only": "#E69F00",
        "xgboost_only": "#009E73",
        "xgboost": "#CC79A7",
        "fcn": "#D55E00",
    }
    fig, axis = plt.subplots(figsize=(9, 6))
    for model_name in model_names:
        rows = sorted(
            [row for row in summary_rows if row["model"] == model_name],
            key=lambda row: row["label_fraction"])
        means = [row["ensemble_macro_f1"] for row in rows]
        lower = [
            mean - row["macro_f1_ensemble_ci95_low"]
            for mean, row in zip(means, rows)
        ]
        upper = [
            row["macro_f1_ensemble_ci95_high"] - mean
            for mean, row in zip(means, rows)
        ]
        axis.errorbar(
            [row["label_fraction_percent"] for row in rows],
            means,
            yerr=[lower, upper],
            marker="o", capsize=3, linewidth=1.6,
            color=colors.get(model_name),
            label=model_name.replace("_", " ").title())
    axis.set_xticks([10, 25, 50, 100])
    axis.set_xlabel("Fraction of labeled SampleNumber groups (%)")
    axis.set_ylabel("Ensemble test macro-F1 (95% bootstrap CI)")
    axis.set_ylim(0.0, 1.0)
    axis.set_title("Label efficiency on the official test split")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "figure7_label_efficiency.png"), dpi=200)
    fig.savefig(
        os.path.join(RESULT_DIR, "figure7_label_efficiency.pdf"),
        bbox_inches="tight")
    plt.close(fig)


def run_e8(epochs, device, seeds, baselines):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for E8")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("E8 requires a CUDA device")
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device())
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)

    print("Loading the official train/test split")
    data = load_dataset()
    train_indices = np.flatnonzero(data["splits"] == "train")
    test_indices = np.flatnonzero(data["splits"] == "test")
    y_test = data["y"][test_indices]
    test_ids = data["ids"][test_indices]
    train_group_count = len(np.unique(data["groups"][train_indices]))
    print(
        "Usable curves: %d train, %d test; training SampleNumber groups: %d; device: %s"
        % (len(train_indices), len(test_indices), train_group_count, device))
    print("Extracting fixed, label-free CoalCurve-ST descriptors")
    raw_morphology = extract_morphology_features(data["X"][:, :, 0])
    raw_tree_features = extract_tree_features(data)

    results = {}
    for fraction in LABEL_FRACTIONS:
        fraction_key = int(round(fraction * 100))
        for model_name in MODEL_VARIANTS:
            results[(fraction_key, model_name)] = {}
            for seed in seeds:
                (prediction, probabilities, best_epoch, validation_score,
                 selected_tree_weight, selected_train) = (
                    _fit_predict_variant(
                        model_name, data, raw_morphology, train_indices,
                        test_indices, seed, epochs, device, fraction,
                        raw_tree_features))
                selected_groups = np.unique(data["groups"][selected_train])
                results[(fraction_key, model_name)][seed] = {
                    "prediction": prediction,
                    "probabilities": probabilities,
                    "best_epoch": best_epoch,
                    "validation_macro_f1": validation_score,
                    "selected_tree_weight": selected_tree_weight,
                    "n_labeled_groups": len(selected_groups),
                    "n_training_curves": len(selected_train),
                }
                validation_display = (
                    "n/a" if validation_score == ""
                    else "%.4f" % validation_score)
                print(
                    "%s | %d%% | seed %d: %d labeled groups, "
                    "validation macro-F1 %s"
                    % (model_name, fraction_key, seed, len(selected_groups),
                       validation_display))

        for baseline_name in baselines:
            results[(fraction_key, baseline_name)] = {}
            for seed in seeds:
                selected_train = _sample_group_subset(
                    train_indices, data["groups"], data["y"], fraction, seed)
                prediction = _fit_predict_baseline(
                    baseline_name, data, selected_train, test_indices,
                    seed, epochs, device)
                results[(fraction_key, baseline_name)][seed] = {
                    "prediction": prediction,
                    "n_labeled_groups": len(np.unique(
                        data["groups"][selected_train])),
                    "n_training_curves": len(selected_train),
                }
                print(
                    "%s | %d%% | seed %d: %d labeled groups"
                    % (baseline_name, fraction_key, seed,
                       results[(fraction_key, baseline_name)][seed][
                           "n_labeled_groups"]))

    _save_results(
        results, y_test, test_ids, seeds, baselines)
    print("E8 results written to %s" % RESULT_DIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--baselines", nargs=2, choices=BASELINE_CHOICES,
        default=None, metavar=("BASELINE_1", "BASELINE_2"),
        help="Override automatic selection across the E2 DL and ML results")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.baselines is not None and len(set(args.baselines)) != 2:
        parser.error("Choose two distinct E2 baseline models")
    if not args.seeds or any(seed not in SEEDS for seed in args.seeds):
        parser.error("Seeds must be a non-empty subset of %s" % SEEDS)
    baselines = _resolve_baselines(args.baselines)
    print("E8 baseline models: %s" % ", ".join(baselines))
    run_e8(args.epochs, args.device, args.seeds, baselines)


if __name__ == "__main__":
    main()
