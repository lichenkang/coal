#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run E4: compare CoalCurve-ST with ten evaluators on the test split.

From the repository root:
    python experiment/e4/run_e4.py

The model is scored on every test curve. Each evaluator is scored on all test
curves for which that evaluator supplied a label; missing annotations are not
fabricated or used to discard the curve from other experiments.
"""
import argparse
import csv
import os
import sqlite3
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
E2_DIR = os.path.join(os.path.dirname(HERE), "e2")
ST_DIR = os.path.join(os.path.dirname(HERE), "CoalCurve-ST")
for path in (HERE, E2_DIR, ST_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from common import (  # noqa: E402
    CLASS_ORDER, CLASS_TO_IDX, CLASS_ZH_TO_EN, DB_PATH, SEEDS, mcnemar,
    t1_metrics,
)
from training_utils import extract_morphology_features, load_dataset  # noqa: E402
from coalcurve_st import extract_tree_features, fit_predict as fit_coalcurve  # noqa: E402

OUT_DIR = os.path.join(os.path.dirname(HERE), "e4_output")
EVALUATOR_COLS = [
    "Rizhao_5002",
    "Xiaoyi_5005",
    "Wuhai_5001",
    "Jining_5004",
    "Gujiao_5007",
    "Linfen_one_5006",
    "Jiexiu_5000",
    "Lvliang_5003",
    "Linfen_two_5008",
    "Caofeidian_5009",
]
EVALUATOR_NAMES = [
    "Rizhao",
    "Xiaoyi",
    "Wuhai",
    "Jining",
    "Gujiao",
    "Linfen One",
    "Jiexiu",
    "Lvliang",
    "Linfen Two",
    "Caofeidian",
]
MODEL_NAME = "CoalCurve-ST"


def _load_manual_labels(row_ids):
    records = {}
    connection = sqlite3.connect(DB_PATH)
    try:
        for start in range(0, len(row_ids), 900):
            batch = [int(row_id) for row_id in row_ids[start:start + 900]]
            placeholders = ",".join("?" for _ in batch)
            columns = ", ".join(["id", "type_info"] + EVALUATOR_COLS)
            query = (
                "SELECT %s FROM recipes_data_mingxi WHERE id IN (%s)"
                % (columns, placeholders)
            )
            for row in connection.execute(query, batch):
                records[int(row[0])] = row[1:]
    finally:
        connection.close()

    labels = np.full((len(row_ids), 1 + len(EVALUATOR_COLS)), -1, dtype=np.int64)
    missing = np.zeros_like(labels, dtype=bool)
    for row_index, row_id in enumerate(row_ids):
        record = records.get(int(row_id))
        if record is None:
            missing[row_index, :] = True
            continue
        for column_index, raw_label in enumerate(record):
            english_label = CLASS_ZH_TO_EN.get(raw_label, raw_label)
            if english_label not in CLASS_TO_IDX:
                missing[row_index, column_index] = True
                continue
            labels[row_index, column_index] = CLASS_TO_IDX[english_label]
    return labels, missing


def _test_labels(row_ids):
    raw_labels, missing = _load_manual_labels(row_ids)
    if missing[:, 0].any():
        raise ValueError("A test curve is missing its expert ground-truth label")
    return raw_labels[:, 0], raw_labels[:, 1:], ~missing[:, 1:]


def _bootstrap_interval(values, metric_fn, n_boot=2000, seed=0):
    values = np.asarray(values)
    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot, dtype=np.float64)
    for iteration in range(n_boot):
        sample = rng.integers(0, len(values), len(values))
        scores[iteration] = metric_fn(sample)
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def _bootstrap_metric_ci(y_true, predictions, metric, seed):
    y_true = np.asarray(y_true)
    predictions = [np.asarray(prediction) for prediction in predictions]
    if metric not in ("accuracy", "macro_f1"):
        raise ValueError("Unknown metric: %s" % metric)
    metric_key = "accuracy" if metric == "accuracy" else "macro_f1"

    def fn(indices):
        return float(np.mean([
            t1_metrics(y_true[indices], prediction[indices])["with_invalid"][metric_key]
            for prediction in predictions
        ]))

    return _bootstrap_interval(np.arange(len(y_true)), fn, seed=seed)


def _aggregate_seed_predictions(predictions):
    stacked = np.stack(predictions)
    return np.apply_along_axis(
        lambda values: np.bincount(values, minlength=len(CLASS_ORDER)).argmax(),
        0, stacked,
    )


def _metric_summary(y_true, predictions, seed=0):
    predictions = [np.asarray(prediction) for prediction in predictions]
    metrics = [
        t1_metrics(y_true, prediction)["with_invalid"]
        for prediction in predictions
    ]
    ensemble_prediction = _aggregate_seed_predictions(predictions)
    ensemble_metrics = t1_metrics(y_true, ensemble_prediction)["with_invalid"]
    accuracy_ci = _bootstrap_metric_ci(y_true, predictions, "accuracy", seed)
    macro_f1_ci = _bootstrap_metric_ci(y_true, predictions, "macro_f1", seed)
    return {
        "accuracy_mean": float(np.mean([metric["accuracy"] for metric in metrics])),
        "accuracy_std": float(np.std(
            [metric["accuracy"] for metric in metrics], ddof=1))
            if len(metrics) > 1 else 0.0,
        "accuracy_ci95_low": accuracy_ci[0],
        "accuracy_ci95_high": accuracy_ci[1],
        "macro_f1_mean": float(np.mean([metric["macro_f1"] for metric in metrics])),
        "macro_f1_std": float(np.std(
            [metric["macro_f1"] for metric in metrics], ddof=1))
            if len(metrics) > 1 else 0.0,
        "macro_f1_ci95_low": macro_f1_ci[0],
        "macro_f1_ci95_high": macro_f1_ci[1],
        "balanced_accuracy": float(np.mean(
            [metric["balanced_acc"] for metric in metrics])),
        "cohen_kappa": float(np.mean([metric["kappa"] for metric in metrics])),
        "ensemble_prediction": ensemble_prediction,
        "ensemble_metrics": ensemble_metrics,
    }


def _write_csv(path, rows, fieldnames=None):
    if not rows and fieldnames is None:
        raise ValueError("Refusing to write an empty result table: %s" % path)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        fieldnames = list(rows[0]) if rows else fieldnames
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_figure(summaries, seed_predictions, truth_by_method):
    figure, axes = plt.subplots(1, 2, figsize=(15, 6))
    names = EVALUATOR_NAMES + [MODEL_NAME]
    evaluator_labels = [
        "R%d" % (index + 1)
        for index in range(len(EVALUATOR_NAMES))
    ] + [MODEL_NAME]
    display_names = [
        "%s\n(n=%d)" % (label, summaries[name]["n_test_curves"])
        for name, label in zip(names, evaluator_labels)
    ]
    colors = ["#557A95"] * len(EVALUATOR_NAMES) + ["#C44E52"]
    metric_specs = [
        ("accuracy", "Accuracy vs expert label"),
        ("macro_f1", "Macro-F1 vs expert label"),
    ]
    seed_rng = np.random.default_rng(0)
    for axis, (metric, title) in zip(axes, metric_specs):
        means = [summaries[name][metric + "_mean"] for name in names]
        lower = [summaries[name][metric + "_ci95_low"] for name in names]
        upper = [summaries[name][metric + "_ci95_high"] for name in names]
        errors = np.asarray([
            np.asarray(means) - np.asarray(lower),
            np.asarray(upper) - np.asarray(means),
        ])
        positions = np.arange(len(names))
        axis.bar(positions, means, color=colors, alpha=0.78, width=0.68)
        axis.errorbar(positions, means, yerr=errors, fmt="none",
                      ecolor="#303030", capsize=3, linewidth=1)
        for index, name in enumerate(EVALUATOR_NAMES):
            y_true = truth_by_method[name]
            score_values = [
                t1_metrics(y_true, seed_predictions[name][seed])["with_invalid"][metric]
                for seed in seed_predictions[name]
            ]
            jitter = seed_rng.uniform(-0.12, 0.12, size=len(score_values))
            axis.scatter(
                np.full(len(score_values), positions[index]) + jitter,
                score_values, color="#263746", s=16, alpha=0.55, zorder=3)
        model_scores = [
            t1_metrics(truth_by_method[MODEL_NAME], prediction)["with_invalid"][metric]
            for prediction in seed_predictions[MODEL_NAME].values()
        ]
        jitter = seed_rng.uniform(-0.12, 0.12, size=len(model_scores))
        axis.scatter(
            np.full(len(model_scores), positions[-1]) + jitter,
            model_scores, color="#762A2E", s=24, alpha=0.8, zorder=3)
        axis.set_xticks(positions, display_names, rotation=45, ha="right")
        axis.set_ylim(0, 1)
        axis.set_ylabel(metric.replace("_", " ").title())
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(os.path.join(OUT_DIR, "fig3_model_vs_evaluators.pdf"))
    plt.close(figure)


def _save_figure_from_results():
    summary_path = os.path.join(OUT_DIR, "table4_main_results.csv")
    predictions_path = os.path.join(OUT_DIR, "table4_test_predictions.csv")
    if not os.path.isfile(summary_path) or not os.path.isfile(predictions_path):
        raise FileNotFoundError(
            "Plot-only mode requires table4_main_results.csv and "
            "table4_test_predictions.csv in %s" % OUT_DIR)

    with open(summary_path, newline="", encoding="utf-8") as stream:
        summary_rows = list(csv.DictReader(stream))
    with open(predictions_path, newline="", encoding="utf-8") as stream:
        prediction_rows = list(csv.DictReader(stream))
    if not summary_rows or not prediction_rows:
        raise ValueError("E4 result CSV files must not be empty")

    summaries = {}
    for row in summary_rows:
        name = row["method"]
        summaries[name] = {
            "n_test_curves": int(row["n_test_curves"]),
            "accuracy_mean": float(row["accuracy_mean"]),
            "accuracy_ci95_low": float(row["accuracy_ci95_low"]),
            "accuracy_ci95_high": float(row["accuracy_ci95_high"]),
            "macro_f1_mean": float(row["macro_f1_mean"]),
            "macro_f1_ci95_low": float(row["macro_f1_ci95_low"]),
            "macro_f1_ci95_high": float(row["macro_f1_ci95_high"]),
        }
    missing_summaries = set(EVALUATOR_NAMES + [MODEL_NAME]) - set(summaries)
    if missing_summaries:
        raise ValueError(
            "E4 summary is missing methods: %s" % sorted(missing_summaries))

    unknown_labels = {
        row[column]
        for row in prediction_rows
        for column in ("true_label", "model_consensus")
        + tuple(EVALUATOR_NAMES)
        + tuple("model_seed_%d" % seed for seed in SEEDS)
        if row[column] and row[column] not in CLASS_TO_IDX
    }
    if unknown_labels:
        raise ValueError("Unknown labels in E4 predictions: %s" % sorted(unknown_labels))

    y_true = np.asarray(
        [CLASS_TO_IDX[row["true_label"]] for row in prediction_rows],
        dtype=np.int64)
    seed_predictions = {}
    truth_by_method = {}
    for evaluator_name in EVALUATOR_NAMES:
        available = np.asarray(
            [bool(row[evaluator_name]) for row in prediction_rows])
        seed_predictions[evaluator_name] = {
            0: np.asarray([
                CLASS_TO_IDX[row[evaluator_name]]
                for row, keep in zip(prediction_rows, available) if keep
            ], dtype=np.int64)
        }
        truth_by_method[evaluator_name] = y_true[available]
    seed_predictions[MODEL_NAME] = {
        seed: np.asarray([
            CLASS_TO_IDX[row["model_seed_%d" % seed]]
            for row in prediction_rows
        ], dtype=np.int64)
        for seed in SEEDS
    }
    truth_by_method[MODEL_NAME] = y_true
    _save_figure(summaries, seed_predictions, truth_by_method)
    print("Figure 3 written to %s"
          % os.path.join(OUT_DIR, "fig3_model_vs_evaluators.pdf"))


def run_e4(epochs=150, device=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the E4 CoalCurve-ST benchmark")
    device = torch.device(device or "cuda")
    if device.type != "cuda":
        raise ValueError("E4 requires a CUDA device")
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)

    print("Loading the official train/test split")
    data = load_dataset()
    train_indices = np.flatnonzero(data["splits"] == "train")
    test_indices = np.flatnonzero(data["splits"] == "test")
    y_true, evaluator_predictions, evaluator_available = _test_labels(
        data["ids"][test_indices])
    print("Model test curves: %d; evaluator annotations available: %d/%d; device: %s"
          % (len(y_true), int(evaluator_available.sum()), len(y_true), device))

    print("Extracting CoalCurve-ST tree-branch descriptors")
    raw_morphology = extract_morphology_features(data["X"][:, :, 0])
    raw_tree_features = extract_tree_features(data)
    model_predictions = []
    model_probabilities = []
    for seed in SEEDS:
        print("Training %s, seed %d" % (MODEL_NAME, seed))
        predictions, fit_result = fit_coalcurve(
            data, train_indices, test_indices, seed, epochs, device,
            raw_tree_features=raw_tree_features,
            raw_morphology=raw_morphology)
        best_epoch = fit_result["best_epoch"]
        validation_score = fit_result["validation_score"]
        model_predictions.append(np.asarray(predictions))
        model_probabilities.append(fit_result["probabilities"])
        print(
            "  best epoch %d; validation macro-F1 %.4f"
            % (best_epoch, validation_score))

    seed_predictions = {}
    summaries = {}
    truth_by_method = {}
    for column_index, evaluator_name in enumerate(EVALUATOR_NAMES):
        available = evaluator_available[:, column_index]
        prediction = evaluator_predictions[available, column_index]
        evaluator_truth = y_true[available]
        seed_predictions[evaluator_name] = {0: prediction}
        summaries[evaluator_name] = _metric_summary(
            evaluator_truth, [prediction], seed=column_index)
        summaries[evaluator_name]["n_test_curves"] = int(available.sum())
        truth_by_method[evaluator_name] = evaluator_truth
    seed_predictions[MODEL_NAME] = dict(zip(SEEDS, model_predictions))
    summaries[MODEL_NAME] = _metric_summary(y_true, model_predictions, seed=100)
    summaries[MODEL_NAME]["n_test_curves"] = len(y_true)
    truth_by_method[MODEL_NAME] = y_true
    summaries[MODEL_NAME]["ensemble_prediction"] = np.mean(
        model_probabilities, axis=0).argmax(axis=1)
    summaries[MODEL_NAME]["ensemble_metrics"] = t1_metrics(
        y_true, summaries[MODEL_NAME]["ensemble_prediction"])["with_invalid"]

    summary_rows = []
    for name in EVALUATOR_NAMES + [MODEL_NAME]:
        summary = summaries[name]
        summary_rows.append({
            "method": name,
            "method_type": "model" if name == MODEL_NAME else "evaluator",
            "n_test_curves": summaries[name]["n_test_curves"],
            "accuracy_mean": summary["accuracy_mean"],
            "accuracy_std": summary["accuracy_std"],
            "accuracy_ci95_low": summary["accuracy_ci95_low"],
            "accuracy_ci95_high": summary["accuracy_ci95_high"],
            "macro_f1_mean": summary["macro_f1_mean"],
            "macro_f1_std": summary["macro_f1_std"],
            "macro_f1_ci95_low": summary["macro_f1_ci95_low"],
            "macro_f1_ci95_high": summary["macro_f1_ci95_high"],
            "balanced_accuracy": summary["balanced_accuracy"],
            "cohen_kappa": summary["cohen_kappa"],
        })
    _write_csv(os.path.join(OUT_DIR, "table4_main_results.csv"), summary_rows)

    model_consensus = summaries[MODEL_NAME]["ensemble_prediction"]
    comparison_rows = []
    for evaluator_name in EVALUATOR_NAMES:
        evaluator_index = EVALUATOR_NAMES.index(evaluator_name)
        available = evaluator_available[:, evaluator_index]
        test = mcnemar(
            y_true[available],
            evaluator_predictions[available, evaluator_index],
            model_consensus[available],
        )
        comparison_rows.append({
            "model": MODEL_NAME,
            "evaluator": evaluator_name,
            "n_test_curves": int(available.sum()),
            "model_correct_evaluator_wrong": test["b01"],
            "model_wrong_evaluator_correct": test["b10"],
            "continuity_corrected_chi2": test["chi2"],
            "p_value": test["p"],
        })
    _write_csv(os.path.join(OUT_DIR, "table4_mcnemar.csv"), comparison_rows)

    per_class_rows = []
    for class_index, class_name in enumerate(CLASS_ORDER):
        class_mask = y_true == class_index
        model_errors_per_seed = (
            [float(np.mean(prediction[class_mask] != y_true[class_mask]))
             for prediction in model_predictions]
            if class_mask.any() else []
        )
        model_consensus_correct = model_consensus == y_true
        row = {
            "class": class_name,
            "n_test_curves": int(class_mask.sum()),
            "model_error_rate_mean": (
                float(np.mean(model_errors_per_seed))
                if model_errors_per_seed else float("nan")),
            "model_error_rate_std": (
                float(np.std(model_errors_per_seed, ddof=1))
                if len(model_errors_per_seed) > 1 else 0.0),
            "model_consensus_error_rate": float(
                np.mean(model_consensus[class_mask] != y_true[class_mask]))
                if class_mask.any() else float("nan"),
        }
        for evaluator_index, evaluator_name in enumerate(EVALUATOR_NAMES):
            available = evaluator_available[:, evaluator_index]
            paired_class_mask = class_mask & available
            evaluator_correct = (
                evaluator_predictions[:, evaluator_index] == y_true)
            row[evaluator_name + "_n_test_curves"] = int(paired_class_mask.sum())
            row[evaluator_name + "_error_rate"] = (
                float(np.mean(~evaluator_correct[paired_class_mask]))
                if paired_class_mask.any() else float("nan"))
            row[evaluator_name + "_model_only_correct"] = int(
                np.sum(paired_class_mask & model_consensus_correct & ~evaluator_correct))
            row[evaluator_name + "_evaluator_only_correct"] = int(
                np.sum(paired_class_mask & ~model_consensus_correct & evaluator_correct))
        per_class_rows.append(row)
    _write_csv(os.path.join(OUT_DIR, "table4_per_class_errors.csv"), per_class_rows)

    recovery_rows = []
    for row_index in range(len(y_true)):
        if model_consensus[row_index] != y_true[row_index]:
            continue
        failed_evaluators = [
            evaluator_name
            for evaluator_index, evaluator_name in enumerate(EVALUATOR_NAMES)
            if (evaluator_available[row_index, evaluator_index]
                and evaluator_predictions[row_index, evaluator_index] != y_true[row_index])
        ]
        if failed_evaluators:
            recovery_rows.append({
                "row_id": int(data["ids"][test_indices[row_index]]),
                "true_class": CLASS_ORDER[int(y_true[row_index])],
                "model_prediction": CLASS_ORDER[int(model_consensus[row_index])],
                "evaluators_wrong": "; ".join(failed_evaluators),
                "n_evaluators_wrong": len(failed_evaluators),
            })
    _write_csv(
        os.path.join(OUT_DIR, "table4_model_recovers.csv"),
        recovery_rows,
        fieldnames=[
            "row_id", "true_class", "model_prediction",
            "evaluators_wrong", "n_evaluators_wrong",
        ],
    )

    prediction_rows = []
    for row_index, cache_index in enumerate(test_indices):
        row = {
            "row_id": int(data["ids"][cache_index]),
            "true_label": CLASS_ORDER[int(y_true[row_index])],
            "model_consensus": CLASS_ORDER[int(model_consensus[row_index])],
        }
        for evaluator_index, evaluator_name in enumerate(EVALUATOR_NAMES):
            row[evaluator_name] = (
                CLASS_ORDER[int(evaluator_predictions[row_index, evaluator_index])]
                if evaluator_available[row_index, evaluator_index] else "")
        for seed, prediction in zip(SEEDS, model_predictions):
            row["model_seed_%d" % seed] = CLASS_ORDER[int(prediction[row_index])]
        prediction_rows.append(row)
    _write_csv(
        os.path.join(OUT_DIR, "table4_test_predictions.csv"), prediction_rows)
    _save_figure(summaries, seed_predictions, truth_by_method)
    print("E4 results written to %s" % OUT_DIR)
    best_evaluator = max(
        EVALUATOR_NAMES, key=lambda name: summaries[name]["accuracy_mean"])
    print("Best evaluator by accuracy: %s (%.4f)"
          % (best_evaluator, summaries[best_evaluator]["accuracy_mean"]))
    print("%s accuracy: %.4f"
          % (MODEL_NAME, summaries[MODEL_NAME]["accuracy_mean"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=150,
                        help="Maximum CoalCurve-ST training epochs")
    parser.add_argument("--device", default="cuda",
                        help="CUDA device used for training (default: cuda)")
    parser.add_argument(
        "--plot-only", action="store_true",
        help="Regenerate Figure 3 from existing E4 CSV results without training")
    args = parser.parse_args()
    if args.plot_only:
        _save_figure_from_results()
        return
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not args.device.startswith("cuda"):
        parser.error("E4 requires a CUDA device")
    os.makedirs(OUT_DIR, exist_ok=True)
    run_e4(epochs=args.epochs, device=args.device)


if __name__ == "__main__":
    main()
