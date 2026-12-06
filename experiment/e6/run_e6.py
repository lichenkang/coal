#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run E6 sequence-branch input-axis, resolution, and window ablations.

From the repository root:
    python experiment/e6/run_e6.py

All variants use the official split and the same complete set of curves that
can be resampled for every condition. Epoch selection uses grouped validation
within the official training split. This isolates the CoalCurve-ST sequence
branch input design; XGBoost descriptors and fusion are not varied here.
The official test split is evaluation-only.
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

from common import (  # noqa: E402
    CLASS_ORDER, GLOBAL_SCALE, GRID, N_CLASSES, OUT_DIR, SEEDS,
    bootstrap_ci, t1_metrics,
)
from training_utils import load_dataset  # noqa: E402
from coalcurve_st import fit_predict  # noqa: E402

RESULT_DIR = os.path.join(os.path.dirname(OUT_DIR), "e6_output")
TIME_STEP_MINUTES = 1.0 / 6.0
CONDITIONS = (
    {"name": "temperature_0.25C", "axis": "temperature",
     "start": 250.0, "resolution": 0.25},
    {"name": "temperature_0.5C", "axis": "temperature",
     "start": 250.0, "resolution": 0.5},
    {"name": "temperature_1C", "axis": "temperature",
     "start": 250.0, "resolution": 1.0},
    {"name": "temperature_2C", "axis": "temperature",
     "start": 250.0, "resolution": 2.0},
    {"name": "window_300C", "axis": "temperature",
     "start": 300.0, "resolution": 0.5},
    {"name": "window_350C", "axis": "temperature",
     "start": 350.0, "resolution": 0.5},
    {"name": "elapsed_time_10s", "axis": "time",
     "start": 250.0, "resolution": TIME_STEP_MINUTES},
)


def _resample_condition(condition, data):
    """Resample every cached database curve on the requested elapsed-time grid.

    Temperature variants use a nominal 3 C/min ramp to define their ablation
    grid; no XML temperature series is required or used.
    """
    source_time = GRID
    curves = {}
    for index, source in enumerate(data["X"]):
        displacement = source[:, 0].astype(np.float64) * GLOBAL_SCALE
        source_observed = source[:, 2].astype(np.float64)
        if condition["axis"] == "temperature":
            target_axis = np.arange(
                condition["start"], 730.0 + condition["resolution"] * 1e-7,
                condition["resolution"], dtype=np.float64)
            if abs(target_axis[-1] - 730.0) > condition["resolution"] * 1e-5:
                target_axis = np.append(target_axis, 730.0)
            target_time = (target_axis - 250.0) / 3.0
            baseline_time = (condition["start"] - 250.0) / 3.0
            baseline = np.interp(baseline_time, source_time, displacement)
            values = np.interp(target_time, source_time, displacement) - baseline
            observed = np.interp(target_time, source_time, source_observed)
            derivative = np.gradient(values, target_axis)
        else:
            target_time = np.arange(
                0.0, 160.0 + TIME_STEP_MINUTES * 1e-7,
                TIME_STEP_MINUTES)
            values = np.interp(target_time, source_time, displacement)
            observed = np.interp(target_time, source_time, source_observed)
            derivative = np.gradient(values, TIME_STEP_MINUTES)
        curves[index] = np.stack(
            [values / GLOBAL_SCALE, derivative / GLOBAL_SCALE, observed],
            axis=1).astype(np.float32)
    return curves


def _save_condition_cache(condition, curves, row_ids):
    cache_dir = os.path.join(os.path.dirname(OUT_DIR), "e6_cache")
    os.makedirs(cache_dir, exist_ok=True)
    indices = np.asarray(sorted(curves), dtype=np.int64)
    values = np.stack([curves[int(index)] for index in indices])
    output_path = os.path.join(
        cache_dir, condition["name"] + ".npz")
    temporary_path = output_path + ".tmp.npz"
    np.savez_compressed(
        temporary_path, indices=indices, row_ids=row_ids[indices],
        X=values)
    os.replace(temporary_path, output_path)


def _load_or_resample_condition(condition, data):
    cache_path = os.path.join(
        os.path.dirname(OUT_DIR), "e6_cache", condition["name"] + ".npz")
    if os.path.isfile(cache_path):
        archive = np.load(cache_path, allow_pickle=False)
        indices, values = archive["indices"], archive["X"]
        if ("row_ids" in archive
                and np.array_equal(archive["row_ids"], data["ids"][indices])
                and len(indices) == len(data["ids"])
                and np.array_equal(indices, np.arange(len(data["ids"])))):
            return {int(index): values[row] for row, index in enumerate(indices)}
        print("Ignoring stale or incomplete E6 cache:", cache_path)
    curves = _resample_condition(condition, data)
    print("%s: resampled all %d curves"
          % (condition["name"], len(curves)))
    _save_condition_cache(condition, curves, data["ids"])
    return curves


def _condition_data(data, curves_by_index, common_indices, condition):
    subset = {key: value[common_indices] for key, value in data.items()}
    subset["X"] = np.stack([
        curves_by_index[int(index)] for index in common_indices
    ])
    return subset


def _write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty result table: %s" % path)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_results(results, y_test, test_ids, seeds):
    summary_rows = []
    seed_rows = []
    prediction_rows = []
    class_rows = []
    confusion_rows = []
    for condition_name, by_seed in results.items():
        predictions = [by_seed[seed]["prediction"] for seed in seeds]
        stacked = np.stack(predictions)
        ensemble = np.apply_along_axis(
            lambda values: np.bincount(values, minlength=N_CLASSES).argmax(),
            0, stacked)
        seed_metrics = [
            t1_metrics(y_test, prediction)["with_invalid"]
            for prediction in predictions
        ]
        ensemble_metrics = t1_metrics(y_test, ensemble)["with_invalid"]
        ci = bootstrap_ci(y_test, ensemble, seed=0)
        summary_rows.append({
            "condition": condition_name,
            "n_test_curves": len(y_test),
            "macro_f1_mean": float(np.mean(
                [metric["macro_f1"] for metric in seed_metrics])),
            "macro_f1_std": float(np.std(
                [metric["macro_f1"] for metric in seed_metrics], ddof=1))
                if len(seed_metrics) > 1 else 0.0,
            "macro_f1_ensemble_ci95_low": ci[0],
            "macro_f1_ensemble_ci95_high": ci[1],
            "accuracy_mean": float(np.mean(
                [metric["accuracy"] for metric in seed_metrics])),
            "accuracy_std": float(np.std(
                [metric["accuracy"] for metric in seed_metrics], ddof=1))
                if len(seed_metrics) > 1 else 0.0,
            "balanced_accuracy_mean": float(np.mean(
                [metric["balanced_acc"] for metric in seed_metrics])),
            "cohen_kappa_mean": float(np.mean(
                [metric["kappa"] for metric in seed_metrics])),
            "ensemble_accuracy": float(ensemble_metrics["accuracy"]),
            "ensemble_macro_f1": float(ensemble_metrics["macro_f1"]),
        })
        for seed, metric in zip(seeds, seed_metrics):
            seed_rows.append({
                "condition": condition_name,
                "seed": seed,
                "best_epoch": by_seed[seed]["best_epoch"],
                "validation_macro_f1": by_seed[seed]["validation_macro_f1"],
                "test_accuracy": metric["accuracy"],
                "test_macro_f1": metric["macro_f1"],
                "test_balanced_accuracy": metric["balanced_acc"],
                "test_cohen_kappa": metric["kappa"],
            })
        for index, class_name in enumerate(CLASS_ORDER):
            class_rows.append({
                "condition": condition_name,
                "class": class_name,
                "ensemble_f1": ensemble_metrics["per_class_f1"][index],
            })
        for true_index, true_class in enumerate(CLASS_ORDER):
            row = {"condition": condition_name, "true_class": true_class}
            row.update({
                "predicted_" + predicted_class: int(
                    ensemble_metrics["confusion"][true_index, predicted_index])
                for predicted_index, predicted_class in enumerate(CLASS_ORDER)
            })
            confusion_rows.append(row)
        for row_index, row_id in enumerate(test_ids):
            row = {
                "condition": condition_name,
                "row_id": int(row_id),
                "true_label": CLASS_ORDER[int(y_test[row_index])],
                "ensemble_prediction": CLASS_ORDER[int(ensemble[row_index])],
            }
            row.update({
                "seed_%d" % seed: CLASS_ORDER[int(
                    by_seed[seed]["prediction"][row_index])]
                for seed in seeds
            })
            prediction_rows.append(row)

    _write_csv(os.path.join(RESULT_DIR, "table6_main_results.csv"), summary_rows)
    _write_csv(os.path.join(RESULT_DIR, "table6_per_seed.csv"), seed_rows)
    _write_csv(os.path.join(RESULT_DIR, "table6_per_class_f1.csv"), class_rows)
    _write_csv(
        os.path.join(RESULT_DIR, "table6_confusion_matrices.csv"), confusion_rows)
    _write_csv(
        os.path.join(RESULT_DIR, "table6_test_predictions.csv"), prediction_rows)


def run_e6(epochs, device, seeds, condition_names):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for E6")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("E6 requires a CUDA device")
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device())
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)

    print("Loading the official train/test split")
    data = load_dataset()
    selected_conditions = [
        condition for condition in CONDITIONS
        if condition["name"] in condition_names
    ]
    if not selected_conditions:
        raise ValueError("No E6 conditions were selected")

    condition_curves = {}
    for condition in selected_conditions:
        condition_curves[condition["name"]] = _load_or_resample_condition(
            condition, data)

    common_indices = np.arange(len(data["ids"]), dtype=np.int64)
    common_splits = data["splits"][common_indices]
    if not np.any(common_splits == "train") or not np.any(common_splits == "test"):
        raise RuntimeError("The common E6 dataset must contain train and test rows")
    print(
        "All curves across conditions: %d (train: %d, test: %d); device: %s"
        % (len(common_indices), np.sum(common_splits == "train"),
           np.sum(common_splits == "test"), device))

    local_train_indices = np.flatnonzero(common_splits == "train")
    local_test_indices = np.flatnonzero(common_splits == "test")
    y_test = data["y"][common_indices][local_test_indices]
    test_ids = data["ids"][common_indices][local_test_indices]
    results = {}

    for condition in selected_conditions:
        name = condition["name"]
        condition_data = _condition_data(
            data, condition_curves[name], common_indices, condition)
        results[name] = {}
        for seed in seeds:
            print(
                "Training CoalCurve-ST sequence branch for condition %s, seed %d"
                % (name, seed))
            prediction, fit_result = fit_predict(
                condition_data, local_train_indices, local_test_indices,
                seed, epochs, device, mode="sequence_only")
            best_epoch = fit_result["best_epoch"]
            validation_score = fit_result["validation_score"]
            results[name][seed] = {
                "prediction": prediction,
                "best_epoch": best_epoch,
                "validation_macro_f1": validation_score,
            }
            metric = t1_metrics(y_test, prediction)["with_invalid"]
            print(
                "  best epoch %d; validation macro-F1 %.4f; "
                "test accuracy %.4f; test macro-F1 %.4f"
                % (best_epoch, validation_score,
                   metric["accuracy"], metric["macro_f1"]))

    os.makedirs(RESULT_DIR, exist_ok=True)
    _save_results(results, y_test, test_ids, seeds)
    print("E6 results written to %s" % RESULT_DIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument(
        "--conditions", nargs="+",
        choices=[condition["name"] for condition in CONDITIONS],
        default=[condition["name"] for condition in CONDITIONS])
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if any(seed not in SEEDS for seed in args.seeds):
        parser.error("Seeds must be selected from %s" % SEEDS)
    run_e6(args.epochs, args.device, args.seeds, args.conditions)


if __name__ == "__main__":
    main()
