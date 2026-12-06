#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run E7 interpretability analyses for CoalCurve-ST.

From the repository root:
    python experiment/e7/run_e7.py

The sequence model and XGBoost descriptor branch are fitted using only the
official training split. Integrated Gradients, descriptor importance, and
embedding visualizations are computed on the held-out test split.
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
from sklearn.manifold import TSNE

HERE = os.path.dirname(os.path.abspath(__file__))
E2_DIR = os.path.join(os.path.dirname(HERE), "e2")
ST_DIR = os.path.join(os.path.dirname(HERE), "CoalCurve-ST")
for path in (E2_DIR, ST_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from common import (  # noqa: E402
    CLASS_ORDER, GLOBAL_SCALE, GRID, N_CLASSES, OUT_DIR, SEEDS,
)
from training_utils import extract_morphology_features, load_dataset  # noqa: E402
from features import FEATURE_NAMES  # noqa: E402
from coalcurve_st import extract_tree_features, fit_predict_seed  # noqa: E402

RESULT_DIR = os.path.join(os.path.dirname(OUT_DIR), "e7_output")
N_SEGMENTS = 16
N_FEATURES = 89
MORPHOLOGY_FEATURE_NAMES = (
    ["trend_mean_segment_%02d" % (i + 1) for i in range(N_SEGMENTS)]
    + ["signed_residual_mean_segment_%02d" % (i + 1)
       for i in range(N_SEGMENTS)]
    + ["absolute_residual_mean_segment_%02d" % (i + 1)
       for i in range(N_SEGMENTS)]
    + ["absolute_trend_curvature_mean_segment_%02d" % (i + 1)
       for i in range(N_SEGMENTS)]
    + [
        "displacement_start", "displacement_end", "trend_start", "trend_end",
        "trend_range", "trend_peak_location_fraction",
        "trend_trough_location_fraction", "residual_rms",
        "mean_absolute_displacement_change", "positive_change_fraction",
        "negative_change_fraction", "approximate_peak_count",
        "approximate_trough_count",
    ]
    + ["trend_slope_segment_%02d" % (i + 1) for i in range(8)]
    + ["spectral_log_energy_" + band for band in (
        "below_1_over_120", "1_over_120_to_1_over_30",
        "1_over_30_to_1_over_8", "at_least_1_over_8")]
)
CLASS_SHAPE_CUES = {
    "Zigzag": "Periodic sawtooth oscillation with pronounced alternating peaks and valleys.",
    "Mountain": "Single sharp peak followed by a slower decline.",
    "Mountain-zigzag mixed": "Dominant mountain trend with local secondary oscillations.",
    "Smooth descending": "Fairly uniform monotonic decrease without a clear peak.",
    "Micro-wave": "Small high-frequency, low-amplitude swings around the baseline.",
    "Waveform": "Regular sine-like fluctuation with stable amplitude and frequency.",
    "Smooth sloping": "Smooth descending curve with a comparatively steep slope.",
    "Zigzag-mountain mixed": "Sawtooth oscillation with a prominent swelling peak.",
    "Invalid": "Severely distorted curve associated with abnormal measurement or sample behavior.",
}


def _write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty result table: %s" % path)
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_embedding_plot(embedding, labels, path, seed):
    if len(embedding) < 4:
        raise ValueError("At least four test curves are required for t-SNE")
    perplexity = min(30.0, max(1.0, (len(embedding) - 1) / 3.0))
    coordinates = TSNE(
        n_components=2, perplexity=perplexity, init="pca",
        learning_rate="auto", random_state=seed,
    ).fit_transform(embedding)
    fig, ax = plt.subplots(figsize=(9, 7))
    for class_index, class_name in enumerate(CLASS_ORDER):
        mask = labels == class_index
        if np.any(mask):
            ax.scatter(
                coordinates[mask, 0], coordinates[mask, 1],
                s=24, alpha=0.75, label=class_name)
    ax.set_title("CoalCurve-ST sequence embeddings (t-SNE, test split)")
    ax.set_xlabel("t-SNE component 1")
    ax.set_ylabel("t-SNE component 2")
    ax.legend(title="Ground-truth class", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return coordinates


def _save_attribution_examples(curves, attributions, labels, predictions,
                               path, max_examples_per_class):
    figure, axes = plt.subplots(
        N_CLASSES, 1, figsize=(12, 2.0 * N_CLASSES), sharex=True)
    for class_index, (axis, class_name) in enumerate(zip(axes, CLASS_ORDER)):
        candidates = np.flatnonzero(
            (labels == class_index) & (predictions == class_index))
        if len(candidates) == 0:
            axis.text(0.5, 0.5, "No correctly classified test example",
                      ha="center", va="center", transform=axis.transAxes)
            axis.set_ylabel(class_name)
            continue
        ranked = sorted(
            candidates,
            key=lambda index: float(np.max(np.abs(attributions[index]))),
            reverse=True,
        )[:max_examples_per_class]
        for rank, index in enumerate(ranked, start=1):
            displacement = curves[index, 0] * GLOBAL_SCALE
            attribution = attributions[index].sum(axis=0)
            attribution = attribution / (
                np.max(np.abs(attribution)) + 1e-12)
            axis.plot(
                GRID, displacement,
                alpha=0.85, linewidth=1.0,
                label="Test example %d" % rank)
            axis.fill_between(
                GRID, displacement.min(), displacement.max(),
                where=attribution >= 0, color="tab:red", alpha=0.08)
            axis.plot(
                GRID,
                displacement.min() + attribution *
                (displacement.max() - displacement.min()) * 0.2,
                alpha=0.75, linewidth=0.8, linestyle="--")
        axis.set_ylabel(class_name)
        axis.set_title(
            CLASS_SHAPE_CUES[class_name], fontsize=8, loc="left")
        if ranked:
            axis.legend(loc="upper right", fontsize=7, frameon=False)
    axes[-1].set_xlabel("Elapsed time since 30-minute re-zero (min)")
    figure.supylabel("Displacement (mm)")
    figure.suptitle(
        "Sequence-branch Integrated Gradients on correctly classified test curves\n"
        "Dashed trace: signed attribution rescaled for display",
        y=1.002)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def _sequence_integrated_gradients(model, curves, targets, steps, batch_size):
    if steps < 2:
        raise ValueError("Integrated Gradients requires at least two steps")
    attributions = np.empty(tuple(curves.shape), dtype=np.float32)
    alphas = torch.linspace(0.0, 1.0, steps, device=curves.device)
    weights = torch.ones(steps, device=curves.device)
    weights[[0, -1]] = 0.5
    weights /= steps - 1
    model.eval()
    with torch.backends.cudnn.flags(enabled=False):
        for start in range(0, len(curves), batch_size):
            stop = min(start + batch_size, len(curves))
            inputs = curves[start:stop]
            target = targets[start:stop]
            gradient = torch.zeros_like(inputs)
            for alpha, weight in zip(alphas, weights):
                scaled = (inputs * alpha).detach().requires_grad_(True)
                logits = model(scaled)
                selected = logits.gather(1, target[:, None]).sum()
                gradient += torch.autograd.grad(selected, scaled)[0] * weight
            attributions[start:stop] = (
                inputs * gradient).detach().cpu().numpy()
    if not np.isfinite(attributions).all():
        raise FloatingPointError("Integrated Gradients produced non-finite values")
    return attributions


def _sequence_complexity(model, sequence_length, device, seed):
    operations = {"macs": 0}
    handles = []
    for module in model.modules():
        if isinstance(module, torch.nn.Conv1d):
            handles.append(module.register_forward_hook(
                lambda layer, _inputs, output: operations.__setitem__(
                    "macs", operations["macs"] + output.numel()
                    * (layer.in_channels // layer.groups)
                    * layer.kernel_size[0])))
        elif isinstance(module, torch.nn.Linear):
            handles.append(module.register_forward_hook(
                lambda layer, _inputs, output: operations.__setitem__(
                    "macs", operations["macs"]
                    + output.numel() * layer.in_features)))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, sequence_length, device=device))
    for handle in handles:
        handle.remove()
    gru = model.sequence_encoder
    pooled_length = (sequence_length + 3) // 4
    gru_macs = (pooled_length * 3 * gru.hidden_size
                * (gru.input_size + gru.hidden_size)
                * (2 if gru.bidirectional else 1))
    macs = operations["macs"] + gru_macs
    return {
        "seed": seed,
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
        "approximate_macs_per_curve": int(macs),
        "approximate_flops_per_curve": int(2 * macs),
        "flop_counting_note": (
            "Two FLOPs per MAC; Conv1d/Linear hooks and analytical GRU "
            "matrix products; excludes elementwise operations."),
    }


def _save_tree_importance_plot(rows, path):
    top = list(reversed(sorted(
        rows, key=lambda row: row["mean_gain"], reverse=True)[:20]))
    fig, axis = plt.subplots(figsize=(10, 8))
    axis.barh(
        [row["feature"] for row in top],
        [row["mean_gain"] for row in top], color="tab:blue")
    axis.set_xlabel("Mean XGBoost gain across seeds")
    axis.set_title("CoalCurve-ST XGBoost descriptor importance")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_e7(epochs, device, seeds, ig_steps, ig_batch_size,
           max_examples_per_class):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for E7")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("E7 requires a CUDA device")
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device())
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)

    print("Loading the official train/test split")
    data = load_dataset()
    train_indices = np.flatnonzero(data["splits"] == "train")
    test_indices = np.flatnonzero(data["splits"] == "test")
    if len(test_indices) < 4:
        raise ValueError("At least four official test curves are required")
    raw_morphology = extract_morphology_features(data["X"][:, :, 0])
    tree_features = extract_tree_features(data)
    per_seed = []
    operation_rows = []
    gains_by_seed = []
    for seed in seeds:
        print("Training CoalCurve-ST analysis model, seed %d" % seed)
        fitted = fit_predict_seed(
            data, train_indices, test_indices, seed, epochs, device,
            raw_tree_features=tree_features,
            raw_morphology=raw_morphology)
        model = fitted["sequence_model"]
        prepared_curves = fitted["prepared_curves"]
        test_curves = torch.as_tensor(prepared_curves[test_indices], device=device)
        targets = torch.as_tensor(
            data["y"][test_indices], dtype=torch.long, device=device)
        attributions = _sequence_integrated_gradients(
            model, test_curves, targets, ig_steps, ig_batch_size)
        model.eval()
        with torch.no_grad():
            embeddings = model.embeddings(test_curves).cpu().numpy()
        booster = fitted["tree_model"]
        feature_gains = np.zeros(tree_features.shape[1], dtype=np.float64)
        for feature, gain in booster.get_score(importance_type="gain").items():
            feature_index = int(feature[1:])
            if feature_index >= len(feature_gains):
                raise ValueError("XGBoost returned an invalid feature index")
            feature_gains[feature_index] = float(gain)
        gains_by_seed.append(feature_gains)
        per_seed.append({
            "seed": seed,
            "sequence_ig": attributions,
            "embeddings": embeddings,
            "predictions": fitted["probabilities"].argmax(axis=1),
            "probabilities": fitted["probabilities"],
            "raw_curves": data["X"][test_indices],
            "best_epoch": fitted["best_epoch"],
            "validation_macro_f1": fitted["validation_score"],
            "xgboost_rounds": fitted["xgboost_rounds"],
            "tree_weight": fitted["tree_weight"],
        })
        complexity = _sequence_complexity(
            model, data["X"].shape[1], device, seed)
        tree_dump = booster.get_dump()
        complexity.update({
            "xgboost_descriptor_count": int(tree_features.shape[1]),
            "xgboost_boosting_rounds": int(fitted["xgboost_rounds"]),
            "xgboost_tree_count": len(tree_dump),
            "xgboost_total_nodes": sum(
                len(tree.splitlines()) for tree in tree_dump),
        })
        operation_rows.append(complexity)

    os.makedirs(RESULT_DIR, exist_ok=True)
    first = per_seed[0]
    sequence_attributions = np.mean(
        [entry["sequence_ig"] for entry in per_seed], axis=0)
    aggregate_probabilities = np.mean(
        [entry["probabilities"] for entry in per_seed], axis=0)
    aggregate_predictions = aggregate_probabilities.argmax(axis=1)
    mean_gains = np.mean(gains_by_seed, axis=0)
    feature_names = (
        ["descriptor_" + name for name in FEATURE_NAMES]
        + ["morphology_" + name for name in MORPHOLOGY_FEATURE_NAMES])
    if len(feature_names) != len(mean_gains):
        raise ValueError("CoalCurve-ST descriptor names do not match features")
    importance_rows = [{
        "feature_index": index,
        "feature": name,
        "mean_gain": float(mean_gains[index]),
    } for index, name in enumerate(feature_names)]
    _write_csv(
        os.path.join(RESULT_DIR, "table7_xgboost_feature_importance.csv"),
        sorted(importance_rows, key=lambda row: row["mean_gain"], reverse=True))

    attribution_rows = []
    for index, (row_id, label, prediction) in enumerate(zip(
            data["ids"][test_indices], data["y"][test_indices],
            aggregate_predictions)):
        row = {
            "row_id": int(row_id),
            "true_class": CLASS_ORDER[int(label)],
            "ensemble_prediction": CLASS_ORDER[int(prediction)],
        }
        for channel, channel_name in enumerate(
                ("displacement", "derivative", "observed_mask")):
            attribution = sequence_attributions[index, channel]
            row[channel_name + "_mean_absolute_ig"] = float(
                np.mean(np.abs(attribution)))
            row[channel_name + "_mean_signed_ig"] = float(np.mean(attribution))
        attribution_rows.append(row)
    _write_csv(
        os.path.join(RESULT_DIR, "table7_test_attributions.csv"),
        attribution_rows)
    class_profile_rows = []
    test_labels = data["y"][test_indices]
    for class_index, class_name in enumerate(CLASS_ORDER):
        class_mask = test_labels == class_index
        if not np.any(class_mask):
            continue
        class_attributions = sequence_attributions[class_mask]
        for time_index, elapsed_time in enumerate(GRID):
            displacement_values = class_attributions[:, 0, time_index]
            derivative_values = class_attributions[:, 1, time_index]
            mask_values = class_attributions[:, 2, time_index]
            class_profile_rows.append({
                "class": class_name,
                "shape_cue": CLASS_SHAPE_CUES[class_name],
                "n_test_curves": int(class_mask.sum()),
                "elapsed_time_min": float(elapsed_time),
                "displacement_mean_signed_ig": float(
                    np.mean(displacement_values)),
                "displacement_mean_absolute_ig": float(
                    np.mean(np.abs(displacement_values))),
                "derivative_mean_signed_ig": float(
                    np.mean(derivative_values)),
                "derivative_mean_absolute_ig": float(
                    np.mean(np.abs(derivative_values))),
                "observed_mask_mean_signed_ig": float(np.mean(mask_values)),
                "observed_mask_mean_absolute_ig": float(np.mean(np.abs(mask_values))),
            })
    _write_csv(
        os.path.join(RESULT_DIR, "table7_class_attribution_profiles.csv"),
        class_profile_rows)
    _write_csv(
        os.path.join(RESULT_DIR, "table7_model_complexity.csv"),
        operation_rows)
    _write_csv(
        os.path.join(RESULT_DIR, "table7_training_selection.csv"),
        [{
            "seed": entry["seed"],
            "best_epoch": entry["best_epoch"],
            "validation_macro_f1": entry["validation_macro_f1"],
            "xgboost_rounds": entry["xgboost_rounds"],
            "selected_tree_weight": entry["tree_weight"],
        } for entry in per_seed])

    _save_tree_importance_plot(
        importance_rows,
        os.path.join(RESULT_DIR, "figure6a_xgboost_importance.pdf"))
    coordinates = _save_embedding_plot(
        first["embeddings"], data["y"][test_indices],
        os.path.join(RESULT_DIR, "figure6b_sequence_embeddings_tsne.pdf"),
        first["seed"])
    _save_attribution_examples(
        first["raw_curves"].transpose(0, 2, 1),
        first["sequence_ig"], data["y"][test_indices],
        first["predictions"],
        os.path.join(RESULT_DIR, "figure6c_sequence_attributions.pdf"),
        max_examples_per_class)
    embedding_rows = [{
        "row_id": int(row_id),
        "true_class": CLASS_ORDER[int(label)],
        "tsne_component_1": float(point[0]),
        "tsne_component_2": float(point[1]),
    } for row_id, label, point in zip(
        data["ids"][test_indices], data["y"][test_indices], coordinates)]
    _write_csv(
        os.path.join(RESULT_DIR, "table7_test_embeddings.csv"), embedding_rows)
    print("E7 CoalCurve-ST interpretability outputs written to %s" % RESULT_DIR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--ig-steps", type=int, default=32)
    parser.add_argument("--ig-batch-size", type=int, default=8)
    parser.add_argument("--max-examples-per-class", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.ig_steps < 2:
        parser.error("--ig-steps must be at least 2")
    if args.ig_batch_size < 1 or args.max_examples_per_class < 1:
        parser.error("Batch size and examples per class must be positive")
    if not args.seeds or any(seed not in SEEDS for seed in args.seeds):
        parser.error("Seeds must be a non-empty subset of %s" % SEEDS)
    run_e7(
        args.epochs, args.device, args.seeds, args.ig_steps,
        args.ig_batch_size, args.max_examples_per_class)


if __name__ == "__main__":
    main()
