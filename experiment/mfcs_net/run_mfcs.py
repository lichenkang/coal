#!/usr/bin/env python3
"""Train MFCS-Net using the existing grouped data protocol."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
E2_DIR = HERE.parent / "e2"
sys.path.insert(0, str(E2_DIR))

import numpy as np
import torch
from torch.nn import functional as F

from common import (CACHE_PATH, CLASS_ORDER, CLASS_TO_FACTORS, N_OSC,
                    N_TREND, SEEDS, t1_metrics)
from training_utils import (augment_curves, case_batches, fit_robust_scaler,
                            grouped_train_validation_split, load_dataset,
                            prepare_sequence_inputs, seed_everything)
from mfcs_model import MFCSNet

TREND_TARGETS = torch.tensor(
    [CLASS_TO_FACTORS[name][0] for name in CLASS_ORDER], dtype=torch.long)
OSC_TARGETS = torch.tensor(
    [CLASS_TO_FACTORS[name][1] for name in CLASS_ORDER], dtype=torch.long)


def make_model(args, device):
    return MFCSNet(
        n_classes=len(CLASS_ORDER), n_trend=N_TREND, n_oscillation=N_OSC,
        width=args.width, cross_attention=not args.no_cross_attention,
    ).to(device)


def run_epoch(model, curves, labels, indices, cases, optimizer, seed, device,
              batch_cases, noise_bound, aux_weight):
    model.train()
    rng = np.random.default_rng(seed)
    trend_targets = TREND_TARGETS.to(device)
    osc_targets = OSC_TARGETS.to(device)
    total_loss, total_rows = 0.0, 0
    for batch in case_batches(indices, cases, batch_cases, rng, shuffle=True):
        x = torch.as_tensor(curves[batch], device=device)
        y = torch.as_tensor(labels[batch], dtype=torch.long, device=device)
        x = augment_curves(x, noise_bound)
        outputs = model(x)
        loss = F.cross_entropy(outputs["class_logits"], y, label_smoothing=0.02)
        if aux_weight:
            loss = loss + aux_weight * (
                F.cross_entropy(outputs["trend_logits"], trend_targets[y])
                + F.cross_entropy(outputs["oscillation_logits"], osc_targets[y]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += float(loss.detach()) * len(batch)
        total_rows += len(batch)
    if not total_rows:
        raise ValueError("Training split is empty")
    return total_loss / total_rows


@torch.no_grad()
def predict(model, curves, indices, device, batch_size):
    model.eval()
    chunks = []
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        x = torch.as_tensor(curves[batch], device=device)
        chunks.append(model(x)["class_logits"].softmax(dim=1).cpu().numpy())
    if not chunks:
        raise ValueError("Prediction split is empty")
    return np.concatenate(chunks)


def get_scaler(data, indices):
    raw = data["X"].transpose(0, 2, 1)
    return fit_robust_scaler(raw[indices, :2], axis=(0, 2))


def save_checkpoint(path, model, data, indices, seed, epoch, args):
    median, scale = get_scaler(data, indices)
    torch.save({
        "state_dict": model.state_dict(),
        "median": median,
        "scale": scale,
        "classes": CLASS_ORDER,
        "seed": seed,
        "epoch": epoch,
        "model_width": args.width,
        "cross_attention": not args.no_cross_attention,
        "preprocessing": "training-partition median/IQR, clipped to [-10,10]",
    }, path)


def train_seed(data, train_indices, test_indices, seed, args, device, outdir):
    inner_train, validation = grouped_train_validation_split(
        train_indices, data["groups"], data["y"], seed)
    curves, scale = prepare_sequence_inputs(data, inner_train)
    seed_everything(seed)
    model = make_model(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)
    best_score, best_epoch, stale = -1.0, 0, 0
    history = []
    checkpoint = outdir / f"seed_{seed}_validation.pt"
    for epoch in range(1, args.epochs + 1):
        loss = run_epoch(
            model, curves, data["y"], inner_train, data["cases"], optimizer,
            seed + epoch, device, args.batch_cases, 0.5 * 0.0533 / 10.0 / scale,
            args.aux_weight)
        scheduler.step()
        probabilities = predict(model, curves, validation, device, args.eval_batch_size)
        metrics = t1_metrics(data["y"][validation], probabilities.argmax(axis=1))["with_invalid"]
        score = metrics["macro_f1"]
        if not np.isfinite(loss) or not np.isfinite(score):
            raise FloatingPointError("Non-finite training loss or validation score")
        history.append({"seed": seed, "epoch": epoch, "train_loss": loss,
                        "validation_macro_f1": score,
                        "validation_accuracy": metrics["accuracy"]})
        print(f"seed={seed} epoch={epoch} loss={loss:.4f} validation_macro_f1={score:.4f}",
              flush=True)
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            save_checkpoint(checkpoint, model, data, inner_train, seed, epoch, args)
        else:
            stale += 1
            if stale >= args.patience:
                break

    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["state_dict"])
    validation_probabilities = predict(
        model, curves, validation, device, args.eval_batch_size)
    validation_rows = prediction_rows(
        data, validation, seed, validation_probabilities)
    result = {"seed": seed, "best_epoch": best_epoch,
              "validation_macro_f1": best_score,
              "n_inner_train": len(inner_train), "n_validation": len(validation)}
    if not args.evaluate_test:
        return result, history, validation_rows, None

    # Refit on all training curves for the validation-selected epoch count.
    full_curves, full_scale = prepare_sequence_inputs(data, train_indices)
    seed_everything(seed)
    model = make_model(args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=best_epoch)
    for epoch in range(1, best_epoch + 1):
        loss = run_epoch(
            model, full_curves, data["y"], train_indices, data["cases"], optimizer,
            seed + epoch, device, args.batch_cases,
            0.5 * 0.0533 / 10.0 / full_scale, args.aux_weight)
        if not np.isfinite(loss):
            raise FloatingPointError("Non-finite refit training loss")
        scheduler.step()
    save_checkpoint(outdir / f"seed_{seed}_refit.pt", model, data,
                    train_indices, seed, best_epoch, args)
    probabilities = predict(model, full_curves, test_indices, device, args.eval_batch_size)
    metrics = t1_metrics(data["y"][test_indices], probabilities.argmax(axis=1))["with_invalid"]
    result.update({"test_macro_f1": metrics["macro_f1"],
                   "test_accuracy": metrics["accuracy"],
                   "test_balanced_accuracy": metrics["balanced_acc"]})
    return result, history, validation_rows, probabilities


def prediction_rows(data, indices, seed, probabilities):
    rows = []
    for index, probability in zip(indices, probabilities):
        row = {
            "row_id": int(data["ids"][index]),
            "group": str(data["groups"][index]),
            "seed": seed,
            "true_label": CLASS_ORDER[int(data["y"][index])],
            "prediction": CLASS_ORDER[int(probability.argmax())],
        }
        row.update({f"prob_{name}": float(value)
                    for name, value in zip(CLASS_ORDER, probability)})
        rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No data to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(data, args, outdir):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    train_indices = np.flatnonzero(data["splits"] == "train")
    test_indices = np.flatnonzero(data["splits"] == "test")
    if not len(train_indices) or not len(test_indices):
        raise ValueError("Both train and test splits must be non-empty")
    overlap = set(data["groups"][train_indices]) & set(data["groups"][test_indices])
    if overlap:
        raise ValueError(f"Train/test group leakage: {len(overlap)} groups")
    config = vars(args).copy()
    config.update({"class_order": CLASS_ORDER,
                   "n_train": len(train_indices), "n_test": len(test_indices),
                   "device_used": str(device), "torch_version": torch.__version__})
    with (outdir / "config.json").open("w", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
    results, histories, validation_rows, test_probabilities = [], [], [], []
    for seed in args.seeds:
        result, history, validation, test = train_seed(
            data, train_indices, test_indices, seed, args, device, outdir)
        results.append(result)
        histories.extend(history)
        validation_rows.extend(validation)
        if test is not None:
            test_probabilities.append(test)
    write_csv(outdir / "per_seed.csv", results)
    write_csv(outdir / "training_history.csv", histories)
    write_csv(outdir / "validation_predictions.csv", validation_rows)
    if args.evaluate_test:
        rows = []
        for seed, probs in zip(args.seeds, test_probabilities):
            rows.extend(prediction_rows(data, test_indices, seed, probs))
        mean_probs = np.mean(test_probabilities, axis=0)
        rows.extend(prediction_rows(data, test_indices, "ensemble", mean_probs))
        write_csv(outdir / "test_predictions.csv", rows)
        metrics = t1_metrics(data["y"][test_indices], mean_probs.argmax(axis=1))["with_invalid"]
        f1_values = [row["test_macro_f1"] for row in results]
        write_csv(outdir / "test_summary.csv", [{
            "n_test": len(test_indices), "n_seeds": len(args.seeds),
            "macro_f1_mean": float(np.mean(f1_values)),
            "macro_f1_std": float(np.std(f1_values, ddof=1)) if len(f1_values) > 1 else "",
            "ensemble_macro_f1": metrics["macro_f1"],
            "ensemble_accuracy": metrics["accuracy"],
            "ensemble_balanced_accuracy": metrics["balanced_acc"],
        }])
        write_csv(outdir / "per_class_f1.csv", [
            {"class": name, "ensemble_f1": float(value)}
            for name, value in zip(CLASS_ORDER, metrics["per_class_f1"])
        ])
    print(f"Results saved in {outdir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True,
                        help="New run name, under mfcs_net/runs/")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-cases", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--aux-weight", type=float, default=0.2)
    parser.add_argument("--no-cross-attention", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Refit on full train and evaluate held-out test")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("run-name must contain only letters, digits, underscore or hyphen")
    if min(args.epochs, args.patience, args.batch_cases, args.eval_batch_size) < 1:
        parser.error("epochs, patience and batch sizes must be positive")
    if args.width < 4 or args.width % 4:
        parser.error("width must be positive and divisible by 4")
    if not np.isfinite(args.lr) or args.lr <= 0 or not np.isfinite(args.aux_weight) or args.aux_weight < 0:
        parser.error("lr must be positive and aux-weight non-negative")
    if len(set(args.seeds)) != len(args.seeds) or any(seed not in SEEDS for seed in args.seeds):
        parser.error(f"seeds must be unique and selected from {SEEDS}")
    if not os.path.isfile(CACHE_PATH):
        raise FileNotFoundError(f"Existing read-only E2 cache required: {CACHE_PATH}")
    data = load_dataset()
    outdir = HERE / "runs" / args.run_name
    outdir.mkdir(parents=True, exist_ok=False)
    run(data, args, outdir)


if __name__ == "__main__":
    main()
