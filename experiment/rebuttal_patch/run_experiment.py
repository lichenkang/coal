#!/usr/bin/env python3
"""Compare masked-pretrained and supervised-only cross-patch transformers."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e2"))

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score

from common import CACHE_PATH, CLASS_ORDER, SEEDS
from training_utils import (augment_curves, case_batches, fit_robust_scaler,
                            grouped_train_validation_split, load_dataset,
                            prepare_sequence_inputs, seed_everything)
from model import PatchCrossTransformer, random_patch_mask


def build_model(args, length, device):
    return PatchCrossTransformer(
        length=length, patch_size=args.patch_size, width=args.width,
        heads=4, layers=args.layers).to(device)


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"No data to write: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def predict(model, curves, indices, device):
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            batch = torch.as_tensor(curves[indices[start:start + 128]], device=device)
            chunks.append(model(batch).softmax(dim=-1).cpu().numpy())
    return np.concatenate(chunks)


def pretrain(model, curves, indices, cases, seed, device, args):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    history = []
    for epoch in range(1, args.pretrain_epochs + 1):
        model.train()
        rng = np.random.default_rng(seed + epoch)
        total, count = 0.0, 0
        for idx in case_batches(indices, cases, args.batch_cases, rng, True):
            batch = torch.as_tensor(curves[idx], device=device)
            _, observed = model.patchify(batch)
            mask = random_patch_mask(observed, ratio=0.5)
            loss = model.reconstruct(batch, mask)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite pretraining loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(idx)
            count += len(idx)
        history.append({"epoch": epoch, "train_masked_mse": total / count})
        print(f"  pretrain epoch={epoch} masked_mse={total/count:.5f}", flush=True)
    return history


def fit_variant(data, seed, variant, args, device, outdir):
    train = np.flatnonzero(data["splits"] == "train")
    inner, validation = grouped_train_validation_split(
        train, data["groups"], data["y"], seed)
    curves, scale = prepare_sequence_inputs(data, inner)
    seed_everything(seed)
    model = build_model(args, curves.shape[-1], device)
    if variant == "pretrained":
        history = pretrain(model, curves, inner, data["cases"], seed, device, args)
        write_rows(outdir / f"seed_{seed}_{variant}_pretrain.csv", history)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)
    checkpoint = outdir / f"seed_{seed}_{variant}.pt"
    best, best_epoch, stale = -1.0, 0, 0
    history = []
    median, iqr = fit_robust_scaler(data["X"][inner, :, :2], axis=(0, 1))
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng = np.random.default_rng(seed + epoch)
        total, count = 0.0, 0
        for idx in case_batches(inner, data["cases"], args.batch_cases, rng, True):
            x = torch.as_tensor(curves[idx], device=device)
            y = torch.as_tensor(data["y"][idx], dtype=torch.long, device=device)
            x = augment_curves(x, 0.5 * 0.0533 / 10.0 / scale)
            loss = F.cross_entropy(model(x), y, label_smoothing=0.02)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite classification loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(idx)
            count += len(idx)
        scheduler.step()
        probabilities = predict(model, curves, validation, device)
        truth = data["y"][validation]
        predicted = probabilities.argmax(axis=1)
        score = f1_score(truth, predicted, labels=list(range(len(CLASS_ORDER))),
                         average="macro", zero_division=0)
        accuracy = accuracy_score(truth, predicted)
        history.append({"epoch": epoch, "train_loss": total/count,
                        "validation_macro_f1": score, "validation_accuracy": accuracy})
        if score > best:
            best, best_epoch, stale = score, epoch, 0
            torch.save({
                "model": model.state_dict(), "seed": seed, "variant": variant,
                "best_epoch": epoch, "median": median, "iqr": iqr,
                "length": curves.shape[-1], "patch_size": args.patch_size,
                "width": args.width, "layers": args.layers,
                "class_order": CLASS_ORDER,
            }, checkpoint)
        else:
            stale += 1
        print(f"seed={seed} {variant} epoch={epoch} val_f1={score:.4f} best={best:.4f}",
              flush=True)
        if stale >= args.patience:
            break
    write_rows(outdir / f"seed_{seed}_{variant}_history.csv", history)
    model.load_state_dict(torch.load(checkpoint, map_location=device)["model"])
    probabilities = predict(model, curves, validation, device)
    predicted = probabilities.argmax(axis=1)
    rows = []
    for idx, probability, label in zip(validation, probabilities, predicted):
        row = {"seed": seed, "variant": variant, "row_id": int(data["ids"][idx]),
               "group": str(data["groups"][idx]),
               "true_label": CLASS_ORDER[int(data["y"][idx])],
               "prediction": CLASS_ORDER[int(label)]}
        row.update({f"prob_{name}": float(value)
                    for name, value in zip(CLASS_ORDER, probability)})
        rows.append(row)
    write_rows(outdir / f"seed_{seed}_{variant}_predictions.csv", rows)
    return {"seed": seed, "variant": variant, "best_epoch": best_epoch,
            "validation_macro_f1": best, "validation_accuracy": accuracy_score(
                data["y"][validation], predicted), "n_train": len(inner),
            "n_validation": len(validation)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--variants", nargs="+", choices=["scratch", "pretrained"],
                        default=["scratch", "pretrained"])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-cases", type=int, default=32)
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=7e-4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("invalid run name")
    if min(args.epochs, args.pretrain_epochs, args.patience, args.batch_cases,
           args.layers) < 1 or args.patch_size < 2 or args.width < 4 or args.width % 4:
        parser.error("invalid training or model dimensions")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("learning rate must be finite and positive")
    if len(set(args.seeds)) != len(args.seeds) or any(s not in SEEDS for s in args.seeds):
        parser.error(f"seeds must be unique and drawn from {SEEDS}")
    if len(set(args.variants)) != len(args.variants):
        parser.error("variants must be unique")
    if not os.path.isfile(CACHE_PATH):
        raise FileNotFoundError(f"Existing read-only cache required: {CACHE_PATH}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    data = load_dataset()
    outdir = HERE / "runs" / args.run_name
    outdir.mkdir(parents=True, exist_ok=False)
    with (outdir / "config.json").open("w", encoding="utf-8") as stream:
        json.dump({**vars(args), "classes": CLASS_ORDER,
                   "torch_version": torch.__version__}, stream,
                  ensure_ascii=False, indent=2)
    results = []
    for seed in args.seeds:
        for variant in args.variants:
            results.append(fit_variant(data, seed, variant, args, device, outdir))
            write_rows(outdir / "per_seed.csv", results)
    print(f"Completed: {outdir}", flush=True)


if __name__ == "__main__":
    main()
