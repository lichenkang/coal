#!/usr/bin/env python3
"""Compare saved validation predictions using matching seed and row IDs."""

import argparse
import csv
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e2"))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from common import CLASS_ORDER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    if not args.run_name.isascii() or not all(c.isalnum() or c in "_-" for c in args.run_name):
        parser.error("invalid run name")
    root = HERE / "runs" / args.run_name
    results = pd.read_csv(root / "per_seed.csv")
    old = pd.read_csv(
        HERE.parent / "mfcs_net" / "runs" / "validation_v1" / "validation_predictions.csv")
    rows, class_rows = [], []
    for seed in sorted(results.seed.unique()):
        models = {
            "MFCS-Net": old[old.seed == seed],
            "scratch": pd.read_csv(root / f"seed_{seed}_scratch_predictions.csv"),
            "pretrained": pd.read_csv(root / f"seed_{seed}_pretrained_predictions.csv"),
        }
        reference = None
        for name, frame in models.items():
            if frame.row_id.duplicated().any():
                raise ValueError(f"{name}, seed {seed}: duplicate row IDs")
            ordered = frame.set_index("row_id").sort_index()
            truth = ordered["true_label"]
            if reference is None:
                reference = ordered[["true_label", "group"]]
            elif not reference.equals(ordered[["true_label", "group"]]):
                raise ValueError(f"{name}, seed {seed}: row/label/group mismatch")
            pred = ordered["prediction"]
            if not set(truth).union(set(pred)).issubset(CLASS_ORDER):
                raise ValueError("Unknown class in predictions")
            scores = f1_score(truth, pred, labels=CLASS_ORDER, average=None, zero_division=0)
            rows.append({"seed": int(seed), "model": name, "n": len(ordered),
                         "macro_f1": float(np.mean(scores)),
                         "accuracy": float(accuracy_score(truth, pred))})
            for label, score in zip(CLASS_ORDER, scores):
                class_rows.append({"seed": int(seed), "model": name, "class": label,
                                   "support": int((truth == label).sum()), "f1": float(score)})
    for filename, values in [("comparison_by_seed.csv", rows), ("comparison_per_class.csv", class_rows)]:
        path = root / filename
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=values[0].keys())
            writer.writeheader()
            writer.writerows(values)
    table = pd.DataFrame(rows)
    print(table.pivot(index="seed", columns="model", values="macro_f1").to_string())
    print("\nSummary:")
    print(table.groupby("model").macro_f1.agg(["mean", "std"]).to_string())


if __name__ == "__main__":
    main()
