#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R1-1 statistical evidence without touching original experiment code."""

import argparse
import csv
import json
import os
from math import erf, sqrt

import numpy as np


CLASS_ORDER = [
    "Zigzag", "Mountain", "Mountain-zigzag mixed", "Smooth descending",
    "Micro-wave", "Waveform", "Smooth sloping", "Zigzag-mountain mixed", "Invalid",
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_ORDER)}


def macro_f1(y_true, y_pred):
    labels = list(range(len(CLASS_ORDER)))
    scores = []
    for label in labels:
        tp = int(np.sum((y_true == label) & (y_pred == label)))
        fp = int(np.sum((y_true != label) & (y_pred == label)))
        fn = int(np.sum((y_true == label) & (y_pred != label)))
        denom = 2 * tp + fp + fn
        scores.append((2 * tp / denom) if denom else 0.0)
    return float(np.mean(scores))


def mcnemar(y_true, pred_a, pred_b):
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    b01 = int(np.sum((~a_ok) & b_ok))
    b10 = int(np.sum(a_ok & (~b_ok)))
    n = b01 + b10
    if n == 0:
        return {"b01": b01, "b10": b10, "chi2": 0.0, "p_value": 1.0}
    chi2 = (abs(b01 - b10) - 1.0) ** 2 / n
    # df=1 survival function: 1 - erf(sqrt(x/2))
    p = max(0.0, min(1.0, 1.0 - erf(sqrt(chi2 / 2.0))))
    return {"b01": b01, "b10": b10, "chi2": float(chi2), "p_value": float(p)}


def read_predictions(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty prediction file: {path}")
    required = {"row_id", "true_label", "CoalCurve-ST", "xgboost"}
    missing = required - set(rows[0].keys())
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    row_ids = np.asarray([int(r["row_id"]) for r in rows], dtype=np.int64)
    y_true = np.asarray([CLASS_TO_IDX[r["true_label"]] for r in rows], dtype=np.int64)
    y_st = np.asarray([CLASS_TO_IDX[r["CoalCurve-ST"]] for r in rows], dtype=np.int64)
    y_xgb = np.asarray([CLASS_TO_IDX[r["xgboost"]] for r in rows], dtype=np.int64)
    return row_ids, y_true, y_st, y_xgb


def read_groups_from_cache(cache_path):
    cache = np.load(cache_path, allow_pickle=False)
    ids = cache["ids"].astype(np.int64)
    groups = cache["groups"]
    return {int(i): str(g) for i, g in zip(ids, groups)}


def grouped_bootstrap_delta_macro_f1(y_true, y_st, y_xgb, groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    group_to_idx = {
        g: np.flatnonzero(groups == g) for g in unique_groups
    }

    point = macro_f1(y_true, y_st) - macro_f1(y_true, y_xgb)
    deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        sampled_idx = np.concatenate([group_to_idx[g] for g in sampled_groups])
        deltas[i] = (
            macro_f1(y_true[sampled_idx], y_st[sampled_idx])
            - macro_f1(y_true[sampled_idx], y_xgb[sampled_idx])
        )
    low, high = np.percentile(deltas, [2.5, 97.5])
    return float(point), float(low), float(high)


def maybe_seed_stability(details_json):
    if not os.path.isfile(details_json):
        return []
    with open(details_json, encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for model in ("CoalCurve-ST", "xgboost"):
        row = {"model": model}
        vals = data.get(model, {}).get("per_seed_macro_f1", [])
        if vals:
            arr = np.asarray(vals, dtype=np.float64)
            row["seed_macro_f1_mean"] = float(np.mean(arr))
            row["seed_macro_f1_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        else:
            row["seed_macro_f1_mean"] = ""
            row["seed_macro_f1_std"] = ""
        out.append(row)
    return out


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write empty csv: {path}")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    row_ids, y_true, y_st, y_xgb = read_predictions(args.predictions)
    id_to_group = read_groups_from_cache(args.cache)
    groups = np.asarray([id_to_group[int(i)] for i in row_ids])

    point, low, high = grouped_bootstrap_delta_macro_f1(
        y_true, y_st, y_xgb, groups, args.n_boot, args.seed)
    write_csv(
        os.path.join(args.outdir, "r1_macro_f1_group_bootstrap.csv"),
        [{
            "n_test_rows": len(y_true),
            "n_unique_groups": len(np.unique(groups)),
            "delta_macro_f1_coalcurve_minus_xgboost": point,
            "ci95_low": low,
            "ci95_high": high,
            "n_bootstrap": args.n_boot,
            "bootstrap_seed": args.seed,
        }],
    )

    test = mcnemar(y_true, y_st, y_xgb)
    write_csv(
        os.path.join(args.outdir, "r1_accuracy_mcnemar.csv"),
        [{
            "n_test_rows": len(y_true),
            **test,
            "note": "McNemar tests paired correctness (accuracy), not macro-F1.",
        }],
    )

    details_json = os.path.join(
        os.path.dirname(os.path.dirname(args.predictions)),
        "e2_output",
        "table2_details.json",
    )
    rows = maybe_seed_stability(details_json)
    if rows:
        write_csv(
            os.path.join(args.outdir, "r1_seed_stability_from_e2_details.csv"),
            rows,
        )

    print("R1 statistics written to:", args.outdir)


if __name__ == "__main__":
    main()

