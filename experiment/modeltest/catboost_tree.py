#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E2-compliant CatBoost candidate using fixed curve morphology descriptors."""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
E2_DIR = os.path.join(ROOT, "experiment", "e2")
if E2_DIR not in sys.path:
    sys.path.insert(0, E2_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from modeltest_utils import (  # noqa: E402
    MODELTEST_OUT_DIR, SEEDS, load_e2_dataset, save_results, validate_seeds,
)
from features import extract_features  # noqa: E402
from training_utils import (  # noqa: E402
    extract_morphology_features, grouped_train_validation_split,
    seed_everything,
)


def descriptor_matrix(curves):
    hand = extract_features(curves)
    morphology = extract_morphology_features(curves[:, :, 0])
    features = np.concatenate((hand, morphology), axis=1).astype(np.float32)
    if features.shape[1] != 136:
        raise ValueError(
            "The E2 design requires 136 CatBoost descriptors, got %d"
            % features.shape[1])
    if not np.isfinite(features).all():
        raise ValueError("CatBoost curve descriptors contain non-finite values")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--task-type", choices=("GPU", "CPU"), default="GPU")
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--early-stopping-rounds", type=int, default=100)
    args = parser.parse_args()
    if args.iterations < 1 or args.depth < 1 or args.early_stopping_rounds < 1:
        parser.error("iterations, depth, and early-stopping-rounds must be positive")
    seeds = validate_seeds(parser, args.seeds)
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise RuntimeError(
            "CatBoost is required. Install it with: "
            "python -m pip install -r experiment/modeltest/requirements.txt"
        ) from exc

    data, train_indices, test_indices = load_e2_dataset()
    print("Extracting fixed, label-free curve descriptors", flush=True)
    features = descriptor_matrix(data["X"])
    print(
        "CatBoost: %d descriptors; %d train, %d test; task_type=%s"
        % (features.shape[1], len(train_indices), len(test_indices),
           args.task_type),
        flush=True)

    predictions_by_seed = {}
    output_dir = os.path.join(MODELTEST_OUT_DIR, "catboost_tree", "models")
    os.makedirs(output_dir, exist_ok=True)
    for seed in seeds:
        seed_everything(seed)
        inner_train, inner_validation = grouped_train_validation_split(
            train_indices, data["groups"], data["y"], seed)
        validation_model = CatBoostClassifier(
            iterations=args.iterations,
            depth=args.depth,
            learning_rate=0.04,
            loss_function="MultiClass",
            eval_metric="MultiClass",
            random_seed=seed,
            task_type=args.task_type,
            verbose=False,
            allow_writing_files=False,
        )
        validation_model.fit(
            features[inner_train], data["y"][inner_train],
            eval_set=(features[inner_validation], data["y"][inner_validation]),
            early_stopping_rounds=args.early_stopping_rounds,
            use_best_model=True,
            verbose=100,
        )
        best_iteration = validation_model.get_best_iteration()
        final_iterations = max(
            1, best_iteration + 1 if best_iteration is not None else args.iterations)
        model = CatBoostClassifier(
            iterations=final_iterations,
            depth=args.depth,
            learning_rate=0.04,
            loss_function="MultiClass",
            random_seed=seed,
            task_type=args.task_type,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(features[train_indices], data["y"][train_indices])
        prediction = model.predict(features[test_indices]).reshape(-1).astype(int)
        predictions_by_seed[seed] = prediction
        model.save_model(os.path.join(output_dir, "seed_%d.cbm" % seed))
        print(
            "Seed %d: best_iteration=%d test_macro_f1=%.4f"
            % (seed, final_iterations,
               _macro_f1(data["y"][test_indices], prediction)),
            flush=True)
    save_results(
        "catboost_tree", predictions_by_seed, data["y"][test_indices],
        data["ids"][test_indices])


def _macro_f1(y_true, prediction):
    from modeltest_utils import t1_metrics
    return t1_metrics(y_true, prediction)["with_invalid"]["macro_f1"]


if __name__ == "__main__":
    main()
