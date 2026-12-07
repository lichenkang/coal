#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CoalCurve-ST v2: grouped out-of-fold stacking with a macro-F1 decision rule.

Task 1 rules are kept: one displacement series in, one of nine classes out; no
paired-furnace input, no evaluator labels, no test-set selection.

Two stages, run from the repository root:

    # 1. Base models: grouped 5-fold out-of-fold (OOF) probabilities on the
    #    official training split; test probabilities are the mean of the five
    #    fold models (no refit, no test labels touched).
    python -u experiment/v2/run_v2.py base --run-name v2_main \
        --models sequence xgb_hand xgb_136 resnet1d

    # 2. Stacking: every recipe is selected and scored on OOF predictions only
    #    (nested over the same outer folds). The recipe with the best nested OOF
    #    macro-F1 is frozen, then evaluated once on the official test split.
    python -u experiment/v2/run_v2.py stack --run-name v2_main

Stage `base` can be re-run with new models; existing model files are reused.
Outputs go to experiment/v2_output/<run-name>/.
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(HERE)
for path in (os.path.join(EXP_DIR, "e2"), os.path.join(EXP_DIR, "CoalCurve-ST")):
    if path not in sys.path:
        sys.path.insert(0, path)

from common import CLASS_ORDER, N_CLASSES, SEEDS, mcnemar, t1_metrics  # noqa: E402
from training_utils import load_dataset  # noqa: E402

OUT_ROOT = os.path.join(EXP_DIR, "v2_output")
BASE_MODELS = ("sequence", "xgb_hand", "xgb_136", "resnet1d", "patchtst")
REFERENCE_MODEL = "xgb_hand"   # identical configuration to the E2 XGBoost baseline
OUTER_FOLD_SEED = 2027
EPS = 1e-6
# SampleNumber values that are form placeholders, not coal samples: the 576
# training curves under "样品A编号" span all nine classes. For the outer folds
# and the bootstrap, these rows are grouped by XML case instead (the Front/Back
# pair still stays together). All other rows keep their SampleNumber group.
PLACEHOLDER_GROUPS = ("样品A编号", "1", "")


def fold_groups(data):
    groups = np.asarray(data["groups"]).astype(str)
    placeholder = np.isin(groups, PLACEHOLDER_GROUPS)
    return np.where(placeholder, np.char.add("case:", data["cases"].astype(str)), groups)


# --------------------------------------------------------------------------
# Folds and fast metrics
# --------------------------------------------------------------------------
def outer_folds(train_idx, groups, y, n_splits=5, seed=OUTER_FOLD_SEED):
    """Row-level StratifiedGroupKFold over the training split (SampleNumber groups)."""
    from sklearn.model_selection import StratifiedGroupKFold

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_of = np.full(len(train_idx), -1, dtype=int)
    for k, (_, val_pos) in enumerate(splitter.split(
            np.zeros(len(train_idx)), y[train_idx], groups=groups[train_idx])):
        fold_of[val_pos] = k
    if (fold_of < 0).any():
        raise RuntimeError("Some training rows were not assigned to an outer fold")
    for k in range(n_splits):
        inside = set(groups[train_idx][fold_of == k])
        outside = set(groups[train_idx][fold_of != k])
        if inside & outside:
            raise RuntimeError("SampleNumber leakage across outer fold %d" % k)
    return fold_of


def macro_f1(y_true, y_pred):
    """Nine-class macro-F1, identical in definition to common.t1_metrics."""
    cm = np.bincount(y_true * N_CLASSES + y_pred,
                     minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def group_rows(groups):
    order = {}
    for i, g in enumerate(groups):
        order.setdefault(g, []).append(i)
    return [np.asarray(v) for v in order.values()]


def paired_group_bootstrap(y, pred_a, pred_b, groups, n_boot=2000, seed=2026):
    """95% CI of macro-F1(a) - macro-F1(b), resampling whole SampleNumber groups."""
    rng = np.random.default_rng(seed)
    blocks = group_rows(groups)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        deltas[b] = macro_f1(y[idx], pred_a[idx]) - macro_f1(y[idx], pred_b[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi), float(np.mean(deltas <= 0))


# --------------------------------------------------------------------------
# Base models: each returns class probabilities for predict_idx
# --------------------------------------------------------------------------
_FEATURE_CACHE = {}


def _features(data, kind):
    if kind not in _FEATURE_CACHE:
        if kind == "hand":
            from features import extract_features
            _FEATURE_CACHE[kind] = extract_features(data["X"]).astype(np.float32)
        else:
            from coalcurve_st import extract_tree_features
            _FEATURE_CACHE[kind] = extract_tree_features(data)
    return _FEATURE_CACHE[kind]


def fit_xgb(features, y, fit_idx, predict_idx, seed, device):
    """Same hyper-parameters and fixed 500 rounds as the E2 XGBoost baseline."""
    import xgboost as xgb

    params = {
        "tree_method": "hist", "device": device, "objective": "multi:softprob",
        "num_class": N_CLASSES, "max_depth": 6, "eta": 0.05, "subsample": 0.9,
        "colsample_bytree": 0.9, "eval_metric": "mlogloss", "seed": int(seed),
    }
    booster = xgb.train(params, xgb.DMatrix(features[fit_idx], label=y[fit_idx]),
                        num_boost_round=500)
    return booster.predict(xgb.DMatrix(features[predict_idx])).astype(np.float32)


def fit_sequence(data, fit_idx, predict_idx, seed, epochs, device):
    """CoalCurve-ST sequence branch with its own grouped inner epoch selection."""
    from coalcurve_st import fit_predict_seed

    result = fit_predict_seed(data, fit_idx, predict_idx, seed, epochs, device,
                              mode="sequence_only")
    return result["sequence_probabilities"].astype(np.float32)


def fit_deep_baseline(name, data, fit_idx, predict_idx, seed, epochs, device):
    """E2 deep baseline (same training recipe) returning softmax probabilities."""
    import torch
    import run_e2 as e2
    from common import class_balanced_weights

    X, y = data["X"], data["y"]
    cases, furnaces = data["cases"], data["furnaces"]
    inner_train, inner_val = e2.grouped_folds(fit_idx, data["groups"], y, seed)
    best_epoch = e2._train_deep(
        name, X, y, inner_train, cases, furnaces, device, seed, epochs,
        val_indices=inner_val, class_weights=class_balanced_weights(y[inner_train]))
    model = e2._train_deep(
        name, X, y, fit_idx, cases, furnaces, device, seed, best_epoch,
        class_weights=class_balanced_weights(y[fit_idx]))
    model.eval()
    out = np.empty((len(predict_idx), N_CLASSES), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(predict_idx), 128):
            rows = predict_idx[start:start + 128]
            x = torch.as_tensor(X[rows], dtype=torch.float32, device=device)
            logits = e2._forward(name, model, x, None, cases[rows], furnaces[rows])["logits"]
            out[start:start + len(rows)] = logits.softmax(1).cpu().numpy()
    return out


def fit_base(name, data, fit_idx, predict_idx, seed, epochs, device):
    if name == "sequence":
        return fit_sequence(data, fit_idx, predict_idx, seed, epochs, device)
    if name == "xgb_hand":
        return fit_xgb(_features(data, "hand"), data["y"], fit_idx, predict_idx, seed,
                       "cuda" if device.startswith("cuda") else "cpu")
    if name == "xgb_136":
        return fit_xgb(_features(data, "136"), data["y"], fit_idx, predict_idx, seed,
                       "cuda" if device.startswith("cuda") else "cpu")
    if name in ("resnet1d", "patchtst"):
        return fit_deep_baseline(name, data, fit_idx, predict_idx, seed, epochs, device)
    raise ValueError("Unknown base model: %s" % name)


def stage_base(args):
    data = load_dataset()
    y, groups = data["y"], fold_groups(data)
    train_idx = np.flatnonzero(data["splits"] == "train")
    test_idx = np.flatnonzero(data["splits"] == "test")
    run_dir = os.path.join(OUT_ROOT, args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    fold_path = os.path.join(run_dir, "folds.npz")
    fold_of = outer_folds(train_idx, groups, y, args.n_folds)
    if os.path.exists(fold_path):
        saved = np.load(fold_path, allow_pickle=True)
        if not (np.array_equal(saved["train_idx"], train_idx)
                and np.array_equal(saved["fold_of"], fold_of)):
            raise RuntimeError("Existing folds.npz differs from the recomputed folds")
    else:
        np.savez(fold_path, train_idx=train_idx, test_idx=test_idx, fold_of=fold_of,
                 ids=data["ids"], y=y, groups=groups)
    print("[base] outer fold sizes: %s" % np.bincount(fold_of).tolist(), flush=True)

    for name in args.models:
        path = os.path.join(run_dir, "base_%s.npz" % name)
        if os.path.exists(path):
            print("[base] %s exists, skipped" % name, flush=True)
            continue
        oof = np.zeros((len(args.seeds), len(train_idx), N_CLASSES), dtype=np.float32)
        test = np.zeros((len(args.seeds), len(test_idx), N_CLASSES), dtype=np.float32)
        for s_i, seed in enumerate(args.seeds):
            for k in range(args.n_folds):
                t0 = time.time()
                fit_rows = train_idx[fold_of != k]
                val_pos = np.flatnonzero(fold_of == k)
                predict_rows = np.concatenate([train_idx[val_pos], test_idx])
                prob = fit_base(name, data, fit_rows, predict_rows, seed,
                                args.epochs, args.device)
                oof[s_i, val_pos] = prob[:len(val_pos)]
                test[s_i] += prob[len(val_pos):] / args.n_folds
                print("[base] %s seed %d fold %d: fold macro-F1 %.4f (%.0fs)" % (
                    name, seed, k, macro_f1(y[train_idx[val_pos]],
                                            prob[:len(val_pos)].argmax(1)),
                    time.time() - t0), flush=True)
        np.savez(path, oof=oof, test=test, seeds=np.asarray(args.seeds))
        print("[base] %s OOF macro-F1 (seed-mean prob): %.4f" % (
            name, macro_f1(y[train_idx], oof.mean(0).argmax(1))), flush=True)


# --------------------------------------------------------------------------
# Stacking recipes: fit(P_list, y) -> params; apply(P_list, params) -> labels
# --------------------------------------------------------------------------
def _simplex_grid(n_models, step):
    ticks = int(round(1.0 / step))
    for combo in itertools.product(range(ticks + 1), repeat=n_models - 1):
        if sum(combo) <= ticks:
            yield np.asarray(combo + (ticks - sum(combo),), dtype=float) / ticks


def _blend(P_list, w):
    return sum(wi * P for wi, P in zip(w, P_list))


def fit_blend(P_list, y, step=0.05):
    best, best_w = -1.0, None
    for w in _simplex_grid(len(P_list), step):
        score = macro_f1(y, _blend(P_list, w).argmax(1))
        if score > best + 1e-12:
            best, best_w = score, w
    return {"w": best_w}


def fit_bias(logp, y, grid=np.arange(-1.5, 1.51, 0.1), passes=3):
    """Per-class additive log-bias chosen by coordinate ascent on macro-F1."""
    bias = np.zeros(N_CLASSES)
    best = macro_f1(y, (logp + bias).argmax(1))
    for _ in range(passes):
        for c in range(N_CLASSES):
            for value in grid:
                trial = bias.copy()
                trial[c] = value
                score = macro_f1(y, (logp + trial).argmax(1))
                if score > best + 1e-12:
                    best, bias = score, trial
    return bias


def fit_lr(P_list, y, C):
    from sklearn.linear_model import LogisticRegression

    X = np.concatenate([np.log(P + EPS) for P in P_list], axis=1)
    return LogisticRegression(C=C, max_iter=2000).fit(X, y)


def make_recipes(models):
    recipes = {}
    for m in models:
        i = models.index(m)
        recipes["single:" + m] = (
            lambda P, y, i=i: {},
            lambda P, p, i=i: P[i].argmax(1))
        recipes["single+bias:" + m] = (
            lambda P, y, i=i: {"b": fit_bias(np.log(P[i] + EPS), y)},
            lambda P, p, i=i: (np.log(P[i] + EPS) + p["b"]).argmax(1))
    if len(models) > 1:
        recipes["blend"] = (
            lambda P, y: fit_blend(P, y),
            lambda P, p: _blend(P, p["w"]).argmax(1))

        def fit_blend_bias(P, y):
            params = fit_blend(P, y)
            params["b"] = fit_bias(np.log(_blend(P, params["w"]) + EPS), y)
            return params
        recipes["blend+bias"] = (
            fit_blend_bias,
            lambda P, p: (np.log(_blend(P, p["w"]) + EPS) + p["b"]).argmax(1))
        for C in (0.03, 0.3):
            recipes["logreg_C%g" % C] = (
                lambda P, y, C=C: {"lr": fit_lr(P, y, C)},
                lambda P, p: p["lr"].predict(
                    np.concatenate([np.log(Q + EPS) for Q in P], axis=1)))
    return recipes


def nested_oof_predictions(fit, apply, P_list, y, fold_of):
    """Fit the recipe on four outer folds of OOF probabilities, predict the fifth."""
    pred = np.empty(len(y), dtype=int)
    for k in np.unique(fold_of):
        inside, held = fold_of != k, fold_of == k
        params = fit([P[inside] for P in P_list], y[inside])
        pred[held] = apply([P[held] for P in P_list], params)
    return pred


def _params_to_json(params):
    out = {}
    for key, value in params.items():
        if key == "lr":
            out[key] = "LogisticRegression(C=%g)" % value.C
        else:
            out[key] = np.round(np.asarray(value), 4).tolist()
    return out


def stage_stack(args):
    run_dir = os.path.join(OUT_ROOT, args.run_name)
    folds = np.load(os.path.join(run_dir, "folds.npz"), allow_pickle=True)
    train_idx, test_idx, fold_of = folds["train_idx"], folds["test_idx"], folds["fold_of"]
    y_all, groups_all = folds["y"], folds["groups"]
    y_tr, y_te = y_all[train_idx], y_all[test_idx]
    g_tr, g_te = groups_all[train_idx], groups_all[test_idx]

    models = [m for m in BASE_MODELS
              if os.path.exists(os.path.join(run_dir, "base_%s.npz" % m))]
    if args.models:
        models = [m for m in models if m in args.models]
    if REFERENCE_MODEL not in models:
        raise RuntimeError("The reference model %s must be available" % REFERENCE_MODEL)
    oof, test = [], []
    for m in models:
        base = np.load(os.path.join(run_dir, "base_%s.npz" % m))
        oof.append(base["oof"].mean(0))
        test.append(base["test"].mean(0))

    rows, nested = [], {}
    recipes = make_recipes(models)
    for name, (fit, apply) in recipes.items():
        pred = nested_oof_predictions(fit, apply, oof, y_tr, fold_of)
        nested[name] = pred
        rows.append({"recipe": name, "nested_oof_macro_f1": macro_f1(y_tr, pred),
                     "nested_oof_accuracy": float(np.mean(pred == y_tr))})
    rows.sort(key=lambda r: -r["nested_oof_macro_f1"])
    selected = rows[0]["recipe"]
    reference = "single:" + REFERENCE_MODEL
    for r in rows:
        lo, hi, p_le0 = paired_group_bootstrap(
            y_tr, nested[r["recipe"]], nested[reference], g_tr)
        mc = mcnemar(y_tr, nested[reference], nested[r["recipe"]])
        r.update({"delta_vs_%s" % REFERENCE_MODEL:
                  r["nested_oof_macro_f1"] - macro_f1(y_tr, nested[reference]),
                  "delta_ci95_low": lo, "delta_ci95_high": hi,
                  "bootstrap_frac_delta_le_0": p_le0,
                  "mcnemar_b01": mc["b01"], "mcnemar_b10": mc["b10"],
                  "mcnemar_p": mc["p"], "selected": r["recipe"] == selected})
    _write_csv(os.path.join(run_dir, "oof_recipe_comparison.csv"), rows)
    print("[stack] OOF ranking (nested, training split only):")
    for r in rows:
        print("  %-28s macro-F1 %.4f  acc %.4f  delta %+.4f [%+.4f, %+.4f]" % (
            r["recipe"], r["nested_oof_macro_f1"], r["nested_oof_accuracy"],
            r["delta_vs_%s" % REFERENCE_MODEL], r["delta_ci95_low"], r["delta_ci95_high"]))
    print("[stack] selected before looking at the test split: %s" % selected)

    # Freeze: refit the selected and reference recipes on all OOF predictions.
    report = [selected] if selected == reference else [selected, reference]
    test_rows, preds, frozen = [], {}, {}
    for name in report:
        fit, apply = recipes[name]
        params = fit(oof, y_tr)
        frozen[name] = _params_to_json(params)
        preds[name] = apply(test, params)
        metrics = t1_metrics(y_te, preds[name])
        test_rows.append({
            "recipe": name, "role": "selected" if name == selected else "reference",
            "test_macro_f1": metrics["with_invalid"]["macro_f1"],
            "test_macro_f1_without_invalid": metrics["without_invalid"]["macro_f1"],
            "test_accuracy": metrics["with_invalid"]["accuracy"],
            "test_balanced_accuracy": metrics["with_invalid"]["balanced_acc"],
            "test_kappa": metrics["with_invalid"]["kappa"],
            **{"f1_" + c: f for c, f in zip(
                CLASS_ORDER, metrics["with_invalid"]["per_class_f1"])},
        })
    if selected != reference:
        lo, hi, p_le0 = paired_group_bootstrap(
            y_te, preds[selected], preds[reference], g_te)
        mc = mcnemar(y_te, preds[reference], preds[selected])
        test_rows[0].update({"delta_ci95_low": lo, "delta_ci95_high": hi,
                             "bootstrap_frac_delta_le_0": p_le0,
                             "mcnemar_b01": mc["b01"], "mcnemar_b10": mc["b10"],
                             "mcnemar_p": mc["p"]})
    _write_csv(os.path.join(run_dir, "test_frozen_recipe.csv"), test_rows)
    with open(os.path.join(run_dir, "frozen_recipe.json"), "w") as fh:
        json.dump({"models": models, "selected": selected, "params": frozen,
                   "outer_fold_seed": OUTER_FOLD_SEED}, fh, indent=2)
    with open(os.path.join(run_dir, "test_predictions.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["row_id", "true_label"] + report)
        for j, row in enumerate(test_idx):
            writer.writerow([folds["ids"][row], CLASS_ORDER[y_te[j]]]
                            + [CLASS_ORDER[preds[n][j]] for n in report])
    for r in test_rows:
        print("[stack] TEST %-26s macro-F1 %.4f  acc %.4f" % (
            r["recipe"], r["test_macro_f1"], r["test_accuracy"]))


def _write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("base", "stack"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--models", nargs="+", choices=BASE_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.stage == "base":
        if not args.models:
            parser.error("--models is required for the base stage")
        bad = [s for s in args.seeds if s not in SEEDS]
        if bad and any(m in ("resnet1d", "patchtst") for m in args.models):
            parser.error("E2 deep baselines require seeds from %s" % SEEDS)
        stage_base(args)
    else:
        stage_stack(args)


if __name__ == "__main__":
    main()
