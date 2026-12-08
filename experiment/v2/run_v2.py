#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CoalCurve-ST v2: fully nested grouped stacking with a pre-specified recipe.

Task 1 rules are kept: one displacement series in, one of nine classes out; no
paired-furnace input, no evaluator labels, no test-set selection.

Two stages, run from the repository root:

    # 1. Base models. For each seed and outer fold k (grouped 5-fold on the
    #    official training split) a model is fitted on the other four folds and
    #    predicts fold k (outer OOF) and the test split. Inside those four folds
    #    a 4-fold inner loop produces inner OOF predictions, so a stacker
    #    evaluated on fold k is fitted only on predictions from models that
    #    never saw fold k.
    python -u experiment/v2/run_v2.py base --run-name v2_main \
        --models xgb_hand xgb_136 sequence resnet1d

    # 2. Stacking. The primary recipe is fixed by --primary BEFORE results are
    #    seen; other recipes are reported as exploratory only. The primary
    #    recipe is scored on outer folds (fully nested), then refitted on all
    #    outer OOF predictions and evaluated once on the test split.
    python -u experiment/v2/run_v2.py stack --run-name v2_main --primary blend+bias

Inner and outer folds both group rows by SampleNumber, except placeholder
SampleNumbers (see PLACEHOLDER_GROUPS), which are grouped by XML case. The same
groups are passed to every model's own epoch/round selection.

Outputs go to experiment/v2_output/<run-name>/. The run configuration and a
data fingerprint are stored and checked on every resume. Each test evaluation
is written to a new time-stamped folder and appended to test_evaluations.log;
nothing is overwritten.

Exploratory MoE comparison, reusing the four original v2 base predictions:

    python -u experiment/v2/run_v2.py base --run-name v2_main --models moe_linear
    python -u experiment/v2/run_v2.py stack --run-name v2_main \
        --models sequence xgb_hand xgb_136 resnet1d moe_linear \
        --primary v2:blend+bias \
        --compare-recipes single:moe_linear moe:xgb_gate

The linear-descriptor MoE is trained end-to-end. The XGBoost gate is a
separately trained linear gate on the two experts' cross-fitted probabilities,
not an end-to-end model. Test-set comparisons are exploratory, including
because this test set has already been used for exploration.

Frozen MOMENT-1-base and Chronos-t5-small linear probes:

    MOMENT_MODEL_PATH=/path/to/moment CHRONOS_MODEL_PATH=/path/to/chronos \
        python -u experiment/v2/run_v2.py base --run-name v2_main --models moment chronos
    python -u experiment/v2/run_v2.py stack --run-name v2_main \
        --models sequence xgb_hand xgb_136 resnet1d moment chronos \
        --primary v2:blend+bias --compare-recipes single:moment single:chronos \
        --recipes-only

See foundation.py for the fixed checkpoint revisions and SHA-256 values.
The encoders see one displacement curve, resampled from the full time grid to
512 points with the observation mask; the classifier scaler and linear probe
are fitted only on each training fold. Test comparisons remain exploratory.
"""
import argparse
import csv
import datetime
import hashlib
import itertools
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_DIR = os.path.dirname(HERE)
for path in (os.path.join(EXP_DIR, "e2"), os.path.join(EXP_DIR, "CoalCurve-ST")):
    if path not in sys.path:
        sys.path.insert(0, path)

from common import CLASS_ORDER, CLASS_TO_IDX, N_CLASSES, SEEDS, mcnemar, t1_metrics  # noqa: E402

OUT_ROOT = os.path.join(EXP_DIR, "v2_output")
E2_PREDICTIONS = os.path.join(EXP_DIR, "e2_output", "table2_test_predictions.csv")
BASE_MODELS = ("sequence", "xgb_hand", "xgb_136", "resnet1d", "patchtst", "moe_linear",
               "moment", "chronos")
V2_MODELS = ("sequence", "xgb_hand", "xgb_136", "resnet1d")
REFERENCE_MODEL = "xgb_hand"   # same features and hyper-parameters as the E2 XGBoost
OUTER_FOLD_SEED = 2027
EPS = 1e-6
# SampleNumber values that are form placeholders, not coal samples: the 576
# training curves under "样品A编号" span all nine classes. These rows are grouped
# by XML case instead (the Front/Back pair still stays together). If repeated
# tests of one coal hide under the placeholder, grouped scores are optimistic.
PLACEHOLDER_GROUPS = ("样品A编号", "1", "")


# --------------------------------------------------------------------------
# Groups, folds, fingerprints
# --------------------------------------------------------------------------
def fold_groups(data):
    groups = np.asarray(data["groups"]).astype(str)
    placeholder = np.isin(groups, PLACEHOLDER_GROUPS)
    return np.where(placeholder, np.char.add("case:", np.asarray(data["cases"]).astype(str)),
                    groups)


def grouped_kfold(rows, groups, y, n_splits, seed):
    """Row-level StratifiedGroupKFold; returns fold number per position in `rows`."""
    from sklearn.model_selection import StratifiedGroupKFold

    fold_of = np.full(len(rows), -1, dtype=int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for k, (_, val_pos) in enumerate(splitter.split(
                np.zeros(len(rows)), y[rows], groups=groups[rows])):
            fold_of[val_pos] = k
    for w in caught:
        print("[folds] warning: %s" % w.message, flush=True)
    if (fold_of < 0).any():
        raise RuntimeError("Some rows were not assigned to a fold")
    for k in range(n_splits):
        if set(groups[rows][fold_of == k]) & set(groups[rows][fold_of != k]):
            raise RuntimeError("Group leakage across fold %d" % k)
    return fold_of


def report_class_coverage(label, rows, y, fold_of):
    counts = np.stack([np.bincount(y[rows][fold_of == k], minlength=N_CLASSES)
                       for k in range(fold_of.max() + 1)])
    print("[folds] %s sizes %s; smallest per-class count %d" % (
        label, counts.sum(1).tolist(), counts.min()), flush=True)
    if counts.min() == 0:
        missing = [(k, CLASS_ORDER[c]) for k, c in zip(*np.nonzero(counts == 0))]
        print("[folds] WARNING %s: classes absent from validation folds: %s"
              % (label, missing), flush=True)


def build_folds(data, n_folds):
    y, groups = data["y"], data["groups"]
    train_idx = np.flatnonzero(data["splits"] == "train")
    test_idx = np.flatnonzero(data["splits"] == "test")
    if set(groups[train_idx]) & set(groups[test_idx]):
        raise RuntimeError("Group leakage between the official train and test splits")
    outer = grouped_kfold(train_idx, groups, y, n_folds, OUTER_FOLD_SEED)
    report_class_coverage("outer", train_idx, y, outer)
    inner = np.full((n_folds, len(train_idx)), -1, dtype=int)
    for k in range(n_folds):
        pos = np.flatnonzero(outer != k)
        inner[k, pos] = grouped_kfold(train_idx[pos], groups, y, n_folds - 1,
                                      OUTER_FOLD_SEED + 1 + k)
        report_class_coverage("inner(outer=%d)" % k, train_idx[pos], y, inner[k, pos])
    return train_idx, test_idx, outer, inner


def data_fingerprint(data):
    h = hashlib.sha256()
    for key in ("ids", "y", "splits", "cases"):
        h.update(np.ascontiguousarray(np.asarray(data[key]).astype(str)).tobytes())
    h.update(np.ascontiguousarray(data["groups"].astype(str)).tobytes())
    h.update(np.ascontiguousarray(data["X"]).tobytes())
    return h.hexdigest()


def file_sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def check_or_write_config(run_dir, config):
    path = os.path.join(run_dir, "run_config.json")
    if os.path.exists(path):
        with open(path) as fh:
            saved = json.load(fh)
        for key in config:
            if key == "script_sha256":
                continue
            if saved.get(key) != config[key]:
                raise RuntimeError(
                    "run_config.json mismatch for %r: saved %r, now %r. Use a new "
                    "--run-name." % (key, saved.get(key), config[key]))
        if saved.get("script_sha256") != config["script_sha256"]:
            print("[base] WARNING: run_v2.py changed since this run was started", flush=True)
    else:
        with open(path, "w") as fh:
            json.dump(config, fh, indent=2)


# --------------------------------------------------------------------------
# Metrics and paired grouped tests
# --------------------------------------------------------------------------
def macro_f1(y_true, y_pred):
    """Nine-class macro-F1, identical in definition to common.t1_metrics."""
    cm = np.bincount(y_true * N_CLASSES + y_pred,
                     minlength=N_CLASSES * N_CLASSES).reshape(N_CLASSES, N_CLASSES)
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)))


def _group_ids(groups):
    _, gid = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return gid


def paired_group_bootstrap(y, pred_a, pred_b, groups, n_boot=2000, seed=2026):
    """95% CI of macro-F1(a) - macro-F1(b), resampling whole groups."""
    rng = np.random.default_rng(seed)
    gid = _group_ids(groups)
    order = np.argsort(gid, kind="stable")
    starts = np.searchsorted(gid[order], np.arange(gid.max() + 1))
    ends = np.append(starts[1:], len(gid))
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(starts), len(starts))
        idx = np.concatenate([order[starts[g]:ends[g]] for g in pick])
        deltas[b] = macro_f1(y[idx], pred_a[idx]) - macro_f1(y[idx], pred_b[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi)


def paired_group_permutation(y, pred_a, pred_b, groups, n_perm=5000, seed=2026):
    """Two-sided p-value for macro-F1(a) = macro-F1(b): swap a/b per whole group."""
    rng = np.random.default_rng(seed)
    gid = _group_ids(groups)
    observed = macro_f1(y, pred_a) - macro_f1(y, pred_b)
    extreme = 0
    for _ in range(n_perm):
        flip = (rng.random(gid.max() + 1) < 0.5)[gid]
        a = np.where(flip, pred_b, pred_a)
        b = np.where(flip, pred_a, pred_b)
        extreme += abs(macro_f1(y, a) - macro_f1(y, b)) >= abs(observed) - 1e-12
    return (extreme + 1.0) / (n_perm + 1.0)


def compare(y, pred, ref, groups):
    lo, hi = paired_group_bootstrap(y, pred, ref, groups)
    mc = mcnemar(y, ref, pred)
    return {
        "delta_macro_f1": macro_f1(y, pred) - macro_f1(y, ref),
        "delta_ci95_low_group_bootstrap": lo, "delta_ci95_high_group_bootstrap": hi,
        "p_macro_f1_group_permutation": paired_group_permutation(y, pred, ref, groups),
        "accuracy_delta": float(np.mean(pred == y) - np.mean(ref == y)),
        "mcnemar_curve_level_accuracy_only_b01": mc["b01"],
        "mcnemar_curve_level_accuracy_only_b10": mc["b10"],
        "mcnemar_curve_level_accuracy_only_p": mc["p"],
    }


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
    """CoalCurve-ST sequence branch; its inner epoch selection uses data['groups']."""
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
    xgb_device = "cuda" if device.startswith("cuda") else "cpu"
    if name == "sequence":
        return fit_sequence(data, fit_idx, predict_idx, seed, epochs, device)
    if name == "xgb_hand":
        return fit_xgb(_features(data, "hand"), data["y"], fit_idx, predict_idx, seed,
                       xgb_device)
    if name == "xgb_136":
        return fit_xgb(_features(data, "136"), data["y"], fit_idx, predict_idx, seed,
                       xgb_device)
    if name == "moe_linear":
        from moe import fit_linear_moe
        return fit_linear_moe(data, _features(data, "136"), fit_idx, predict_idx,
                              seed, epochs, device)
    if name in ("moment", "chronos"):
        from foundation import fit_foundation
        return fit_foundation(name, data, fit_idx, predict_idx, seed, device)
    if name in ("resnet1d", "patchtst"):
        return fit_deep_baseline(name, data, fit_idx, predict_idx, seed, epochs, device)
    raise ValueError("Unknown base model: %s" % name)


def stage_base(args):
    from training_utils import load_dataset

    data = dict(load_dataset())
    data["groups"] = fold_groups(data)     # one grouping for every inner/outer split
    run_dir = os.path.join(OUT_ROOT, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    train_idx, test_idx, outer, inner = build_folds(data, args.n_folds)
    config = {
        "data_sha256": data_fingerprint(data), "seeds": list(args.seeds),
        "n_folds": args.n_folds, "epochs": args.epochs,
        "outer_fold_seed": OUTER_FOLD_SEED, "placeholder_groups": list(PLACEHOLDER_GROUPS),
        "script_sha256": file_sha(os.path.abspath(__file__)),
    }
    check_or_write_config(run_dir, config)
    fold_path = os.path.join(run_dir, "folds.npz")
    if os.path.exists(fold_path):
        saved = np.load(fold_path, allow_pickle=False)
        for key, value in (("train_idx", train_idx), ("test_idx", test_idx),
                           ("outer", outer), ("inner", inner)):
            if not np.array_equal(saved[key], value):
                raise RuntimeError("folds.npz differs from recomputed %s" % key)
    else:
        np.savez(fold_path, train_idx=train_idx, test_idx=test_idx, outer=outer,
                 inner=inner, ids=data["ids"], y=data["y"], groups=data["groups"])

    y = data["y"]
    S, K, n_tr = len(args.seeds), args.n_folds, len(train_idx)
    for name in args.models:
        path = os.path.join(run_dir, "base_%s.npz" % name)
        foundation_meta = None
        if name in ("moment", "chronos"):
            from foundation import CHECKPOINTS, checkpoint
            from importlib.metadata import version
            checkpoint(name)
            foundation_meta = {
                "model": name, "repo": CHECKPOINTS[name][1],
                "revision": CHECKPOINTS[name][2], "weights_sha256": CHECKPOINTS[name][3],
                "implementation_sha256": file_sha(os.path.join(HERE, "foundation.py")),
                "momentfm": version("momentfm"), "chronos-forecasting": version("chronos-forecasting"),
                "transformers": version("transformers"),
            }
        if os.path.exists(path):
            saved_base = np.load(path)
            stored = json.loads(str(saved_base["config"]))
            if {k: v for k, v in stored.items() if k != "script_sha256"} != \
                    {k: v for k, v in config.items() if k != "script_sha256"}:
                raise RuntimeError("%s was produced with a different config" % path)
            if foundation_meta is not None and (
                    "foundation_meta" not in saved_base
                    or json.loads(str(saved_base["foundation_meta"])) != foundation_meta):
                raise RuntimeError("%s was produced with different foundation model settings" % path)
            print("[base] %s exists with matching config, skipped" % name, flush=True)
            continue
        oof = np.zeros((S, n_tr, N_CLASSES), dtype=np.float32)
        inner_oof = np.full((S, K, n_tr, N_CLASSES), np.nan, dtype=np.float32)
        test = np.zeros((S, len(test_idx), N_CLASSES), dtype=np.float32)
        for s_i, seed in enumerate(args.seeds):
            for k in range(K):
                t0 = time.time()
                val_pos = np.flatnonzero(outer == k)
                prob = fit_base(name, data, train_idx[outer != k],
                                np.concatenate([train_idx[val_pos], test_idx]),
                                seed, args.epochs, args.device)
                oof[s_i, val_pos] = prob[:len(val_pos)]
                test[s_i] += prob[len(val_pos):] / K
                for j in range(K - 1):
                    in_val = np.flatnonzero(inner[k] == j)
                    in_fit = np.flatnonzero((inner[k] >= 0) & (inner[k] != j))
                    inner_oof[s_i, k, in_val] = fit_base(
                        name, data, train_idx[in_fit], train_idx[in_val],
                        seed, args.epochs, args.device)
                print("[base] %s seed %d outer %d: macro-F1 %.4f (%.0fs)" % (
                    name, seed, k, macro_f1(y[train_idx[val_pos]],
                                            prob[:len(val_pos)].argmax(1)),
                    time.time() - t0), flush=True)
        arrays = {"oof": oof, "inner_oof": inner_oof, "test": test,
                  "config": json.dumps(config)}
        if foundation_meta is not None:
            arrays["foundation_meta"] = json.dumps(foundation_meta)
        np.savez(path, **arrays)
        print("[base] %s outer OOF macro-F1 (seed-mean prob): %.4f" % (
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
    for i, m in enumerate(models):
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
    if all(m in models for m in V2_MODELS):
        indices = [models.index(m) for m in V2_MODELS]
        recipes["v2:blend+bias"] = (
            lambda P, y: fit_blend_bias([P[i] for i in indices], y),
            lambda P, p: (np.log(_blend([P[i] for i in indices], p["w"]) + EPS)
                          + p["b"]).argmax(1))
    if "sequence" in models and "xgb_136" in models:
        from moe import apply_xgb_gate, fit_xgb_gate
        seq_i, tree_i = models.index("sequence"), models.index("xgb_136")
        recipes["moe:xgb_gate"] = (
            lambda P, y: {"w": fit_xgb_gate(P[seq_i], P[tree_i], y)},
            lambda P, p: apply_xgb_gate(P[seq_i], P[tree_i], p["w"]).argmax(1))
    return recipes


def nested_predictions(fit, apply, inner_list, oof_list, y, outer):
    """Outer fold k: fit on inner OOF of models that never saw fold k; predict fold k."""
    pred = np.empty(len(y), dtype=int)
    for k in range(outer.max() + 1):
        fit_rows, held = outer != k, outer == k
        params = fit([P[k][fit_rows] for P in inner_list], y[fit_rows])
        pred[held] = apply([P[held] for P in oof_list], params)
    return pred


def _params_to_json(params):
    out = {}
    for key, value in params.items():
        out[key] = ("LogisticRegression(C=%g)" % value.C if key == "lr"
                    else np.asarray(value).tolist())
    return out


def _e2_published_xgboost(ids_test):
    """E2 XGBoost test predictions as reported (full-train fits, five-seed vote)."""
    if not os.path.exists(E2_PREDICTIONS):
        return None
    with open(E2_PREDICTIONS, newline="", encoding="utf-8") as fh:
        by_id = {int(r["row_id"]): CLASS_TO_IDX[r["xgboost"]] for r in csv.DictReader(fh)}
    if set(by_id) != set(int(i) for i in ids_test):
        print("[stack] WARNING: E2 prediction row ids differ from this test split; "
              "skipping the published-XGBoost comparison", flush=True)
        return None
    return np.asarray([by_id[int(i)] for i in ids_test])


def stage_stack(args):
    run_dir = os.path.join(OUT_ROOT, args.run_name)
    folds = np.load(os.path.join(run_dir, "folds.npz"), allow_pickle=False)
    train_idx, test_idx, outer = folds["train_idx"], folds["test_idx"], folds["outer"]
    y_all, groups_all, ids = folds["y"], folds["groups"], folds["ids"]
    y_tr, y_te = y_all[train_idx], y_all[test_idx]
    g_tr, g_te = groups_all[train_idx], groups_all[test_idx]
    with open(os.path.join(run_dir, "run_config.json")) as fh:
        config = json.load(fh)

    models = list(args.models) if args.models else [
        m for m in BASE_MODELS if os.path.exists(os.path.join(run_dir, "base_%s.npz" % m))]
    if REFERENCE_MODEL not in models:
        raise RuntimeError("The reference model %s must be included" % REFERENCE_MODEL)
    recipes = make_recipes(models)
    if args.primary not in recipes:
        raise RuntimeError("--primary %r is not a recipe for models %s; choose from %s"
                           % (args.primary, models, sorted(recipes)))
    extra_recipes = args.compare_recipes or []
    if len(set(extra_recipes)) != len(extra_recipes) or args.primary in extra_recipes:
        raise ValueError("Comparison recipes must be unique and differ from --primary")
    missing = [name for name in extra_recipes if name not in recipes]
    if missing:
        raise ValueError("Unknown comparison recipes: %s" % missing)
    oof, inner, test = [], [], []
    for m in models:
        base = np.load(os.path.join(run_dir, "base_%s.npz" % m))
        stored = json.loads(str(base["config"]))
        if {k: v for k, v in stored.items() if k != "script_sha256"} != \
                {k: v for k, v in config.items() if k != "script_sha256"}:
            raise RuntimeError("base_%s.npz does not match run_config.json" % m)
        inner_mean = base["inner_oof"].mean(0)            # (K, n_train, C)
        for k in range(outer.max() + 1):
            if np.isnan(inner_mean[k][outer != k]).any():
                raise RuntimeError("Missing inner OOF predictions for %s, fold %d" % (m, k))
        oof.append(base["oof"].mean(0))
        inner.append(inner_mean)
        test.append(base["test"].mean(0))

    # ---- fully nested OOF evaluation (training split only) ----------------
    reference = "single:" + REFERENCE_MODEL
    evaluated = (set([args.primary, reference] + extra_recipes)
                 if getattr(args, "recipes_only", False) else set(recipes))
    nested = {name: nested_predictions(fit, apply, inner, oof, y_tr, outer)
              for name, (fit, apply) in recipes.items() if name in evaluated}
    rows = []
    for name, pred in nested.items():
        row = {"recipe": name,
               "role": "primary (pre-specified)" if name == args.primary else
                       ("reference" if name == reference else "exploratory"),
               "nested_oof_macro_f1": macro_f1(y_tr, pred),
               "nested_oof_accuracy": float(np.mean(pred == y_tr))}
        if name in (args.primary,) and name != reference:
            row.update(compare(y_tr, pred, nested[reference], g_tr))
        rows.append(row)
    rows.sort(key=lambda r: (r["role"] != "primary (pre-specified)",
                             r["role"] != "reference", -r["nested_oof_macro_f1"]))

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(run_dir, "stack_%s" % stamp)
    os.makedirs(out_dir)
    _write_csv(os.path.join(out_dir, "nested_oof_recipes.csv"), rows)
    print("[stack] Nested OOF (training split only). Exploratory rows are not "
          "eligible for confirmatory claims.")
    for r in rows:
        extra = ""
        if "delta_macro_f1" in r:
            extra = "  delta %+.4f [%+.4f, %+.4f], group-permutation p=%.4f" % (
                r["delta_macro_f1"], r["delta_ci95_low_group_bootstrap"],
                r["delta_ci95_high_group_bootstrap"], r["p_macro_f1_group_permutation"])
        print("  %-24s %-24s macro-F1 %.4f acc %.4f%s" % (
            r["role"], r["recipe"], r["nested_oof_macro_f1"], r["nested_oof_accuracy"],
            extra))

    if args.skip_test:
        print("[stack] --skip-test: the test split was not evaluated. Outputs: %s" % out_dir)
        return

    # ---- frozen primary recipe, evaluated once on the test split ------------
    fit, apply = recipes[args.primary]
    params = fit(oof, y_tr)
    pred_primary = apply(test, params)
    candidate_preds = {"primary: " + args.primary: pred_primary}
    frozen_params = {args.primary: _params_to_json(params)}
    for name in extra_recipes:
        fit_extra, apply_extra = recipes[name]
        extra_params = fit_extra(oof, y_tr)
        candidate_preds["exploratory: " + name] = apply_extra(test, extra_params)
        frozen_params[name] = _params_to_json(extra_params)
    pred_reference = recipes[reference][1](test, recipes[reference][0](oof, y_tr))
    references = {"xgb_hand (this run, fold-model average)": pred_reference}
    published = _e2_published_xgboost(ids[test_idx])
    if published is not None:
        references["E2 published XGBoost (full-train, five-seed vote)"] = published

    test_rows = []
    for label, pred in list(candidate_preds.items()) + list(references.items()):
        metrics = t1_metrics(y_te, pred)
        test_rows.append({
            "prediction": label,
            "test_macro_f1": metrics["with_invalid"]["macro_f1"],
            "test_macro_f1_without_invalid": metrics["without_invalid"]["macro_f1"],
            "test_accuracy": metrics["with_invalid"]["accuracy"],
            "test_balanced_accuracy": metrics["with_invalid"]["balanced_acc"],
            "test_kappa": metrics["with_invalid"]["kappa"],
            **{"f1_" + c: f for c, f in zip(CLASS_ORDER,
                                             metrics["with_invalid"]["per_class_f1"])},
        })
    comparison_rows = [{"primary": args.primary if label.startswith("primary: ") else label,
                        "versus": ref_label,
                        **compare(y_te, pred, ref, g_te)}
                       for label, pred in candidate_preds.items()
                       for ref_label, ref in references.items()]
    comparison_rows += [
        {"primary": label, "versus": "primary: " + args.primary,
         **compare(y_te, pred, pred_primary, g_te)}
        for label, pred in candidate_preds.items() if not label.startswith("primary: ")]
    _write_csv(os.path.join(out_dir, "test_metrics.csv"), test_rows)
    _write_csv(os.path.join(out_dir, "test_comparisons.csv"), comparison_rows)
    with open(os.path.join(out_dir, "frozen_recipe.json"), "w") as fh:
        json.dump({"models": models, "primary": args.primary,
                   "params": frozen_params[args.primary],
                   "comparison_params": {name: frozen_params[name] for name in extra_recipes},
                   "run_config": config}, fh, indent=2)
    with open(os.path.join(out_dir, "test_predictions.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["row_id", "true_label", "primary"]
                        + ["exploratory: " + name for name in extra_recipes]
                        + list(references))
        for j, row in enumerate(test_idx):
            writer.writerow([ids[row], CLASS_ORDER[y_te[j]]]
                            + [CLASS_ORDER[p[j]] for p in candidate_preds.values()]
                            + [CLASS_ORDER[p[j]] for p in references.values()])
    with open(os.path.join(run_dir, "test_evaluations.log"), "a") as fh:
        fh.write("%s\tprimary=%s\tcomparisons=%s\tmodels=%s\ttest_macro_f1=%.4f\n" % (
            stamp, args.primary, ",".join(extra_recipes), ",".join(models),
            test_rows[0]["test_macro_f1"]))
    for r in test_rows:
        print("[stack] TEST %-52s macro-F1 %.4f  acc %.4f" % (
            r["prediction"], r["test_macro_f1"], r["test_accuracy"]))
    for r in comparison_rows:
        print("[stack] TEST %s delta vs %s: %+.4f [%+.4f, %+.4f], group-permutation p=%.4f" % (
            r["primary"], r["versus"], r["delta_macro_f1"], r["delta_ci95_low_group_bootstrap"],
            r["delta_ci95_high_group_bootstrap"], r["p_macro_f1_group_permutation"]))
    with open(os.path.join(run_dir, "test_evaluations.log")) as fh:
        n_evals = sum(1 for _ in fh)
    if n_evals > 1:
        print("[stack] NOTE: the test split has now been evaluated %d times in this run "
              "(see test_evaluations.log); report every evaluation." % n_evals)
    print("[stack] Outputs: %s" % out_dir)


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
    parser.add_argument("--primary", default="blend+bias",
                        help="Pre-specified confirmatory recipe (stack stage).")
    parser.add_argument("--skip-test", action="store_true",
                        help="Stack stage: nested OOF only, do not touch the test split.")
    parser.add_argument("--compare-recipes", nargs="+",
                        help="Also evaluate these recipes on the test set (exploratory).")
    parser.add_argument("--recipes-only", action="store_true",
                        help="Evaluate only primary, reference and comparison recipes.")
    args = parser.parse_args()
    if args.stage == "base":
        if not args.models:
            parser.error("--models is required for the base stage")
        if [s for s in args.seeds if s not in SEEDS]:
            parser.error("Seeds must come from %s (inner selection splits index them)"
                         % SEEDS)
        stage_base(args)
    else:
        stage_stack(args)


if __name__ == "__main__":
    main()
