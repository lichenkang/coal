# -*- coding: utf-8 -*-
"""E2 common: config, label maps, metrics (design.md §2.2, §3.2/§3.3)."""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(ROOT, "database.db")
DATA_DIR = os.path.join(ROOT, "data")
CACHE_PATH = os.path.join(ROOT, "experiment", "e2_cache", "curves_time_series_v3.npz")
OUT_DIR = os.path.join(ROOT, "experiment", "e2_output")
os.makedirs(OUT_DIR, exist_ok=True)

# --- elapsed-time grid: 0->160 minutes at 10-second intervals ---
TIME_START_MIN, TIME_END_MIN, DT = 0.0, 160.0, 1.0 / 6.0
GRID = np.round(np.arange(
    TIME_START_MIN, TIME_END_MIN + 1e-9, DT), 6)  # 961 points
N_POINTS = len(GRID)
GLOBAL_SCALE = 10.0                                # one global displacement scale (mm)

CLASS_ORDER = [
    "Zigzag", "Mountain", "Mountain-zigzag mixed", "Smooth descending",
    "Micro-wave", "Waveform", "Smooth sloping", "Zigzag-mountain mixed",
    "Invalid",
]
CLASS_ZH_TO_EN = {
    "之字型": "Zigzag",
    "山型": "Mountain",
    "山之混合型": "Mountain-zigzag mixed",
    "平滑下降型": "Smooth descending",
    "微波型": "Micro-wave",
    "波形": "Waveform",
    "平滑斜降型": "Smooth sloping",
    "之山混合型": "Zigzag-mountain mixed",
    "无效数据": "Invalid",
}
CLASS_EN = {label: label for label in CLASS_ORDER}
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_ORDER)}
N_CLASSES = len(CLASS_ORDER)
INVALID_IDX = CLASS_TO_IDX["Invalid"]

# --- compositional factor mapping (design.md §3.2 table) --------------------
TREND_OSC_DOM, TREND_UNIFORM, TREND_STEEP, TREND_PEAK, TREND_INV = range(5)
N_TREND = 5
OSC_SAW, OSC_SINE, OSC_MICRO, OSC_NONE, OSC_LOCAL, OSC_INV = range(6)
N_OSC = 6
CLASS_TO_FACTORS = {  # class -> (trend, oscillation)
    "Zigzag": (TREND_OSC_DOM, OSC_SAW),
    "Waveform": (TREND_OSC_DOM, OSC_SINE),
    "Micro-wave": (TREND_OSC_DOM, OSC_MICRO),
    "Smooth descending": (TREND_UNIFORM, OSC_NONE),
    "Smooth sloping": (TREND_STEEP, OSC_NONE),
    "Mountain": (TREND_PEAK, OSC_NONE),
    "Mountain-zigzag mixed": (TREND_PEAK, OSC_LOCAL),
    "Zigzag-mountain mixed": (TREND_PEAK, OSC_SAW),
    "Invalid": (TREND_INV, OSC_INV),
}
# A[i, t*6+o] = 1: 9 x 30, one-to-one for valid classes
A_MATRIX = np.zeros((N_CLASSES, N_TREND * N_OSC))
for _c, (_t, _o) in CLASS_TO_FACTORS.items():
    A_MATRIX[CLASS_TO_IDX[_c], _t * N_OSC + _o] = 1.0

SEEDS = [42, 43, 44, 45, 46]     # design.md §3.3: 5 seeds


def categorical_kl(target, prediction, eps=1e-8):
    """KL(target || prediction) with finite gradients for structural zeros."""
    target = target.clamp_min(eps)
    target = target / target.sum(dim=1, keepdim=True)
    prediction = prediction.clamp_min(eps)
    prediction = prediction / prediction.sum(dim=1, keepdim=True)
    return (target * (target.log() - prediction.log())).sum(dim=1).mean()


# ------------------------------------------------------------------ metrics
def t1_metrics(y_true, y_pred):
    """Macro-F1 (primary), accuracy, balanced accuracy, Cohen's kappa,
    per-class F1, confusion; each with and without Invalid (§2.1.6)."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                                 cohen_kappa_score, confusion_matrix)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for name, mask in [("with_invalid", np.ones(len(y_true), bool)),
                       ("without_invalid", y_true != INVALID_IDX)]:
        yt, yp = y_true[mask], y_pred[mask]
        labels = list(range(N_CLASSES)) if name == "with_invalid" else \
            [i for i in range(N_CLASSES) if i != INVALID_IDX]
        if len(yt) == 0:
            out[name] = {
                "macro_f1": float("nan"),
                "accuracy": float("nan"),
                "balanced_acc": float("nan"),
                "kappa": float("nan"),
                "per_class_f1": [float("nan")] * len(labels),
                "confusion": np.zeros((len(labels), len(labels)), dtype=int),
            }
            continue
        confusion_labels = labels + [-1]
        safe_predictions = np.where(np.isin(yp, labels), yp, -1)
        full_confusion = confusion_matrix(
            yt, safe_predictions, labels=confusion_labels)
        per_class_f1 = []
        for i in range(len(labels)):
            true_positive = full_confusion[i, i]
            false_positive = full_confusion[:, i].sum() - true_positive
            false_negative = full_confusion[i, :].sum() - true_positive
            denominator = 2 * true_positive + false_positive + false_negative
            per_class_f1.append(
                2 * true_positive / denominator if denominator else 0.0)
        out[name] = {
            "macro_f1": float(np.mean(per_class_f1)),
            "accuracy": accuracy_score(yt, yp),
            "balanced_acc": balanced_accuracy_score(yt, yp),
            "kappa": cohen_kappa_score(yt, yp),
            "per_class_f1": per_class_f1,
            "confusion": full_confusion[:-1, :-1],
        }
    return out


def bootstrap_ci(y_true, y_pred, n_boot=2000, seed=0, exclude_invalid=False):
    """95% bootstrap CI of macro-F1 over test curves."""
    from sklearn.metrics import confusion_matrix
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if exclude_invalid:
        m = y_true != INVALID_IDX
        y_true, y_pred = y_true[m], y_pred[m]
    n = len(y_true)
    if n == 0:
        raise ValueError("Cannot bootstrap macro-F1 from an empty test set")
    labels = [i for i in range(N_CLASSES) if not exclude_invalid or i != INVALID_IDX]
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sample_true, sample_pred = y_true[idx], y_pred[idx]
        safe_predictions = np.where(np.isin(sample_pred, labels), sample_pred, -1)
        confusion = confusion_matrix(sample_true, safe_predictions,
                                     labels=labels + [-1])
        f1_values = []
        for i in range(len(labels)):
            tp = confusion[i, i]
            fp = confusion[:, i].sum() - tp
            fn = confusion[i, :].sum() - tp
            denom = 2 * tp + fp + fn
            f1_values.append(2 * tp / denom if denom else 0.0)
        stats.append(float(np.mean(f1_values)))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar(y_true, pred_a, pred_b):
    """McNemar test (continuity-corrected chi2, df=1) of model A vs model B."""
    from scipy.stats import chi2
    y_true = np.asarray(y_true)
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b01 = int((~a_ok & b_ok).sum())   # A wrong, B right
    b10 = int((a_ok & ~b_ok).sum())   # A right, B wrong
    n = b01 + b10
    if n == 0:
        return dict(b01=b01, b10=b10, chi2=0.0, p=1.0)
    chi = (abs(b01 - b10) - 1.0) ** 2 / n
    return dict(b01=b01, b10=b10, chi2=chi, p=float(chi2.sf(chi, 1)))


def class_balanced_weights(y, beta=0.9999):
    """Effective-number-of-samples class weights (design.md §3.3)."""
    y = np.asarray(y)
    counts = np.bincount(y, minlength=N_CLASSES).astype(float)
    eff = (1.0 - beta ** counts) / (1.0 - beta)
    w = 1.0 / np.maximum(eff, 1e-8)
    return w / w.sum() * N_CLASSES
