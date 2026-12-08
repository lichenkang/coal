"""Linear-descriptor MoE and an OOF-trained sequence/XGBoost gate."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit

from coalcurve_st import CoalCurveSequence
from training_utils import (
    apply_robust_scaler, augment_curves, case_batches, fit_robust_scaler,
    grouped_train_validation_split, prepare_sequence_inputs, seed_everything,
)


class LinearDescriptorMoE(nn.Module):
    """Two probability experts with a per-curve linear gate."""

    def __init__(self, n_features, n_classes):
        super().__init__()
        self.sequence = CoalCurveSequence(n_classes)
        self.descriptor = nn.Linear(n_features, n_classes)
        self.gate = nn.Linear(128 + n_features, 1)

    def forward(self, curves, descriptors):
        embedding = self.sequence.embeddings(curves)
        seq_logits = self.sequence.classifier(embedding)
        desc_logits = self.descriptor(descriptors)
        gate = torch.sigmoid(self.gate(torch.cat((embedding, descriptors), dim=1)))
        probs = gate * seq_logits.softmax(1) + (1 - gate) * desc_logits.softmax(1)
        return probs, seq_logits, desc_logits, gate


def _probabilities(model, curves, features, indices, device):
    model.eval()
    result = []
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            batch = indices[start:start + 128]
            x = torch.as_tensor(curves[batch], device=device)
            d = torch.as_tensor(features[batch], device=device)
            result.append(model(x, d)[0].cpu().numpy())
    return np.concatenate(result)


def _train(curves, features, labels, cases, indices, seed, epochs, device,
           displacement_scale, validation_indices=None):
    from common import N_CLASSES
    from sklearn.metrics import f1_score

    seed_everything(seed)
    rng = np.random.default_rng(seed)
    model = LinearDescriptorMoE(features.shape[1], N_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    best_score, best_epoch, stale = -1.0, epochs, 0
    for epoch in range(epochs):
        model.train()
        for batch in case_batches(indices, cases, 32, rng, shuffle=True):
            x = torch.as_tensor(curves[batch], device=device)
            x = augment_curves(x, 0.5 * 0.0533 / 10.0 / displacement_scale)
            d = torch.as_tensor(features[batch], device=device)
            y = torch.as_tensor(labels[batch], dtype=torch.long, device=device)
            probs, seq_logits, desc_logits, gate = model(x, d)
            loss = F.nll_loss(probs.clamp_min(1e-8).log(), y)
            loss = loss + 0.25 * (
                F.cross_entropy(seq_logits, y) + F.cross_entropy(desc_logits, y))
            loss = loss + 0.1 * (gate.mean() - 0.5).square()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        if validation_indices is not None:
            pred = _probabilities(model, curves, features, validation_indices, device)
            score = f1_score(labels[validation_indices], pred.argmax(1),
                             labels=range(N_CLASSES), average="macro", zero_division=0)
            if score > best_score:
                best_score, best_epoch, stale = score, epoch + 1, 0
            else:
                stale += 1
                if stale >= 20:
                    break
    return model if validation_indices is None else best_epoch


def fit_linear_moe(data, features, fit_idx, predict_idx, seed, epochs, device):
    inner_train, inner_val = grouped_train_validation_split(
        fit_idx, data["groups"], data["y"], seed)
    curves, scale = prepare_sequence_inputs(data, inner_train)
    median, spread = fit_robust_scaler(features[inner_train], axis=0)
    normalized = apply_robust_scaler(features, median, spread)
    best_epoch = _train(curves, normalized, data["y"], data["cases"], inner_train,
                        seed, epochs, device, scale, validation_indices=inner_val)

    curves, scale = prepare_sequence_inputs(data, fit_idx)
    median, spread = fit_robust_scaler(features[fit_idx], axis=0)
    normalized = apply_robust_scaler(features, median, spread)
    model = _train(curves, normalized, data["y"], data["cases"], fit_idx,
                   seed, best_epoch, device, scale)
    return _probabilities(model, curves, normalized, predict_idx, device)


def _gate_features(seq, tree):
    return np.concatenate((seq, tree, np.ones((len(seq), 1))), axis=1)


def fit_xgb_gate(seq, tree, y):
    """Fit a linear gate to cross-fitted expert probabilities, never in-sample fits."""
    features = _gate_features(seq, tree)
    a = seq[np.arange(len(y)), y]
    b = tree[np.arange(len(y)), y]

    def objective(weights):
        gate = expit(features @ weights)
        mixture = np.maximum(gate * a + (1 - gate) * b, 1e-12)
        regularizer = 0.01 * np.dot(weights[:-1], weights[:-1])
        balance = 0.1 * (gate.mean() - 0.5) ** 2
        loss = -np.log(mixture).mean() + regularizer + balance
        derivative = (-(a - b) / mixture / len(y)
                      + 0.2 * (gate.mean() - 0.5) / len(y))
        gradient = features.T @ (derivative * gate * (1 - gate))
        gradient[:-1] += 0.02 * weights[:-1]
        return loss, gradient

    result = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError("XGBoost gate optimization failed: %s" % result.message)
    return result.x


def apply_xgb_gate(seq, tree, weights):
    gate = expit(_gate_features(seq, tree) @ weights)[:, None]
    return gate * seq + (1 - gate) * tree
