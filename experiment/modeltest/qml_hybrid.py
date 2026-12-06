#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hybrid variational-quantum classifier on training-fold curve descriptors.

The state-vector circuit is simulated with PyTorch; this is QML research code,
not execution on quantum hardware.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
E2_DIR = os.path.join(ROOT, "experiment", "e2")
if E2_DIR not in sys.path:
    sys.path.insert(0, E2_DIR)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from modeltest_utils import (  # noqa: E402
    MODELTEST_OUT_DIR, SEEDS, device_from_arg, load_e2_dataset,
    save_results, validate_seeds,
)
from features import extract_features  # noqa: E402
from training_utils import (  # noqa: E402
    case_batches, extract_morphology_features,
    fit_robust_scaler, grouped_train_validation_split,
    apply_robust_scaler, seed_everything,
)
from modeltest_utils import N_CLASSES, t1_metrics  # noqa: E402

N_QUBITS = 6
N_LAYERS = 2
MAX_EPOCHS = 50
PATIENCE = 10


def _rotate_y(state, angle, qubit):
    batch, dimension = state.shape
    left = 1 << qubit
    right = dimension >> (qubit + 1)
    pairs = state.reshape(batch, left, 2, right)
    zero, one = pairs[:, :, 0], pairs[:, :, 1]
    if angle.ndim == 0:
        angle = angle.expand(batch)
    cosine = torch.cos(angle / 2).view(batch, 1, 1)
    sine = torch.sin(angle / 2).view(batch, 1, 1)
    rotated = torch.stack(
        (cosine * zero - sine * one,
         sine * zero + cosine * one), dim=2)
    return rotated.reshape(batch, dimension)


def _rotate_z(state, angle, qubit):
    batch, dimension = state.shape
    left = 1 << qubit
    right = dimension >> (qubit + 1)
    pairs = state.reshape(batch, left, 2, right)
    zero, one = pairs[:, :, 0], pairs[:, :, 1]
    if angle.ndim == 0:
        angle = angle.expand(batch)
    half_angle = angle / 2
    cosine = torch.cos(half_angle)
    sine = torch.sin(half_angle)
    phase_zero = torch.complex(cosine, -sine).view(batch, 1, 1)
    phase_one = torch.complex(cosine, sine).view(batch, 1, 1)
    rotated = torch.stack(
        (phase_zero * zero, phase_one * one), dim=2)
    return rotated.reshape(batch, dimension)


def _cnot_indices(n_qubits, control, target):
    basis = torch.arange(1 << n_qubits)
    control_is_one = (basis >> control) & 1
    target_is_one = (basis >> target) & 1
    flip_target = control_is_one
    return basis ^ ((flip_target & 1) << target)


class VariationalQuantumClassifier(nn.Module):
    """Small angle-encoded circuit with trainable rotations and ring entanglers."""

    def __init__(self, n_qubits=N_QUBITS, n_layers=N_LAYERS,
                 n_classes=N_CLASSES):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.rotations = nn.Parameter(
            torch.empty(n_layers, n_qubits, 2).uniform_(-0.15, 0.15))
        permutations = torch.stack([
            _cnot_indices(n_qubits, control, (control + 1) % n_qubits)
            for control in range(n_qubits)
        ])
        self.register_buffer("cnot_permutations", permutations)
        basis = torch.arange(1 << n_qubits)
        z_eigenvalues = torch.stack([
            1.0 - 2.0 * ((basis >> qubit) & 1).float()
            for qubit in range(n_qubits)
        ])
        self.register_buffer("z_eigenvalues", z_eigenvalues)
        self.readout = nn.Sequential(
            nn.Linear(n_qubits, 32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, n_classes),
        )

    def quantum_features(self, values):
        batch = len(values)
        state = torch.zeros(
            batch, 1 << self.n_qubits, dtype=torch.complex64,
            device=values.device)
        state[:, 0] = 1.0 + 0.0j

        # PCA coordinates are bounded before they become physical rotation angles.
        angles = torch.pi * torch.tanh(values)
        for qubit in range(self.n_qubits):
            state = _rotate_y(state, angles[:, qubit], qubit)
        for layer in range(self.n_layers):
            for qubit in range(self.n_qubits):
                state = _rotate_y(
                    state, self.rotations[layer, qubit, 0], qubit)
                state = _rotate_z(
                    state, self.rotations[layer, qubit, 1], qubit)
            for control in range(self.n_qubits):
                state = state.index_select(
                    1, self.cnot_permutations[control])

        probabilities = state.abs().square()
        return probabilities @ self.z_eigenvalues.T

    def forward(self, values):
        return self.readout(self.quantum_features(values))


def descriptor_matrix(curves):
    features = np.concatenate(
        (extract_features(curves),
         extract_morphology_features(curves[:, :, 0])),
        axis=1).astype(np.float32)
    if features.shape[1] != 136:
        raise ValueError(
            "The E2 design requires 136 QML descriptors, got %d"
            % features.shape[1])
    if not np.isfinite(features).all():
        raise ValueError("QML descriptors contain non-finite values")
    return features


def _fold_pca_features(features, fit_indices, seed):
    median, scale = fit_robust_scaler(features[fit_indices], axis=0)
    scaled = apply_robust_scaler(features, median, scale)
    pca = PCA(n_components=N_QUBITS, random_state=seed)
    pca.fit(scaled[fit_indices])
    transformed = pca.transform(scaled).astype(np.float32)
    if not np.isfinite(transformed).all():
        raise ValueError("QML PCA features contain non-finite values")
    return transformed


def _predict(model, features, indices, device):
    model.eval()
    predictions = np.empty(len(features), dtype=np.int64)
    with torch.no_grad():
        for start in range(0, len(indices), 64):
            batch_indices = indices[start:start + 64]
            values = torch.as_tensor(
                features[batch_indices], device=device)
            predictions[batch_indices] = model(values).argmax(1).cpu().numpy()
    return predictions[indices]


def _fit(model, features, labels, cases, train_indices, epochs, seed,
         device, validation_indices=None):
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    labels_tensor = torch.as_tensor(labels, dtype=torch.long, device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.01, weight_decay=1e-3)
    best_epoch, best_score, stale, best_state = epochs, -1.0, 0, None
    for epoch in range(epochs):
        model.train()
        for batch_indices in case_batches(
                train_indices, cases, 32, rng, shuffle=True):
            x = torch.as_tensor(features[batch_indices], device=device)
            target = labels_tensor[batch_indices]
            loss = F.cross_entropy(
                model(x), target, label_smoothing=0.02)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if validation_indices is None:
            continue
        validation_prediction = _predict(
            model, features, validation_indices, device)
        score = t1_metrics(
            labels[validation_indices], validation_prediction
        )["with_invalid"]["macro_f1"]
        if score > best_score:
            best_epoch, best_score, stale = epoch + 1, float(score), 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    if validation_indices is not None and best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    seeds = validate_seeds(parser, args.seeds)
    device = device_from_arg(args.device)
    data, train_indices, test_indices = load_e2_dataset()
    print("Extracting fixed curve descriptors for the QML candidate", flush=True)
    raw_features = descriptor_matrix(data["X"])
    predictions_by_seed = {}
    output_dir = os.path.join(MODELTEST_OUT_DIR, "qml_hybrid")
    weight_dir = os.path.join(output_dir, "weights")
    os.makedirs(weight_dir, exist_ok=True)

    for seed in seeds:
        inner_train, inner_validation = grouped_train_validation_split(
            train_indices, data["groups"], data["y"], seed)
        fold_features = _fold_pca_features(raw_features, inner_train, seed)
        validation_model, best_epoch, val_score = _fit(
            VariationalQuantumClassifier().to(device), fold_features,
            data["y"], data["cases"], inner_train, args.epochs, seed, device,
            validation_indices=inner_validation)

        final_features = _fold_pca_features(raw_features, train_indices, seed)
        final_model, _, _ = _fit(
            VariationalQuantumClassifier().to(device), final_features,
            data["y"], data["cases"], train_indices, best_epoch, seed, device)
        prediction = _predict(
            final_model, final_features, test_indices, device)
        predictions_by_seed[seed] = prediction
        torch.save(
            final_model.state_dict(),
            os.path.join(weight_dir, "seed_%d.pt" % seed))
        score = t1_metrics(
            data["y"][test_indices], prediction
        )["with_invalid"]["macro_f1"]
        print(
            "Seed %d: best_epoch=%d validation_macro_f1=%.4f "
            "test_macro_f1=%.4f" % (seed, best_epoch, val_score, score),
            flush=True)
        del validation_model

    save_results(
        "qml_hybrid", predictions_by_seed, data["y"][test_indices],
        data["ids"][test_indices])


if __name__ == "__main__":
    main()
