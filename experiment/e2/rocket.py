# -*- coding: utf-8 -*-
"""E2 MiniRocket / MultiRocket-Hydra baselines (design.md §3.1).

Pure-PyTorch reimplementation of MiniRocket (Dempster et al., 2021) plus the
Hydra transform (Dempster et al., 2023), frozen features + ridge logistic
classifier (class-balanced), PPV pooling.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_minirocket_weights(n_kernels, in_ch, k, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.zeros(n_kernels, in_ch, k)
    for i in range(n_kernels):
        n_pos = int(torch.randint(1, k, (1,), generator=g))
        perm = torch.randperm(k, generator=g)[:n_pos]
        w[i, int(torch.randint(0, in_ch, (1,), generator=g)), perm] = 1.0
    return w


class MiniRocketFeatures(nn.Module):
    def __init__(self, in_ch=3, n_kernels=84, max_dilations=32, seed=0,
                 n_points=961):
        super().__init__()
        self.k = 9
        self.weights = nn.Parameter(_make_minirocket_weights(n_kernels, in_ch, self.k, seed),
                                    requires_grad=False)
        max_power = max(0, int(np.log2(max(1, (n_points - 1) // (self.k - 1)))))
        powers = list(range(min(max_dilations, max_power + 1)))
        self.dilations = [1 << powers[i % len(powers)] for i in range(n_kernels)]
        self.register_buffer("bias", torch.zeros(len(self.dilations)))
        self._bias_set = False

    def _conv(self, x):
        outs = []
        for i, d in enumerate(self.dilations):
            pad = (self.k - 1) * d // 2
            outs.append(F.conv1d(x, self.weights[i:i + 1], padding=pad, dilation=d))
        return outs

    def fit_biases(self, x):
        with torch.no_grad():
            for i, o in enumerate(self._conv(x)):
                self.bias[i] = o.quantile(0.25).item()
        self._bias_set = True

    def forward(self, x):
        """x: (B, C, L) -> (B, n_kernels) PPV features."""
        if not self._bias_set:
            self.fit_biases(x)
        return torch.stack([(o > self.bias[i]).float().mean(-1).squeeze(1)
                            for i, o in enumerate(self._conv(x))], 1)


class HydraFeatures(nn.Module):
    """Hydra: exponential-dilated random {-1,1} kernels, mean-diff pooling."""

    def __init__(self, in_ch=3, n_kernels_per_group=8, n_groups=64, k=9,
                 seed=0, n_points=961):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.k = k
        self.n_groups = n_groups
        alpha = torch.rand(n_groups, generator=g) * 2 - 1
        self.register_buffer("alpha", alpha.view(n_groups, 1, 1, 1))
        base = (torch.rand(n_groups, n_kernels_per_group, in_ch, k, generator=g) < 0.5).float()
        self.register_buffer("weights", base * 2 - 1)
        max_power = max(0, int(np.log2(max(1, (n_points - 1) // (k - 1)))))
        self.dilations = [1 << i for i in range(min(n_groups, max_power + 1))]

    def forward(self, x):
        """x: (B, C, L) -> (B, n_groups * kpg * 2)."""
        feats = []
        for gi, d in enumerate(self.dilations):
            pad = (self.k - 1) * d // 2
            c = F.conv1d(x, self.weights[gi], padding=pad, dilation=d) * self.alpha[gi]
            m = c.mean(-1)
            pos = c.clamp_min(0).mean(-1)
            feats += [m, pos - m]
        return torch.cat(feats, 1)


class RocketClassifier:
    """Frozen Rocket features + balanced logistic regression."""

    def __init__(self, kind="minirocket", seed=0, device=None):
        assert kind in ("minirocket", "multirocket_hydra")
        self.kind, self.seed = kind, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _modules(self, in_ch, n_points):
        mr = MiniRocketFeatures(in_ch=in_ch, seed=self.seed, n_points=n_points).to(self.device)
        hy = HydraFeatures(in_ch=in_ch, seed=self.seed, n_points=n_points).to(self.device) \
            if self.kind == "multirocket_hydra" else None
        return mr, hy

    @torch.no_grad()
    def _extract(self, X, fit=False):
        if fit:
            self.mr_, self.hy_ = self._modules(X.shape[-1], X.shape[1])
        features = []
        for start in range(0, len(X), 128):
            Xt = torch.as_tensor(
                X[start:start + 128], dtype=torch.float32, device=self.device
            ).transpose(1, 2)
            if fit and start == 0:
                self.mr_.fit_biases(Xt)
            F_ = self.mr_(Xt)
            if self.hy_ is not None:
                F_ = torch.cat([F_, self.hy_(Xt)], 1)
            features.append(F_)
        return torch.cat(features, dim=0)

    def fit(self, X, y):
        labels = torch.as_tensor(y, dtype=torch.long, device=self.device)
        features = self._extract(X, fit=True)
        weights = 1.0 / torch.bincount(
            labels, minlength=int(labels.max()) + 1).clamp_min(1).float()
        self.coef_ = torch.zeros(
            features.shape[1], int(labels.max()) + 1,
            dtype=features.dtype, device=self.device, requires_grad=True)
        self.intercept_ = torch.zeros(
            int(labels.max()) + 1, dtype=features.dtype, device=self.device,
            requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [self.coef_, self.intercept_], max_iter=200, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad(set_to_none=True)
            logits = features @ self.coef_ + self.intercept_
            loss = F.cross_entropy(logits, labels, weight=weights)
            loss = loss + 1e-4 * self.coef_.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        return self

    def predict(self, X):
        with torch.no_grad():
            return (self._extract(X) @ self.coef_ + self.intercept_).argmax(1).cpu().numpy()
