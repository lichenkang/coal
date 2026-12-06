# -*- coding: utf-8 -*-
"""E2 DTW-1NN baseline (design.md §3.1), numba-accelerated z-normalised DTW
with Sakoe-Chiba band."""
import numpy as np
import torch
from numba import njit


@njit(cache=True)
def _dtw(x, y, window):
    n, m = len(x), len(y)
    w = max(window, abs(n - m))
    INF = 1e30
    prev = np.full(m + 1, INF)
    cur = np.full(m + 1, INF)
    prev[0] = 0.0
    for i in range(1, n + 1):
        cur.fill(INF)
        j0 = max(1, i - w); j1 = min(m, i + w)
        for j in range(j0, j1 + 1):
            cost = (x[i - 1] - y[j - 1]) ** 2
            cur[j] = cost + min(prev[j], cur[j - 1], prev[j - 1])
        prev, cur = cur, prev
    return np.sqrt(prev[m])


def znorm(x):
    s = x.std()
    return (x - x.mean()) / (s + 1e-8)


class DTW1NN:
    """1-NN on displacement channel, Sakoe-Chiba window = window_frac * L."""

    def __init__(self, window_frac=0.1):
        self.window_frac = window_frac

    def fit(self, X, y):
        self.X_ = np.stack([znorm(x[:, 0].astype(np.float64)) for x in X])
        self.y_ = np.asarray(y)
        return self

    def predict(self, X):
        win = int(self.window_frac * self.X_.shape[1])
        out = np.empty(len(X), dtype=self.y_.dtype)
        for i, x in enumerate(X):
            zx = znorm(x[:, 0].astype(np.float64))
            d = np.array([_dtw(zx, xj, win) for xj in self.X_])
            out[i] = self.y_[d.argmin()]
        return out


class GpuDTW1NN:
    """GPU 1-NN DTW on a uniformly downsampled displacement channel."""

    def __init__(self, window_frac=0.1, stride=16, device="cuda"):
        self.window_frac = window_frac
        self.stride = stride
        self.device = device

    def fit(self, X, y):
        x = torch.as_tensor(X[:, ::self.stride, 0], dtype=torch.float32,
                            device=self.device)
        self.X_ = (x - x.mean(1, keepdim=True)) / (
            x.std(1, keepdim=True, unbiased=False) + 1e-8)
        self.y_ = torch.as_tensor(y, dtype=torch.long, device=self.device)
        return self

    @torch.no_grad()
    def _distances(self, query, train):
        n = query.shape[0]
        batch = train.shape[0]
        window = max(int(self.window_frac * n), 1)
        inf = torch.tensor(float("inf"), device=self.device)
        dp = torch.full((batch, n + 1, n + 1), inf, device=self.device)
        dp[:, 0, 0] = 0
        for diagonal in range(2, 2 * n + 1):
            lo = max(1, diagonal - n)
            hi = min(n, diagonal - 1)
            i = torch.arange(lo, hi + 1, device=self.device)
            j = diagonal - i
            valid = (i - j).abs() <= window
            i, j = i[valid], j[valid]
            if not len(i):
                continue
            cost = (train[:, i - 1] - query[j - 1]).square()
            previous = torch.minimum(
                torch.minimum(dp[:, i - 1, j], dp[:, i, j - 1]),
                dp[:, i - 1, j - 1])
            dp[:, i, j] = cost + previous
        return dp[:, n, n].sqrt()

    @torch.no_grad()
    def predict(self, X, batch_size=128):
        x = torch.as_tensor(X[:, ::self.stride, 0], dtype=torch.float32,
                            device=self.device)
        x = (x - x.mean(1, keepdim=True)) / (
            x.std(1, keepdim=True, unbiased=False) + 1e-8)
        predictions = []
        for query in x:
            best_dist = torch.full((), float("inf"), device=self.device)
            best_label = self.y_[0]
            for start in range(0, len(self.X_), batch_size):
                stop = min(start + batch_size, len(self.X_))
                distances = self._distances(query, self.X_[start:stop])
                distance, index = distances.min(0)
                if distance < best_dist:
                    best_dist = distance
                    best_label = self.y_[start + index]
            predictions.append(best_label)
        return torch.stack(predictions).cpu().numpy()
