# -*- coding: utf-8 -*-
"""E2 hand-crafted features for classical ML baselines (design.md §3.1).

catch22/tsfresh are not installed in this environment, so we implement the
domain feature set named in the design (peak count, mean oscillation
amplitude, final contraction, slope by elapsed-time segment, FFT band energy)
plus generic statistics, all on the common elapsed-time grid.
"""
import numpy as np

from common import GRID, GLOBAL_SCALE


def _features_one(X):
    """X: (961, 3) = [d, d', observed] on the elapsed-time grid."""
    d = X[:, 0] * GLOBAL_SCALE          # back to mm
    d1 = X[:, 1] * GLOBAL_SCALE
    n = len(d)
    f = {}
    # global stats
    f["d_mean"] = d.mean(); f["d_std"] = d.std()
    f["d_min"] = d.min(); f["d_max"] = d.max()
    f["d_final"] = d[-1]; f["d_range"] = d.max() - d.min()
    f["d_final_minus_min"] = d[-1] - d.min()
    f["d_total_drop"] = d[0] - d[-1]
    # detrended oscillation (~40 C moving baseline)
    k = 81
    pad = np.pad(d, (k // 2, k // 2), mode="edge")
    trend = np.convolve(pad, np.ones(k) / k, mode="valid")
    r = d - trend
    f["osc_amp_mean"] = np.abs(r).mean()
    f["osc_amp_std"] = np.abs(r).std()
    f["osc_rms"] = np.sqrt((r ** 2).mean())
    f["osc_signed_std"] = r.std()
    # peak / valley counts on the residual
    thr = max(0.1, 0.5 * np.abs(r).std())
    peaks = valleys = 0
    for i in range(1, n - 1):
        if r[i] > thr and r[i] >= r[i - 1] and r[i] >= r[i + 1]:
            peaks += 1
        if r[i] < -thr and r[i] <= r[i - 1] and r[i] <= r[i + 1]:
            valleys += 1
    f["n_peaks"] = peaks; f["n_valleys"] = valleys
    f["n_extrema"] = peaks + valleys
    # derivative zigzag-ness
    s = np.sign(d1)
    f["d1_sign_changes"] = int((s[1:] * s[:-1] < 0).sum())
    f["d1_abs_mean"] = np.abs(d1).mean()
    f["d1_abs_max"] = np.abs(d1).max()
    # main peak shape (Mountain-ness)
    ipk = int(np.argmax(d))
    imin = int(np.argmin(d))
    f["argmax_time_min"] = GRID[ipk]
    f["argmin_time_min"] = GRID[imin]
    f["peak_value"] = d[ipk]
    left = d[ipk] - d[0]; right = d[ipk] - d[-1]
    f["peak_left_rise"] = left; f["peak_right_drop"] = right
    f["peak_symmetry"] = abs(left - right) / (abs(left) + abs(right) + 1e-6)
    half = (d[ipk] + max(np.maximum(d.min(), d[0]), d[ipk] - (d[ipk] - d.min()))) / 2
    f["peak_width_50_min"] = float(
        (d > half).sum() * (GRID[1] - GRID[0]))
    # Trend and oscillation summaries over four equal elapsed-time segments.
    for lo, hi in [(0, 40), (40, 80), (80, 120), (120, 160)]:
        m = (GRID >= lo) & (GRID < hi)
        if m.sum() > 1:
            f["slope_min_%d_%d" % (lo, hi)] = np.polyfit(GRID[m], d[m], 1)[0]
            f["osc_rms_min_%d_%d" % (lo, hi)] = np.sqrt((r[m] ** 2).mean())
    f["slope_global"] = np.polyfit(GRID, d, 1)[0]
    f["frac_negative_slope"] = float((d1 < 0).mean())
    d_std = d.std()
    f["corr_time_d"] = (np.corrcoef(GRID, d)[0, 1]
                     if d_std > 1e-12 else 0.0)
    # FFT band energy of the residual (cycles per minute).
    rw = r - r.mean()
    spec = np.abs(np.fft.rfft(rw * np.hanning(n))) ** 2
    freqs = np.fft.rfftfreq(n, d=GRID[1] - GRID[0])
    total = spec.sum() + 1e-12
    for name, (flo, fhi) in [("fft_low", (0.0, 1 / 40)),
                             ("fft_mid", (1 / 40, 1 / 10)),
                             ("fft_high", (1 / 10, 3 / 8)),
                             ("fft_vhigh", (3 / 8, np.inf))]:
        m = (freqs >= flo) & (freqs < fhi)
        f[name + "_frac"] = spec[m].sum() / total
        f[name + "_domfreq"] = freqs[m][np.argmax(spec[m])] if m.any() else 0.0
    f["spectral_entropy"] = float(-(spec / total * np.log(spec / total + 1e-12)).sum())
    # Fraction of the nominal recording window actually observed.
    f["observed_fraction"] = X[:, 2].mean()
    # noise proxy
    rd = np.diff(d)
    f["noise_iqr"] = np.percentile(rd, 75) - np.percentile(rd, 25)
    return f


FEATURE_NAMES = list(_features_one(np.zeros((len(GRID), 3))).keys())
N_FEATURES = len(FEATURE_NAMES)


def extract_features(X):
    """X: (N, 961, 3) -> (N, n_features)."""
    return np.stack([[f[k] for k in FEATURE_NAMES]
                     for f in map(_features_one, X)]).astype(np.float32)
