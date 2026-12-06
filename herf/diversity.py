"""Diversity of a set of expert predictions, computed without any fusion network.

mean_error_corr_pixel      mean pairwise Pearson correlation of the signed pixel errors
mean_over_best             MAE of the plain mean / MAE of the best expert
pixel_oracle_over_best     MAE of choosing the best expert at every pixel / MAE of the best expert
best_share_samples         share of samples on which each expert is the most accurate
"""
from itertools import combinations

import numpy as np


def rank(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r


def diag(preds, y, names):
    err = {k: preds[k] - y for k in names}
    mae_s = np.stack([np.abs(err[k]).mean((1, 2)) for k in names], 1)   # samples x experts
    mae = mae_s.mean(0)
    best = int(np.argmin(mae))
    absr = np.stack([np.abs(err[k]) for k in names], 0)
    pix_win = np.bincount(absr.argmin(0).ravel(), minlength=len(names)) / absr[0].size
    samp_win = np.bincount(mae_s.argmin(1), minlength=len(names)) / len(y)
    mean_mae = float(np.abs(np.mean([preds[k] for k in names], 0) - y).mean())
    out = {
        "samples": int(len(y)), "experts": names,
        "mae": dict(zip(names, map(float, mae))),
        "best_single": names[best],
        "second_best_gap_pct": float(100 * (np.sort(mae)[1] - mae[best]) / mae[best]),
        "mean_over_best": mean_mae / float(mae[best]),
        "sample_oracle_over_best": float(mae_s.min(1).mean() / mae[best]),
        "pixel_oracle_over_best": float(absr.min(0).mean() / mae[best]),
        "best_share_samples": dict(zip(names, map(float, samp_win))),
        "best_share_pixels": dict(zip(names, map(float, pix_win))),
        "error_corr_pixel": {}, "sample_mae_spearman": {},
    }
    for i, j in combinations(range(len(names)), 2):
        a, b = err[names[i]].ravel().astype(np.float64), err[names[j]].ravel().astype(np.float64)
        out["error_corr_pixel"][f"{names[i]}~{names[j]}"] = float(np.corrcoef(a, b)[0, 1])
        out["sample_mae_spearman"][f"{names[i]}~{names[j]}"] = float(np.corrcoef(rank(mae_s[:, i]), rank(mae_s[:, j]))[0, 1])
    out["mean_error_corr_pixel"] = float(np.mean(list(out["error_corr_pixel"].values())))
    out["mean_sample_mae_spearman"] = float(np.mean(list(out["sample_mae_spearman"].values())))
    return out
