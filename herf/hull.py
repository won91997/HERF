"""Where the reference lies relative to the expert predictions.

For every pixel, the reference is either inside [min_k m_k, max_k m_k] or outside it. A pixel-wise
weighting of the experts (gating) cannot leave this range; a residual correction (HERF) can.
`Acc` accumulates, over batches, the share of outside pixels, the lowest MAE any convex
combination could reach (convex floor), and the error of each method inside and outside.
"""
import numpy as np


class Acc:
    """X: (N, K, H, W) expert predictions, y: (N, H, W) reference, preds: name -> (N, H, W)."""

    def __init__(self, names):
        self.n = dict(out=0, all=0); self.floor = 0.; self.mean_err = dict(out=0., all=0.)
        self.err = {k: dict(out=0., inn=0.) for k in names}

    def add(self, X, y, preds):
        lo, hi = X.min(1), X.max(1); out = (y < lo) | (y > hi)
        self.n["out"] += int(out.sum()); self.n["all"] += out.size
        self.floor += float(np.abs(y - np.clip(y, lo, hi)).sum())
        e = np.abs(X.mean(1) - y); self.mean_err["out"] += float(e[out].sum()); self.mean_err["all"] += float(e.sum())
        for k, p in preds.items():
            e = np.abs(p - y); self.err[k]["out"] += float(e[out].sum()); self.err[k]["inn"] += float(e[~out].sum())

    def summary(self, scale):
        no, na = self.n["out"], self.n["all"]; ni = na - no
        r = {"outside_fraction": no / na, "convex_floor_mae": scale * self.floor / na,
             "mean_mae": scale * self.mean_err["all"] / na, "mean_err_share_outside": self.mean_err["out"] / self.mean_err["all"],
             "mean_mae_outside": scale * self.mean_err["out"] / max(no, 1)}
        for k, v in self.err.items():
            r[k] = {"mae": scale * (v["out"] + v["inn"]) / na, "mae_outside": scale * v["out"] / max(no, 1),
                    "mae_inside": scale * v["inn"] / max(ni, 1)}
        return r
