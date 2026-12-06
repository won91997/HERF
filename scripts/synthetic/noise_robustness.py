#!/usr/bin/env python3
"""Clean vs noisy CurveFaultB test results: whole-image metrics and depth-zone MAE.

Methods: the five experts, mean, median, the weighted mean fitted on clean fusion-train data,
HERF and single-expert correction (three seeds each, trained on clean data).
Depth zones are rows 0-22 / 23-46 / 47-69 (shallow / middle / deep thirds).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from herf.metrics import ssim_uqi_batch  # noqa: E402

EXPERTS = ["inversionnet", "aba_fwi", "ddnet70", "futefwi_adapted", "tdmf_fwi"]
SEEDS = [20260922, 20260923, 20260924]
ZONES = {"shallow": slice(0, 23), "middle": slice(23, 47), "deep": slice(47, 70)}


def metrics(pred, y):
    e = pred - y
    mse = float((e ** 2).mean())
    s, u = ssim_uqi_batch(torch.from_numpy(pred), torch.from_numpy(y))
    out = {"mae": float(np.abs(e).mean()), "rmse": math.sqrt(mse),
           "psnr": 20 * math.log10(2.0) - 10 * math.log10(max(mse, 1e-12)),
           "ssim": float(s.mean()), "uqi": float(u.mean())}
    for z, sl in ZONES.items():
        out[f"mae_{z}"] = float(np.abs(e[:, :, sl, :]).mean())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--condition", action="append", required=True,
                   help="NAME:EXPERT_CACHE_TEST_DIR:FUSION_PRED_DIR (holds herf_seed*.npy and sec_seed*.npy)")
    p.add_argument("--stacking", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    w = json.loads(a.stacking.read_text())["weighted_mean"]["weights"]
    res = {}
    for spec in a.condition:
        name, cache, fdir = spec.split(":")
        cache, fdir = Path(cache), Path(fdir)
        y = np.load(cache / "target_norm.npy").astype(np.float32)
        ex = {k: np.load(cache / f"{k}_pred_norm.npy").astype(np.float32).clip(-1, 1) for k in EXPERTS}
        st = np.stack([ex[k] for k in EXPERTS], 0)
        preds = dict(ex)
        preds["mean"] = st.mean(0)
        preds["median"] = np.median(st, 0)
        preds["weighted_mean"] = np.clip(sum(ex[k] * w[k] for k in EXPERTS), -1, 1)
        r = {k: metrics(v, y) for k, v in preds.items()}
        for fam in ("herf", "sec"):
            seeds = [metrics(np.load(fdir / f"{fam}_seed{s}.npy").astype(np.float32).clip(-1, 1), y) for s in SEEDS]
            r[fam] = {k: float(np.mean([m[k] for m in seeds])) for k in seeds[0]}
            r[fam]["mae_seed_sd"] = float(np.std([m["mae"] for m in seeds], ddof=1))
            r[fam]["mae_per_seed"] = [m["mae"] for m in seeds]
        best = min(EXPERTS, key=lambda k: r[k]["mae"])
        r["_summary"] = {"best_expert": best,
                         "herf_vs_best_expert_mae_pct": 100 * (r["herf"]["mae"] / r[best]["mae"] - 1),
                         "herf_vs_weighted_mae_pct": 100 * (r["herf"]["mae"] / r["weighted_mean"]["mae"] - 1),
                         "herf_vs_sec_mae_pct": 100 * (r["herf"]["mae"] / r["sec"]["mae"] - 1)}
        res[name] = r
        print(name, json.dumps(r["_summary"]), {k: round(r[k]["mae"], 5) for k in [*EXPERTS, "weighted_mean", "sec", "herf"]}, flush=True)
    a.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
