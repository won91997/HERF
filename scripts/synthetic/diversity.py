#!/usr/bin/env python3
"""Diversity of the cached expert predictions on one split (no fusion network involved).

Run it on fusion_val to judge, before training a fusion network, how much fusion can gain:
lower error correlation and a lower pixel-oracle ratio leave more room for a learned correction.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from herf.diversity import diag  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred-root", type=Path, required=True)
    p.add_argument("--split", default="fusion_val")
    p.add_argument("--experts", nargs="+", default=["inversionnet", "aba_fwi", "ddnet70", "futefwi_adapted", "tdmf_fwi"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d = a.pred_root / a.split
    y = np.load(d / "target_norm.npy").astype(np.float32)[:, 0]
    preds = {k: np.load(d / f"{k}_pred_norm.npy").astype(np.float32)[:, 0].clip(-1, 1) for k in a.experts}
    res = diag(preds, y, list(a.experts))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("mae", "mean_over_best", "pixel_oracle_over_best",
                                          "mean_error_corr_pixel", "best_share_samples")}, indent=2))


if __name__ == "__main__":
    main()
