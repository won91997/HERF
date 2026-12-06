#!/usr/bin/env python3
"""Share of pixels whose reference lies outside the range of the five expert predictions, and the
error of HERF and pixel-wise gating on those pixels (saved test predictions of three seeds each)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from herf.hull import Acc  # noqa: E402

EXPERTS = ["inversionnet", "aba_fwi", "ddnet70", "futefwi_adapted", "tdmf_fwi"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred-root", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--herf", action="append", type=Path, required=True, help="saved HERF predictions, one per seed")
    p.add_argument("--gate", action="append", type=Path, required=True, help="saved gating predictions, one per seed")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    d = a.pred_root / a.split
    X = np.stack([np.load(d / f"{e}_pred_norm.npy", mmap_mode="r") for e in EXPERTS], 1)[:, :, 0]
    y = np.load(d / "target_norm.npy", mmap_mode="r")[:, 0]
    methods = {**{f"herf_{i}": np.load(f, mmap_mode="r") for i, f in enumerate(a.herf)},
               **{f"gate_{i}": np.load(f, mmap_mode="r") for i, f in enumerate(a.gate)}}
    acc = Acc(list(methods))
    for i in range(0, len(y), 500):
        yi = np.asarray(y[i:i + 500], np.float64)
        acc.add(np.asarray(X[i:i + 500], np.float64), yi,
                {k: np.asarray(v[i:i + 500], np.float64).reshape(yi.shape) for k, v in methods.items()})
    res = acc.summary(1.0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
