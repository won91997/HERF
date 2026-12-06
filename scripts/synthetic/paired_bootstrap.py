#!/usr/bin/env python3
"""Paired comparison of two methods on one split, with sample and file-block bootstrap intervals.

Method A (--a) and method B (--b) are saved predictions; repeating the flag adds seeds, whose
per-sample errors are averaged. B may instead be the fitted weighted mean (--b-weighted JSON
from fixed_combinations.py). Difference = A - B; negative values favour A.
The paper uses --seed 20261105 for HERF vs the weighted mean and 20261125 otherwise.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from herf.stats import bootstrap_sample, bootstrap_stratified_blocks, interval, per_sample_mae  # noqa: E402

EXPERTS = ("inversionnet", "aba_fwi", "ddnet70", "futefwi_adapted", "tdmf_fwi")


def weighted_mean_mae(split_dir, weights_json, target, batch_size):
    weights_map = json.loads(Path(weights_json).read_text())["weighted_mean"]["weights"]
    weights = np.array([weights_map[name] for name in EXPERTS], dtype=np.float32)
    experts = [np.load(split_dir / f"{name}_pred_norm.npy", mmap_mode="r") for name in EXPERTS]
    out = np.empty(len(target), dtype=np.float64)
    for start in range(0, len(target), batch_size):
        end = min(start + batch_size, len(target))
        y = np.asarray(target[start:end], dtype=np.float32)
        stack = np.stack([np.asarray(a[start:end], dtype=np.float32) for a in experts], axis=1)
        weighted = np.clip((stack * weights[None, :, None, None, None]).sum(axis=1), -1.0, 1.0)
        out[start:end] = np.abs(weighted - y).mean(axis=(1, 2, 3))
    return out[None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--a", action="append", type=Path, required=True)
    parser.add_argument("--b", action="append", type=Path)
    parser.add_argument("--b-weighted", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if (args.b is None) == (args.b_weighted is None):
        parser.error("give either --b or --b-weighted")

    d = args.pred_root / args.split
    target = np.load(d / "target_norm.npy", mmap_mode="r")
    family = np.asarray(np.load(d / "family.npy"))
    block = np.asarray(np.load(d / "block.npy"))
    a = per_sample_mae(args.a, target, args.batch_size)
    b = per_sample_mae(args.b, target, args.batch_size) if args.b else weighted_mean_mae(d, args.b_weighted, target, args.batch_size)
    diff = a.mean(axis=0) - b.mean(axis=0)

    rng = np.random.default_rng(args.seed)
    sample_means = bootstrap_sample(diff, rng, args.bootstrap_replicates)
    block_means, block_count = bootstrap_stratified_blocks(diff, family, block, rng, args.bootstrap_replicates)
    result = {
        "split": args.split,
        "samples": int(len(diff)),
        "file_blocks": block_count,
        "a_mae_per_seed": a.mean(axis=1).tolist(),
        "b_mae_per_seed": b.mean(axis=1).tolist(),
        "mean_difference": float(diff.mean()),
        "relative_mae_reduction_pct": float(100.0 * -diff.mean() / b.mean()),
        "sample_win_rate_a": float((diff < 0).mean()),
        "sample_bootstrap": interval(sample_means),
        "family_stratified_file_block_bootstrap": interval(block_means),
        "bootstrap_replicates": args.bootstrap_replicates,
        "seed": args.seed,
        "per_family": {str(int(f)): {"samples": int((family == f).sum()), "mean_difference": float(diff[family == f].mean())}
                       for f in np.unique(family)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
