#!/usr/bin/env python3
"""LPIPS (AlexNet) of the experts, the fixed combinations and saved fusion predictions on one split.

--fusion NAME:PATH may be repeated; --stacking is the JSON written by fixed_combinations.py.
"""
import argparse
import json
from pathlib import Path

import lpips
import numpy as np
import torch


def parse_named_path(value):
    try:
        name, path = value.split(":", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be NAME:PATH") from exc
    return name, Path(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-root", type=Path, required=True)
    parser.add_argument("--fusion", action="append", type=parse_named_path, required=True)
    parser.add_argument("--stacking", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    split_dir = args.pred_root / args.split
    target = np.load(split_dir / "target_norm.npy", mmap_mode="r")
    experts = ["inversionnet", "aba_fwi", "ddnet70", "futefwi_adapted", "tdmf_fwi"]
    expert_arrays = {
        name: np.load(split_dir / f"{name}_pred_norm.npy", mmap_mode="r") for name in experts
    }
    fusion_arrays = {name: np.load(path, mmap_mode="r") for name, path in args.fusion}
    stacking = json.loads(args.stacking.read_text(encoding="utf-8"))
    weighted_values = stacking["weighted_mean"]["weights"]
    linear_values = stacking["linear_stacking"]["weights"]
    weighted_weights = np.array([weighted_values[name] for name in experts], dtype=np.float32)
    linear_weights = np.array([linear_values[name] for name in experts], dtype=np.float32)
    linear_bias = float(stacking["linear_stacking"]["bias"])

    methods = experts + [
        "arithmetic_mean",
        "median",
        "weighted_mean",
        "linear_stacking",
    ] + list(fusion_arrays)
    sums = {name: 0.0 for name in methods}
    samples = 0
    metric = lpips.LPIPS(net="alex").to(device).eval()

    with torch.no_grad():
        for start in range(0, len(target), args.batch_size):
            end = min(start + args.batch_size, len(target))
            target_batch = torch.from_numpy(np.asarray(target[start:end], dtype=np.float32)).to(device)
            target_rgb = target_batch.repeat(1, 3, 1, 1)
            expert_batch = {
                name: torch.from_numpy(np.asarray(array[start:end], dtype=np.float32)).to(device)
                for name, array in expert_arrays.items()
            }
            stacked = torch.stack([expert_batch[name] for name in experts], dim=1)
            predictions = dict(expert_batch)
            predictions["arithmetic_mean"] = stacked.mean(dim=1)
            predictions["median"] = stacked.median(dim=1).values
            weighted = torch.from_numpy(weighted_weights).to(device).view(1, -1, 1, 1, 1)
            linear = torch.from_numpy(linear_weights).to(device).view(1, -1, 1, 1, 1)
            predictions["weighted_mean"] = (stacked * weighted).sum(dim=1)
            predictions["linear_stacking"] = ((stacked * linear).sum(dim=1) + linear_bias).clamp(-1.0, 1.0)
            for name, array in fusion_arrays.items():
                predictions[name] = torch.from_numpy(np.asarray(array[start:end], dtype=np.float32)).to(device)

            for name, prediction in predictions.items():
                distance = metric(prediction.repeat(1, 3, 1, 1), target_rgb)
                sums[name] += float(distance.sum().cpu())
            samples += end - start

    result = {
        "split": args.split,
        "samples": samples,
        "network": "alex",
        "input_protocol": "normalized [-1,1] grayscale velocity maps repeated to 3 channels",
        "lpips": {name: value / samples for name, value in sums.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
