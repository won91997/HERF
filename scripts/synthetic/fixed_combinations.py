#!/usr/bin/env python3
"""Fixed combinations: fit the weighted mean and linear stacking on fusion-train, evaluate on a split.

Also reports every expert, the plain (arithmetic) mean and the median. Run it with
--eval-split fusion_val to obtain the weights used by the other scripts (as in the paper), and
with --eval-split test (or --eval-split external_test --fit-root <CurveFaultB cache>) for the test tables.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from herf.combine import fit_linear_stacking, fit_sufficient_statistics, fit_weighted_mean  # noqa: E402
from herf.fusion import FusionPredictionDataset  # noqa: E402
from herf.metrics import evaluate_prediction  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred-root", required=True, help="cache holding the evaluation split")
    parser.add_argument("--fit-root", help="cache holding fusion_train (default: --pred-root); FlatFaultB uses the CurveFaultB fit")
    parser.add_argument("--experts", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--eval-split", default="fusion_val")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_set = FusionPredictionDataset(args.fit_root or args.pred_root, "fusion_train", args.experts)
    eval_set = FusionPredictionDataset(args.pred_root, args.eval_split, args.experts)
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    eval_loader = DataLoader(
        eval_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    stats = fit_sufficient_statistics(train_loader, len(args.experts), device)
    weighted_weights, weighted_train_mse, weighted_iterations = fit_weighted_mean(stats)
    linear_weights, linear_bias, linear_train_mse = fit_linear_stacking(stats)

    weighted_tensor = torch.tensor(weighted_weights, dtype=torch.float32, device=device).view(1, -1, 1, 1)
    linear_tensor = torch.tensor(linear_weights, dtype=torch.float32, device=device).view(1, -1, 1, 1)

    result = {
        "fit_split": "fusion_train",
        "evaluation_split": args.eval_split,
        "test_used": args.eval_split == "test",
        "experts": args.experts,
        "train_samples": len(train_set),
        "evaluation_samples": len(eval_set),
        "experts_metrics": {
            expert: evaluate_prediction(eval_loader, device, lambda x, i=i: x[:, i:i + 1])
            for i, expert in enumerate(args.experts)
        },
        "arithmetic_mean": evaluate_prediction(
            eval_loader,
            device,
            lambda x: x.mean(dim=1, keepdim=True),
        ),
        "median": evaluate_prediction(
            eval_loader,
            device,
            lambda x: x.median(dim=1, keepdim=True).values,
        ),
        "weighted_mean": {
            "fit_objective": "pixelwise MSE with nonnegative weights constrained to sum to one",
            "weights": {expert: float(weighted_weights[i]) for i, expert in enumerate(args.experts)},
            "weight_sum": float(weighted_weights.sum()),
            "fit_iterations": weighted_iterations,
            "train_mse_norm": weighted_train_mse,
            "evaluation_metrics": evaluate_prediction(
                eval_loader,
                device,
                lambda x: (x * weighted_tensor).sum(dim=1, keepdim=True),
            ),
        },
        "linear_stacking": {
            "fit_objective": "pixelwise ridge least squares with global weights and bias",
            "weights": {expert: float(linear_weights[i]) for i, expert in enumerate(args.experts)},
            "bias": linear_bias,
            "ridge": 1e-8,
            "train_mse_norm": linear_train_mse,
            "evaluation_metrics": evaluate_prediction(
                eval_loader,
                device,
                lambda x: (x * linear_tensor).sum(dim=1, keepdim=True) + linear_bias,
            ),
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
