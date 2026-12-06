#!/usr/bin/env python3
"""Evaluate a trained fusion network once on a split and optionally save its predictions (float16)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from herf.fusion import FusionPredictionDataset, FusionUNet, build_fusion_input  # noqa: E402
from herf.metrics import evaluate_prediction  # noqa: E402


@torch.no_grad()
def save_predictions(loader, model, fusion_mode, device, output_path, sample_count):
    output = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float16,
        shape=(sample_count, 1, 70, 70),
    )
    index = 0
    model.eval()
    for predictions, _, _ in loader:
        predictions = predictions.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            fused = model(build_fusion_input(predictions, fusion_mode)).float().clamp(-1.0, 1.0)
        count = fused.shape[0]
        output[index : index + count] = fused.cpu().numpy().astype(np.float16)
        index += count
    del output
    if index != sample_count:
        raise RuntimeError(f"Saved {index} predictions, expected {sample_count}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pred-root", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", required=True)
    parser.add_argument("--prediction-out")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    experts = checkpoint["experts"]
    fusion_mode = checkpoint.get("fusion_mode", checkpoint.get("args", {}).get("fusion_mode", "direct"))
    use_stats = fusion_mode != "direct"
    residual = fusion_mode == "residual_mean_std"
    input_channels = len(experts) + (2 if use_stats else 0)
    base_channels = checkpoint.get("args", {}).get("base_channels", 32)
    model = FusionUNet(
        input_channels,
        base_channels,
        residual=residual,
        mean_channel=len(experts) if residual else None,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dataset = FusionPredictionDataset(args.pred_root, args.split, experts)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    metrics = evaluate_prediction(
        loader,
        device,
        lambda x: model(build_fusion_input(x, fusion_mode)),
    )

    prediction_path = None
    if args.prediction_out:
        prediction_path = Path(args.prediction_out)
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        save_predictions(loader, model, fusion_mode, device, prediction_path, len(dataset))

    result = {
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_best_val_mae_norm": checkpoint["best_val_mae_norm"],
        "experts": experts,
        "fusion_mode": fusion_mode,
        "split": args.split,
        "samples": len(dataset),
        "prediction_path": str(prediction_path) if prediction_path else None,
        "metrics": metrics,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
