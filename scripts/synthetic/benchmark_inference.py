#!/usr/bin/env python3
"""Parameters and inference latency of the five experts and the fusion network (batch 1, FP16)."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from herf.experts import THIRD_PARTY, build_model, first_prediction  # noqa: E402
from herf.fusion import FusionUNet, build_fusion_input  # noqa: E402


EXPERTS = (
    "inversionnet",
    "aba_fwi",
    "ddnet70",
    "futefwi_adapted",
    "tdmf_fwi",
)


def parse_checkpoint(value):
    name, separator, path = value.partition(":")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("Expected NAME:PATH")
    return name, Path(path)


def parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def measure(fn, warmup, repeats):
    times_ms = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        for _ in range(repeats):
            start = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - start) * 1000.0)
    ordered = sorted(times_ms)
    return {
        "mean_ms": statistics.fmean(times_ms),
        "median_ms": statistics.median(times_ms),
        "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "repeats": repeats,
        "warmup": warmup,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", action="append", type=parse_checkpoint, required=True)
    parser.add_argument("--fusion-checkpoint", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, default=THIRD_PARTY)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    checkpoint_paths = dict(args.checkpoint)
    if set(checkpoint_paths) != set(EXPERTS):
        raise ValueError("Give one checkpoint for each of the five experts")
    device = torch.device("cuda:0")
    models = {}
    counts = {}
    for name in EXPERTS:
        model = build_model(name, args.code_root)
        checkpoint = torch.load(checkpoint_paths[name], map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(device).eval()
        models[name] = model
        counts[name] = parameters(model)

    fusion_checkpoint = torch.load(args.fusion_checkpoint, map_location="cpu", weights_only=False)
    if fusion_checkpoint["experts"] != list(EXPERTS) or fusion_checkpoint["fusion_mode"] != "residual_mean_std":
        raise ValueError("Expected a five-expert HERF checkpoint")
    fusion = FusionUNet(7, base_channels=32, residual=True, mean_channel=5)
    fusion.load_state_dict(fusion_checkpoint["model_state_dict"], strict=True)
    fusion.to(device).eval()
    counts["fusion_unet"] = parameters(fusion)

    torch.manual_seed(20261105)
    seismic = torch.randn(1, 5, 1000, 70, device=device)
    cached_predictions = torch.randn(1, 5, 70, 70, device=device)

    def full_pipeline():
        predictions = torch.cat([first_prediction(models[name](seismic)) for name in EXPERTS], dim=1)
        return fusion(build_fusion_input(predictions, "residual_mean_std"))

    def fusion_only():
        return fusion(build_fusion_input(cached_predictions, "residual_mean_std"))

    latency = {}
    for name in EXPERTS:
        latency[name] = measure(lambda name=name: first_prediction(models[name](seismic)), args.warmup, args.repeats)
    latency["fusion_only"] = measure(fusion_only, args.warmup, args.repeats)
    torch.cuda.reset_peak_memory_stats()
    latency["full_pipeline"] = measure(full_pipeline, args.warmup, args.repeats)
    result = {
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "batch_size": 1,
        "input_shape": list(seismic.shape),
        "input_protocol": "synthetic resident GPU input; excludes disk I/O and host-to-device copy",
        "amp": "CUDA FP16 autocast",
        "parameters": counts,
        "total_experts_and_fusion_parameters": sum(counts.values()),
        "latency": latency,
        "full_pipeline_peak_allocated_mib": torch.cuda.max_memory_allocated() / (1024 * 1024),
        "full_pipeline_to_tdmf_mean_latency_ratio": latency["full_pipeline"]["mean_ms"] / latency["tdmf_fwi"]["mean_ms"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
