#!/usr/bin/env python3
"""Stage 2: run one frozen expert on the given splits and cache its predictions for fusion.

Writes <out-dir>/<split>/<name>_pred_norm.npy (name defaults to the model) (float16, N x 1 x 70 x 70, scale [-1, 1]); with
--save-targets also target_norm.npy, target_phys.npy (m/s) and family/block/offset.npy.

--snr-db adds white Gaussian noise to every raw shot before the per-shot standardisation, at
the given SNR (10 log10 of mean signal power over noise power). The noise is fixed per
(SNR, family, block, sample), so every expert sees the same noisy gathers.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from herf.experts import EXPERTS, THIRD_PARTY, OpenFWISplit, build_model, first_prediction  # noqa: E402

NOISE_BASE_SEED = 20261126


def noise_transform(snr_db):
    def add_noise(x, family, block, offset):
        key = f"{NOISE_BASE_SEED}|{snr_db}|{family}|{block}|{offset}".encode()
        rng = np.random.default_rng(zlib.crc32(key))
        power = (x.astype(np.float64) ** 2).mean(axis=(1, 2), keepdims=True)
        sigma = np.sqrt(power / 10.0 ** (snr_db / 10.0))
        return (x + rng.standard_normal(x.shape) * sigma).astype(np.float32)
    return add_noise


@torch.no_grad()
def run_split(model, args, split, device):
    transform = noise_transform(args.snr_db) if args.snr_db is not None else None
    dataset = OpenFWISplit(args.data_root, args.index_csv, split, transform_gather=transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    split_dir = Path(args.out_dir) / split
    split_dir.mkdir(parents=True, exist_ok=True)
    n = len(dataset)
    pred_mm = np.lib.format.open_memmap(split_dir / f"{args.name or args.model}_pred_norm.npy", mode="w+", dtype=np.float16, shape=(n, 1, 70, 70))
    save_targets = args.save_targets and not (split_dir / "target_norm.npy").exists()
    if save_targets:
        mm = lambda name, dtype, shape: np.lib.format.open_memmap(split_dir / name, mode="w+", dtype=dtype, shape=shape)
        targets = {"target_norm": mm("target_norm.npy", np.float16, (n, 1, 70, 70)),
                   "target_phys": mm("target_phys.npy", np.float32, (n, 1, 70, 70)),
                   "family": mm("family.npy", np.int16, (n,)), "block": mm("block.npy", np.int16, (n,)),
                   "offset": mm("offset.npy", np.int16, (n,))}
    abs_sum, index = 0.0, 0
    for batch in loader:
        x = batch["seismic"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=args.amp):
            pred = first_prediction(model(x)).float()
        b = pred.shape[0]
        pred_mm[index:index + b] = pred.cpu().numpy().astype(np.float16)
        if save_targets:
            for key, array in targets.items():
                array[index:index + b] = batch[key].numpy().astype(array.dtype)
        abs_sum += float((pred.cpu() - batch["target_norm"]).abs().sum())
        index += b
    del pred_mm
    if save_targets:
        del targets
    return {"split": split, "samples": n, "mae_norm": abs_sum / (n * 70 * 70)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=EXPERTS)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--name", help="cache name, e.g. tdmf_m3 for an extra TDMF-FWI member")
    parser.add_argument("--code-root", default=str(THIRD_PARTY))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--index-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--splits", nargs="+", default=["fusion_train", "fusion_val", "test"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--save-targets", action="store_true")
    parser.add_argument("--snr-db", type=float, default=None)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, args.code_root)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    model.to(device).eval()
    results = [run_split(model, args, split, device) for split in args.splits]
    print(json.dumps({"model": args.model, "checkpoint_epoch": checkpoint.get("epoch"), "snr_db": args.snr_db,
                      "splits": results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
