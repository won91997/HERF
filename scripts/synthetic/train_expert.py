#!/usr/bin/env python3
"""Stage 1: train one DL-FWI expert on expert-train, keep the checkpoint with the lowest expert-val MAE.

Paper recipe (8 GPUs): Adam, lr 1e-4, 110 epochs, batch 8 per GPU (FuTE-FWI: 1 per GPU with 8
accumulation steps), mixed precision, synchronized batch norm. L1 loss for all experts except
DDNet70 (MSE on the velocity output; its boundary decoder receives no supervision).

    torchrun --standalone --nproc_per_node=8 scripts/synthetic/train_expert.py --model tdmf_fwi \
        --data-root $DATA/CurveFaultB --index-csv splits/curvefaultb_split.csv --out-dir $WORK/experts
"""
import argparse
import functools
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from herf.experts import EXPERTS, THIRD_PARTY, OpenFWISplit, build_model, first_prediction  # noqa: E402


def setup_distributed():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank, int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])


def prediction_and_zero_aux(output):
    """Velocity output; auxiliary outputs enter the graph with zero weight (no supervision)."""
    if not isinstance(output, (tuple, list)):
        return output, 0.0
    pred = output[0]
    aux = pred.sum() * 0.0
    for item in output[1:]:
        if torch.is_tensor(item):
            aux = aux + item.sum() * 0.0
    return pred, aux


def reduce_sums(values, device):
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.cpu().tolist()


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    mae_sum = mse_sum = 0.0
    pixels = samples = 0
    for batch in loader:
        x = batch["seismic"].to(device, non_blocking=True)
        y = batch["target_norm"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=True):
            pred = first_prediction(model(x))
        mae_sum += float(torch.sum(torch.abs(pred - y)).cpu())
        mse_sum += float(torch.sum((pred - y) ** 2).cpu())
        pixels += int(y.numel())
        samples += int(y.shape[0])
    model.train()
    return mae_sum, mse_sum, pixels, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=EXPERTS, required=True)
    parser.add_argument("--code-root", default=str(THIRD_PARTY))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--index-csv", required=True)
    parser.add_argument("--out-dir", required=True, help="the checkpoint goes to <out-dir>/<model>/best_val_mae.pth")
    parser.add_argument("--epochs", type=int, default=110)
    parser.add_argument("--batch-size", type=int, default=8, help="per GPU")
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--train-split", default="expert_train")
    parser.add_argument("--val-split", default="expert_val")
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None,
                        help="initialisation and shuffling seed (used for the extra TDMF-FWI members; "
                             "the five experts were trained without it)")
    parser.add_argument("--smoke", action="store_true", help="2 files, 2 steps, 1 epoch")
    args = parser.parse_args()

    sampler_kwargs = {}
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        sampler_kwargs["seed"] = args.seed
    max_files, max_steps = (2, 2) if args.smoke else (0, 0)
    epochs = 1 if args.smoke else args.epochs

    local_rank, rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cudnn.benchmark = True

    train_set = OpenFWISplit(args.data_root, args.index_csv, args.train_split, max_files=max_files)
    val_set = OpenFWISplit(args.data_root, args.index_csv, args.val_split, max_files=1 if args.smoke else 0)
    sampler = functools.partial(DistributedSampler, **sampler_kwargs)
    train_sampler = sampler(train_set, world_size, rank, shuffle=True, drop_last=True)
    val_sampler = sampler(val_set, world_size, rank, shuffle=False, drop_last=False)
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True,
                         persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_set, sampler=train_sampler, **loader_kwargs)
    val_loader = DataLoader(val_set, sampler=val_sampler, **loader_kwargs)

    model = build_model(args.model, args.code_root).to(device)
    if world_size > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    criterion = nn.MSELoss() if args.model == "ddnet70" else nn.L1Loss()

    out_dir = Path(args.out_dir) / args.model
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(json.dumps({"model": args.model, "world_size": world_size,
                          "effective_batch_size": world_size * args.batch_size * args.grad_accum_steps,
                          "train_samples": len(train_set), "val_samples": len(val_set)}, indent=2), flush=True)

    start_time = time.time()
    history, best_val_mae = [], math.inf
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        train_sampler.set_epoch(epoch)
        model.train()
        loss_sum, steps = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            x = batch["seismic"].to(device, non_blocking=True)
            y = batch["target_norm"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=True):
                pred, zero_aux = prediction_and_zero_aux(model(x))
                raw_loss = criterion(pred, y) + zero_aux
                loss = raw_loss / max(args.grad_accum_steps, 1)
            scaler.scale(loss).backward()
            loss_sum += float(raw_loss.detach().cpu())
            steps += 1
            at_limit = max_steps > 0 and step >= max_steps
            if step % max(args.grad_accum_steps, 1) == 0 or at_limit or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            if at_limit:
                break

        mae, mse, pixels, samples = validate(model, val_loader, device)
        loss_sum, steps, mae, mse, pixels, samples = reduce_sums([loss_sum, steps, mae, mse, pixels, samples], device)
        row = {"epoch": epoch, "train_loss": loss_sum / max(steps, 1.0), "val_mae": mae / max(pixels, 1.0),
               "val_mse": mse / max(pixels, 1.0), "val_samples": int(samples),
               "epoch_elapsed_sec": time.time() - epoch_start}
        history.append(row)
        if rank == 0:
            print(json.dumps(row), flush=True)
            is_best = row["val_mae"] < best_val_mae
            best_val_mae = min(best_val_mae, row["val_mae"])
            checkpoint = {"model": args.model, "epoch": epoch, "model_state_dict": model.module.state_dict(),
                          "optimizer_state_dict": optimizer.state_dict(), "scaler_state_dict": scaler.state_dict(),
                          "best_val_mae": best_val_mae, "history": history, "args": vars(args),
                          "elapsed_sec": time.time() - start_time}
            torch.save(checkpoint, out_dir / "last.pth")
            if is_best:
                torch.save(checkpoint, out_dir / "best_val_mae.pth")
            if args.save_every > 0 and epoch % args.save_every == 0:
                torch.save(checkpoint, out_dir / f"epoch_{epoch:03d}.pth")
            (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    if rank == 0:
        print(json.dumps({"model": args.model, "status": "ok", "best_val_mae": best_val_mae,
                          "elapsed_sec": round(time.time() - start_time, 2)}), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
