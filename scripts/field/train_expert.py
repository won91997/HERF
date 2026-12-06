#!/usr/bin/env python3
"""Train one field expert on expert-train (split 0) and keep the best expert-val (split 1) MAE.

Shared recipe: Adam, lr 1e-4, L1 + MSE loss in [0, 1], 110 epochs, AMP, 2 samples per GPU on
8 GPUs (total batch 16). ABA-FWI also uses its boundary (RCTB) loss. Seeds of the paper:
20261110 for inversionnet256 and 20261105 for the other four.

    torchrun --standalone --nproc_per_node=8 scripts/field/train_expert.py --model tdmf256 \
        --data-root $FIELD_DATA --split-file $FIELD_SPLIT --out-dir $WORK/field/experts/tdmf256
"""
import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aba_rctb import canny_edges, rctb_loss  # noqa: E402
from data import OpenFWI256Dataset  # noqa: E402
from field_models import FIELD_EXPERTS, build_field_model, split_output  # noqa: E402


class EdgeDataset(OpenFWI256Dataset):
    """Adds the Canny edges of the reference model, used by the ABA-FWI boundary loss."""

    def __getitem__(self, idx):
        sample = super().__getitem__(idx)
        sample["edges"] = canny_edges(sample["vmodel"])
        return sample


class IndexedSubset(Dataset):
    def __init__(self, dataset, positions):
        self.dataset = dataset
        self.positions = positions

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, idx):
        return self.dataset[self.positions[idx]]


def setup_distributed():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    return local_rank, rank, world_size


def reduce_sum(values, device):
    tensor = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.cpu().tolist()


def save_checkpoint(path, model, optimizer, scaler, epoch, best_val_mae, history, args):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.module.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_mae": best_val_mae,
            "history": history,
            "args": vars(args),
        },
        path,
    )


@torch.no_grad()
def validate(model, loader, device):
    criterion_l1 = nn.L1Loss(reduction="sum")
    criterion_mse = nn.MSELoss(reduction="sum")
    model.eval()
    mae_sum = 0.0
    mse_sum = 0.0
    pixel_count = 0
    sample_count = 0
    for batch in loader:
        x = batch["seismic"].to(device, non_blocking=True)
        y = batch["vmodel"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=True):
            pred, _ = split_output(model(x))
        if pred.shape != y.shape:
            raise RuntimeError(f"Prediction/target shape mismatch: {pred.shape} vs {y.shape}")
        mae_sum += float(criterion_l1(pred, y).detach().cpu())
        mse_sum += float(criterion_mse(pred, y).detach().cpu())
        pixel_count += y.numel()
        sample_count += y.shape[0]
    model.train()
    return mae_sum, mse_sum, pixel_count, sample_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=110)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--train-max-samples", type=int, default=None)
    parser.add_argument("--val-max-samples", type=int, default=None)
    parser.add_argument("--train-split-id", type=int, default=0)
    parser.add_argument("--val-split-id", type=int, default=1)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--model", required=True, choices=FIELD_EXPERTS)
    parser.add_argument("--seed", type=int, default=20261105)
    parser.add_argument("--rctb-reference-batch", type=int, default=20)
    args = parser.parse_args()
    if (args.train_split_id, args.val_split_id) != (0, 1):
        parser.error("Field expert training may only use expert_train=0 and expert_val=1")

    local_rank, rank, world_size = setup_distributed()
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)
    device = torch.device(f"cuda:{local_rank}")
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cudnn.benchmark = True

    dataset_cls = EdgeDataset if args.model == "aba256" else OpenFWI256Dataset
    train_set = dataset_cls(
        args.data_root,
        split="train",
        split_id=args.train_split_id,
        max_samples=args.train_max_samples,
        split_file=args.split_file,
    )
    val_full = dataset_cls(
        args.data_root,
        split="val",
        split_id=args.val_split_id,
        max_samples=args.val_max_samples,
        split_file=args.split_file,
    )
    val_positions = list(range(rank, len(val_full), world_size))
    val_set = IndexedSubset(val_full, val_positions)

    train_sampler = DistributedSampler(
        train_set, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True, seed=args.seed
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    model = build_field_model(args.model).to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    criterion_l1 = nn.L1Loss()
    criterion_mse = nn.MSELoss()

    best_val_mae = math.inf
    history = []
    total_train = len(train_set)
    total_val = len(val_full)
    effective_batch = args.batch_size * world_size * args.grad_accum_steps

    if rank == 0:
        print(
            json.dumps(
                {
                    "train_samples": total_train,
                    "val_samples": total_val,
                    "world_size": world_size,
                    "batch_size_per_gpu": args.batch_size,
                    "grad_accum_steps": args.grad_accum_steps,
                    "effective_batch_size": effective_batch,
                    "epochs": args.epochs,
                    "seed": args.seed,
                    "model": args.model,
                    "objective": "L1 + MSE + RCTB" if args.model == "aba256" else "L1 + MSE",
                    "parameter_count": parameter_count,
                },
                indent=2,
            ),
            flush=True,
        )

    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0
        train_steps = 0
        for step, batch in enumerate(train_loader, start=1):
            x = batch["seismic"].to(device, non_blocking=True)
            y = batch["vmodel"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=True):
                pred, aux = split_output(model(x))
                if pred.shape != y.shape:
                    raise RuntimeError(f"Prediction/target shape mismatch: {pred.shape} vs {y.shape}")
                loss = criterion_l1(pred, y) + criterion_mse(pred, y)
                if aux is not None:
                    loss = loss + aux
            if args.model == "aba256":
                with torch.cuda.amp.autocast(enabled=False):
                    loss = loss + rctb_loss(pred, y, batch["edges"].to(device, non_blocking=True), args.rctb_reference_batch)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")
            loss_for_backward = loss / args.grad_accum_steps
            scaler.scale(loss_for_backward).backward()
            if step % args.grad_accum_steps == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            train_loss_sum += float(loss.detach().cpu())
            train_steps += 1

        if train_steps % args.grad_accum_steps != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        val_mae_sum, val_mse_sum, val_pixels, val_samples = validate(model, val_loader, device)
        red_train_loss, red_train_steps, red_mae, red_mse, red_pixels, red_samples = reduce_sum(
            [train_loss_sum, train_steps, val_mae_sum, val_mse_sum, val_pixels, val_samples],
            device,
        )
        epoch_train_loss = red_train_loss / max(red_train_steps, 1.0)
        epoch_val_mae = red_mae / max(red_pixels, 1.0)
        epoch_val_mse = red_mse / max(red_pixels, 1.0)
        epoch_summary = {
            "epoch": epoch,
            "train_loss": epoch_train_loss,
            "val_mae": epoch_val_mae,
            "val_mse": epoch_val_mse,
            "val_samples": int(red_samples),
            "max_memory_allocated_mb_rank0": round(torch.cuda.max_memory_allocated(device) / 1024 / 1024, 2),
        }
        history.append(epoch_summary)

        if rank == 0:
            print(json.dumps(epoch_summary, ensure_ascii=False), flush=True)
            improved = epoch_val_mae < best_val_mae
            if improved:
                best_val_mae = epoch_val_mae
                epoch_summary["is_best_mae"] = True
            save_checkpoint(out_dir / "last.pth", model, optimizer, scaler, epoch, best_val_mae, history, args)
            if epoch % args.save_every == 0:
                save_checkpoint(out_dir / f"epoch_{epoch:03d}.pth", model, optimizer, scaler, epoch, best_val_mae, history, args)
            if improved:
                save_checkpoint(out_dir / "best_mae.pth", model, optimizer, scaler, epoch, best_val_mae, history, args)
                print(f"saved best_mae.pth at epoch={epoch} val_mae={best_val_mae:.8f}", flush=True)
            (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
